//! FLUNG semi-autoregressive flow sampler.
//!
//! This mirrors `generation_flung.py`: 128-token blocks, a linear time grid
//! from 1 to 0.01, SDE backtracking with fresh noise, a flow-map forward per
//! step, and argmax commitment. The only deliberate change is that the
//! zero-valued flow-velocity head is skipped (the model reports it as absent).

use super::config::{BLOCK_SIZE, END_OF_TURN_ID, EPS_MIN, MAX_CONTEXT, SDE_GAMMA, T_MIN};
use super::model::{FlungModel, ForwardOutput, LayerCache};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

#[derive(Clone, Copy, Debug)]
pub struct SamplingOptions {
    pub steps: usize,
    pub stable_stop: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub max_new_tokens: usize,
    pub seed: Option<i64>,
}

impl SamplingOptions {
    pub fn validate(&self) -> Result<(), String> {
        if self.steps < 2 {
            return Err("FLUNG steps must be at least 2 (SDE backtrack needs two levels)".into());
        }
        if self.stable_stop > self.steps {
            return Err(format!(
                "FLUNG stable_stop={} exceeds steps={}",
                self.stable_stop, self.steps
            ));
        }
        if !self.temperature.is_finite() || self.temperature <= 0.0 {
            return Err("FLUNG temperature must be positive and finite".into());
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            return Err("FLUNG top_p must be in (0, 1]".into());
        }
        if self.max_new_tokens == 0 {
            return Err("FLUNG max_new_tokens must be positive".into());
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct GenerationResult {
    pub reply_ids: Vec<u32>,
    pub seed: i64,
    pub forwards: usize,
    pub blocks: usize,
    pub ended_with_eos: bool,
    pub settings: SamplingOptions,
}

impl<'a> FlungModel<'a> {
    pub fn generate(
        &self,
        prompt: &[u32],
        options: SamplingOptions,
    ) -> Result<GenerationResult, String> {
        options.validate()?;
        let budget = options
            .max_new_tokens
            .min(MAX_CONTEXT.saturating_sub(prompt.len()));
        if budget == 0 {
            return Err(format!(
                "FLUNG prompt has {} tokens, leaving no room in the {MAX_CONTEXT}-token context",
                prompt.len()
            ));
        }
        let seed = options
            .seed
            .unwrap_or_else(|| i64::from(rand::random::<u32>() & 0x7fff_ffff));
        let mut rng = StdRng::seed_from_u64(seed as u64);
        let pad = (BLOCK_SIZE - prompt.len() % BLOCK_SIZE) % BLOCK_SIZE;
        // The device graph keeps its own KV cache, so a generation either
        // uses it for every block or for none of them.
        #[cfg(feature = "vulkan")]
        let device = self.device_covers(pad + prompt.len() + budget);
        #[cfg(not(feature = "vulkan"))]
        let device = false;
        if std::env::var_os("RMI_FLUNG_PROFILE").is_some() {
            eprintln!("[flung-profile] device_path={device} context={budget}");
        }
        #[cfg(feature = "vulkan")]
        if device {
            self.reset_device_context();
        }
        let mut caches = self.empty_caches();
        self.prefill(prompt, pad, &mut caches, device)?;
        let mut produced = 0usize;
        let mut forwards = 0usize;
        let mut blocks = 0usize;
        let mut reply_ids = Vec::new();
        let mut ended_with_eos = false;
        while produced < budget {
            let block_len = (budget - produced).min(BLOCK_SIZE);
            let start = pad + prompt.len() + produced;
            let positions: Vec<u32> = (start..start + block_len)
                .map(|position| position as u32)
                .collect();
            let (ids, nfe) = self.sample_block(
                &positions,
                &mut caches,
                &mut rng,
                options.steps,
                options.temperature,
                options.top_p,
                options.stable_stop,
                device,
            )?;
            blocks += 1;
            forwards += nfe;
            produced += block_len;
            let end = ids
                .iter()
                .position(|token| *token == END_OF_TURN_ID)
                .unwrap_or(ids.len());
            reply_ids.extend_from_slice(&ids[..end]);
            if end < ids.len() {
                ended_with_eos = true;
                break;
            }
            if produced >= budget {
                break;
            }
            self.run_clean(&ids, &positions, &mut caches, device)?;
        }
        Ok(GenerationResult {
            reply_ids,
            seed,
            forwards,
            blocks,
            ended_with_eos,
            settings: options,
        })
    }

    fn prefill(
        &self,
        prompt: &[u32],
        offset: usize,
        caches: &mut [LayerCache],
        device: bool,
    ) -> Result<(), String> {
        let mut start = 0usize;
        while start < prompt.len() {
            let available = BLOCK_SIZE - (offset + start) % BLOCK_SIZE;
            let end = (start + available).min(prompt.len());
            let positions: Vec<u32> = (offset + start..offset + end)
                .map(|position| position as u32)
                .collect();
            self.run_clean(&prompt[start..end], &positions, caches, device)?;
            start = end;
        }
        Ok(())
    }

    fn run_clean(
        &self,
        ids: &[u32],
        positions: &[u32],
        caches: &mut [LayerCache],
        device: bool,
    ) -> Result<(), String> {
        if ids.len() != positions.len() {
            return Err("FLUNG clean block ids and positions differ in length".into());
        }
        let clean = self.clean_states(ids)?;
        let ForwardOutput { .. } = self.forward_decode(
            &clean,
            0.0,
            None,
            Some(&clean),
            positions,
            caches,
            true,
            false,
            false,
            device,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn sample_block(
        &self,
        positions: &[u32],
        caches: &mut [LayerCache],
        rng: &mut StdRng,
        steps: usize,
        temperature: f32,
        top_p: f32,
        stable_stop: usize,
        device: bool,
    ) -> Result<(Vec<u32>, usize), String> {
        let rows = positions.len();
        let width = self.config().d_model;
        let mut x = random_normal(rows * width, rng);
        let mut hint = vec![0.0f32; rows * width];
        let grid = time_grid(steps);
        let mut previous_ids: Option<Vec<u32>> = None;
        let mut unchanged = 0usize;
        let profile = std::env::var_os("RMI_FLUNG_PROFILE").is_some();
        for step in 0..steps {
            let forward_started = std::time::Instant::now();
            let mut t = grid[step];
            let t_next = grid[step + 1];
            if t > EPS_MIN {
                (x, t) = sde_backtrack(&x, t, t_next, rng);
            }
            let output = self.forward_decode(
                &x,
                t,
                Some(t_next),
                Some(&hint),
                positions,
                caches,
                false,
                true,
                true,
                device,
            )?;
            let logits = output
                .logits
                .as_ref()
                .ok_or("FLUNG denoiser did not return logits")?;
            if profile {
                eprintln!(
                    "[flung-profile] step={step} forward={:.3}s",
                    forward_started.elapsed().as_secs_f64()
                );
            }
            let argmax_started = std::time::Instant::now();
            let ids = argmax_rows(self.pool(), logits, self.config().vocab_size, rows)?;
            if profile {
                eprintln!(
                    "[flung-profile] argmax elapsed={:.3}s",
                    argmax_started.elapsed().as_secs_f64()
                );
            }
            if profile {
                eprintln!(
                    "[flung-profile] step={step} argmax0={} first8={:?}",
                    ids[0],
                    &ids[..8.min(ids.len())]
                );
            }
            if let Some(previous) = &previous_ids {
                unchanged = if ids == *previous { unchanged + 1 } else { 0 };
            }
            if step == steps - 1 {
                return Ok((ids, steps));
            }
            previous_ids = Some(ids.clone());
            let expected_started = std::time::Instant::now();
            let x0 = self.expected_state(logits, rows, temperature, top_p)?;
            if profile {
                eprintln!(
                    "[flung-profile] step={step} expected_state={:.3}s",
                    expected_started.elapsed().as_secs_f64()
                );
            }
            hint = x0.clone();
            if t_next > EPS_MIN {
                let noise = random_normal(rows * width, rng);
                for index in 0..x.len() {
                    x[index] = (1.0 - t_next) * x0[index] + t_next * noise[index];
                }
            } else {
                let flow = output.flow.as_deref().unwrap_or(&[]);
                let denominator = t.max(EPS_MIN);
                for index in 0..x.len() {
                    let residual = if flow.is_empty() { 0.0 } else { flow[index] };
                    x[index] += ((x[index] - x0[index]) / denominator + residual) * (t_next - t);
                }
            }
            if stable_stop > 0 && unchanged >= stable_stop {
                return Ok((ids, step + 1));
            }
        }
        Err("FLUNG sampler exhausted its time grid without a block".into())
    }
}

fn time_grid(steps: usize) -> Vec<f32> {
    (0..=steps)
        .map(|index| 1.0 + (T_MIN - 1.0) * index as f32 / steps as f32)
        .collect()
}

fn sde_backtrack(x: &[f32], t: f32, t_next: f32, rng: &mut StdRng) -> (Vec<f32>, f32) {
    let a = (1.0 - SDE_GAMMA * (t - t_next).max(0.0)).clamp(0.0, 1.0);
    let s = 1.0 - a * (1.0 - t);
    let variance = (s * s - (a * t) * (a * t)).max(0.0);
    let std = variance.sqrt();
    let noise = random_normal(x.len(), rng);
    let output = x
        .iter()
        .zip(noise)
        .map(|(value, noise)| a * value + std * noise)
        .collect();
    (output, s)
}

fn random_normal(len: usize, rng: &mut StdRng) -> Vec<f32> {
    let mut output = Vec::with_capacity(len);
    while output.len() < len {
        let u1 = rng.gen::<f32>().max(f32::MIN_POSITIVE);
        let u2 = rng.gen::<f32>();
        let radius = (-2.0 * u1.ln()).sqrt();
        let angle = std::f32::consts::TAU * u2;
        output.push(radius * angle.cos());
        if output.len() < len {
            output.push(radius * angle.sin());
        }
    }
    output
}

/// The argmax of every row of the logits.
///
/// The rows are independent, so they go to the thread pool: a block is 128
/// rows of 151,936 values, and one thread walks all of them.
fn argmax_rows(
    pool: &crate::core::thread_pool::ComputePool,
    logits: &[f32],
    vocab: usize,
    rows: usize,
) -> Result<Vec<u32>, String> {
    if logits.len() != rows * vocab {
        return Err("Invalid FLUNG logits shape for argmax".into());
    }
    let mut ids = vec![0u32; rows];
    let ids_ptr = ids.as_mut_ptr();
    let logits_ptr = logits.as_ptr();
    pool.compute(|worker, threads| {
        let start = rows * worker / threads;
        let end = rows * (worker + 1) / threads;
        for row in start..end {
            let values = unsafe {
                std::slice::from_raw_parts(logits_ptr.add(row * vocab), vocab)
            };
            let mut best = 0usize;
            let mut best_value = f32::NEG_INFINITY;
            for (index, &value) in values.iter().enumerate() {
                if value > best_value {
                    best = index;
                    best_value = value;
                }
            }
            // Every worker owns its own rows.
            unsafe { *ids_ptr.add(row) = best as u32 };
        }
    });
    Ok(ids)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn time_grid_is_linear_from_one_to_t_min() {
        let grid = time_grid(4);
        assert_eq!(grid.len(), 5);
        assert!((grid[0] - 1.0).abs() < 1e-7);
        assert!((grid[4] - T_MIN).abs() < 1e-7);
        for pair in grid.windows(2) {
            assert!((pair[0] - pair[1] - (1.0 - T_MIN) / 4.0).abs() < 1e-6);
        }
    }

    #[test]
    fn argmax_uses_the_first_index_on_ties() {
        let pool = crate::core::thread_pool::ComputePool::new(2);
        let ids = argmax_rows(&pool, &[1.0, 3.0, 3.0, 2.0], 4, 1).unwrap();
        assert_eq!(ids, [1]);
    }

    #[test]
    fn sde_backtrack_with_gamma_five_draws_fresh_noise_at_large_steps() {
        let mut rng = StdRng::seed_from_u64(7);
        let (output, t) = sde_backtrack(&[0.0; 8], 1.0, 0.5, &mut rng);
        assert_eq!(t, 1.0);
        assert!(output.iter().any(|value| *value != 0.0));
    }
}
