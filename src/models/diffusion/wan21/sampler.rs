//! Wan2.1's flow-matching schedules and deterministic solvers.
use super::Solver;
use crate::models::diffusion::flow_unipc::FlowUniPc;

pub(super) enum Sampler {
    UniPc(FlowUniPc),
    Dpm(Dpm),
}

impl Sampler {
    pub(super) fn new(solver: Solver, steps: usize, shift: f64) -> Result<Self, String> {
        if steps == 0 || !shift.is_finite() || shift <= 0.0 {
            return Err("invalid Wan schedule parameters".into());
        }
        // Wan's UniPC takes its endpoint from the F32 training schedule. DPM++
        // uses a separate F64 linspace whose first sigma is exactly one.
        let max = match solver {
            Solver::UniPc => f64::from(0.999_f32),
            Solver::DpmPlusPlus => 1.0,
        };
        let mut sigmas = Vec::with_capacity(steps + 1);
        let mut timesteps = Vec::with_capacity(steps);
        let stride = -max / steps as f64;
        for i in 0..steps {
            let base = max + i as f64 * stride;
            let sigma = shift * base / (1.0 + (shift - 1.0) * base);
            sigmas.push(sigma as f32);
            timesteps.push((sigma * 1000.0) as u32);
        }
        sigmas.push(0.0);
        if sigmas.windows(2).any(|w| w[0] <= w[1]) {
            return Err("Wan schedule does not have strictly decreasing F32 sigmas".into());
        }
        Ok(match solver {
            Solver::UniPc => Self::UniPc(FlowUniPc::from_schedule(sigmas, timesteps)),
            Solver::DpmPlusPlus => Self::Dpm(Dpm {
                sigmas,
                timesteps,
                index: 0,
                previous: None,
            }),
        })
    }

    pub(super) fn timesteps(&self) -> &[u32] {
        match self {
            Self::UniPc(s) => &s.timesteps,
            Self::Dpm(s) => &s.timesteps,
        }
    }

    pub(super) fn sigmas(&self) -> &[f32] {
        match self {
            Self::UniPc(s) => &s.sigmas,
            Self::Dpm(s) => &s.sigmas,
        }
    }

    pub(super) fn step(
        &mut self,
        flow: &[f32],
        t: u32,
        sample: &[f32],
    ) -> Result<Vec<f32>, String> {
        match self {
            Self::UniPc(s) => s.step(flow, t, sample),
            Self::Dpm(s) => s.step(flow, t, sample),
        }
    }
}

pub(super) struct Dpm {
    sigmas: Vec<f32>,
    timesteps: Vec<u32>,
    index: usize,
    previous: Option<Vec<f32>>,
}

impl Dpm {
    fn step(&mut self, flow: &[f32], t: u32, sample: &[f32]) -> Result<Vec<f32>, String> {
        if self.timesteps.get(self.index) != Some(&t)
            || flow.is_empty()
            || flow.len() != sample.len()
            || self
                .previous
                .as_ref()
                .is_some_and(|m| m.len() != sample.len())
        {
            return Err("invalid Wan DPM++ timestep or input shape".into());
        }
        let sigma = self.sigmas[self.index];
        let next = self.sigmas[self.index + 1];
        let x0 = sample
            .iter()
            .zip(flow)
            .map(|(&x, &v)| x - sigma * v)
            .collect::<Vec<_>>();
        // The final official first-order update has sigma_t=0 and returns x0.
        let updated = if next == 0.0 {
            x0.clone()
        } else {
            let lambda = |s: f32| (1.0 - s).ln() - s.ln();
            let h = lambda(next) - lambda(sigma);
            let coeff = (1.0 - next) * (-h).exp_m1();
            let signal = next / sigma;
            match &self.previous {
                None => sample
                    .iter()
                    .zip(&x0)
                    .map(|(&x, &m)| signal * x - coeff * m)
                    .collect(),
                Some(previous) => {
                    let inv_r = h / (lambda(sigma) - lambda(self.sigmas[self.index - 1]));
                    sample
                        .iter()
                        .zip(&x0)
                        .zip(previous)
                        .map(|((&x, &m), &p)| {
                            signal * x - coeff * m - (0.5 * coeff) * (inv_r * (m - p))
                        })
                        .collect()
                }
            }
        };
        if updated.iter().any(|v| !v.is_finite()) {
            return Err("Wan DPM++ produced a non-finite latent".into());
        }
        self.previous = Some(x0);
        self.index += 1;
        Ok(updated)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unipc_reports_the_shared_solver_on_invalid_steps() {
        let mut s = Sampler::new(Solver::UniPc, 4, 5.0).unwrap();
        let error = s.step(&[0.0], 0, &[0.0]).unwrap_err();
        assert!(error.starts_with("UniPC timestep mismatch"), "{error}");
    }

    #[test]
    fn released_four_step_timesteps() {
        let s = Sampler::new(Solver::UniPc, 4, 5.).unwrap();
        assert_eq!(s.timesteps(), [999, 937, 833, 624]);
        let s = Sampler::new(Solver::DpmPlusPlus, 4, 5.).unwrap();
        assert_eq!(s.timesteps(), [1000, 937, 833, 625]);
        assert_eq!(s.sigmas().last(), Some(&0.));
    }

    #[test]
    fn constant_flow_recovers_the_clean_sample() {
        for solver in [Solver::UniPc, Solver::DpmPlusPlus] {
            let mut s = Sampler::new(solver, 4, 5.).unwrap();
            let mut x = vec![0.5 + 2.0 * s.sigmas()[0]];
            for t in s.timesteps().to_vec() {
                x = s.step(&[2.], t, &x).unwrap();
            }
            assert!((x[0] - 0.5).abs() < 1e-5, "{solver:?}: {x:?}");
        }
    }

    #[test]
    fn varying_flow_matches_the_official_four_step_solvers() {
        let flows = [
            [2., -1., 0.25],
            [-1., 3., 0.75],
            [3., -2., -0.75],
            [0.5, 0.75, -0.5],
        ];
        // CPU F32 output of both released schedulers at shift 5 with the
        // same sample and varying predictions. Constant flow cannot catch
        // reversed UniC coefficient axes in the second-order solve.
        for (solver, expected) in [
            (
                Solver::UniPc,
                [
                    [0.12493122, 0.8625344, -1.2156336],
                    [0.33679172, 0.40637022, -1.3117328],
                    [-0.8645834, 1.5436475, -0.9398613],
                    [-1.1769271, 1.075132, -0.6275176],
                ],
            ),
            (
                Solver::DpmPlusPlus,
                [
                    [0.125, 0.8625, -1.215625],
                    [0.22916669, 0.55, -1.29375005],
                    [-0.81249976, 1.4874998, -0.9812501],
                    [-1.1249998, 1.0187498, -0.6687501],
                ],
            ),
        ] {
            let mut sampler = Sampler::new(solver, flows.len(), 5.0).unwrap();
            let mut sample = vec![0.25, 0.8, -1.2];
            for ((t, flow), expected) in sampler
                .timesteps()
                .to_vec()
                .into_iter()
                .zip(flows)
                .zip(expected)
            {
                sample = sampler.step(&flow, t, &sample).unwrap();
                for (&actual, expected) in sample.iter().zip(expected) {
                    assert!(
                        (actual - expected).abs() < 2e-6,
                        "{solver:?} at {t}: {actual} vs {expected}"
                    );
                }
            }
        }
    }
}
