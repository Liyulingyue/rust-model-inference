//! Measure each stage on its first pass. Join short resident stages while
//! keeping the peak streaming allocation bounded by a single stage.
use super::{ComputePool, Result, Weights, Workspace, ACTION, TEXT, VIDEO};
use std::time::Duration;

#[derive(Clone, Copy)]
pub(super) enum Stage {
    Inputs,
    Layer(usize),
    Outputs,
}

#[derive(Default, Clone, Copy)]
pub(super) struct Cost {
    pub elapsed: Duration,
    pub dispatches: usize,
}

// Keep a wide margin to the device fence timeout and avoid monopolizing
// the shared submission lock on a long sequence. A larger stage runs alone.
const TARGET: Duration = Duration::from_millis(500);

impl Cost {
    fn extend(&mut self, next: Self) -> bool {
        if next.dispatches == 0
            || self.elapsed + next.elapsed > TARGET
            || self.dispatches + next.dispatches > 256
        {
            return false;
        }
        self.elapsed += next.elapsed;
        self.dispatches += next.dispatches;
        true
    }
}

pub(super) fn stages(depth: usize) -> Vec<(Stage, Cost)> {
    std::iter::once(Stage::Inputs)
        .chain((0..depth).map(Stage::Layer))
        .chain(std::iter::once(Stage::Outputs))
        .map(|stage| (stage, Cost::default()))
        .collect()
}

impl Workspace {
    pub(super) fn bind_batch(
        &mut self,
        w: &Weights<'_>,
        pool: &ComputePool,
        step: usize,
        first: usize,
        trace_blocks: bool,
    ) -> Result<usize> {
        let mut cost = Cost::default();
        let mut end = first;
        for index in first..self.stages.len() {
            let (stage, estimate) = self.stages[index];
            let fits = cost.extend(estimate);
            if !fits && index != first {
                break;
            }
            self.bind_stage(stage, w, pool, step)?;
            end += 1;
            // A just-bound stage can introduce transient buffers, even if
            // it was resident in the previous step. Fence before binding more.
            if !fits || trace_blocks || self.graph.needs_fence() {
                break;
            }
        }
        Ok(end)
    }

    pub(super) fn measure_batch(&mut self, first: usize, end: usize, cost: Cost) {
        if end == first + 1 {
            self.stages[first].1 = cost;
        } else if cost.elapsed > TARGET || cost.dispatches > 256 {
            // Recalibrate after a change of load or a longer first step of
            // a new request using the same arena.
            for (_, stage) in &mut self.stages[first..end] {
                *stage = Cost::default();
            }
        }
    }

    fn bind_stage(
        &mut self,
        stage: Stage,
        w: &Weights<'_>,
        pool: &ComputePool,
        step: usize,
    ) -> Result<()> {
        let shape = self.layout.shape;
        match stage {
            Stage::Inputs => {
                self.bind(&w.input.video, shape.rows[VIDEO], true, pool)?;
                self.bind(&w.input.action, shape.rows[ACTION], true, pool)?;
                if step == 0 {
                    self.bind(&w.input.text, shape.rows[TEXT], false, pool)?;
                    self.bind(&w.input.time_in, 2, false, pool)?;
                    self.bind(&w.input.time_out, 2, false, pool)?;
                }
            }
            Stage::Layer(layer) => {
                let block = &w.blocks[layer];
                for (stream, &rows) in block.streams.iter().zip(&shape.rows) {
                    if rows == 0 {
                        continue;
                    }
                    if step == 0 || !self.layout.cache_mod {
                        self.bind(&stream.modulation, 1, !self.layout.cache_mod, pool)?;
                    }
                    self.bind(&stream.qkv, rows, true, pool)?;
                    if let Some(u) = &stream.update {
                        for m in [&u.projection, &u.up, &u.down] {
                            self.bind(m, rows, true, pool)?;
                        }
                    }
                }
                if let Some(f) = &block.feature {
                    if step == 0 || !self.layout.cache_features {
                        self.bind(&f.input, shape.features, !self.layout.cache_features, pool)?;
                        self.bind(&f.kv, shape.features, !self.layout.cache_features, pool)?;
                    }
                }
            }
            Stage::Outputs => {
                for (i, h) in w.heads.iter().enumerate() {
                    if step == 0 {
                        self.bind(&h.scale, 1, false, pool)?;
                    }
                    self.bind(&h.output, shape.rows[i], true, pool)?;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stage_batches_stop_at_unknown_expensive_or_long_recordings() {
        let mut batch = Cost::default();
        let stage = |ms, dispatches| Cost {
            elapsed: Duration::from_millis(ms),
            dispatches,
        };
        assert!(!batch.extend(Cost::default()));
        assert!(batch.extend(stage(100, 120)));
        assert!(!batch.extend(stage(401, 1)));
        assert!(!batch.extend(stage(1, 137)));
        assert!(batch.extend(stage(400, 136)));
    }
}
