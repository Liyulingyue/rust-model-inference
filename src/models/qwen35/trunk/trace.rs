//! `RMI_PARITY_TRACE` checkpoints for the Qwen3.5 / `qwen35moe` trunk.
//!
//! The names mirror what the pinned llama.cpp oracle emits from
//! `src/models/qwen35.cpp` / `src/models/qwen35moe.cpp` (see
//! `tools/oracle/qwen35/README.md`), so the compare script can join the two
//! traces on `(name, layer, step)` and diff raw F32 bit patterns with no
//! tolerance.
//!
//! This module exists because `moe.rs` previously hand-rolled its own dumper
//! gated on `RMI_MOE_DUMP`: six `OpenOptions::append` files with no layer or
//! token index and no length header. With 40 layers times N tokens every record
//! interleaved into the same six files, so no dump could be attributed to a
//! `(layer, token)` pair and no comparison could falsify anything -- the same
//! failure that already invalidated one oracle result on this branch. A keyed
//! checkpoint writes one record per `(name, layer, step)` instead, so a wrong
//! number is attributable.

#[cfg(feature = "parity-trace")]
thread_local! {
    static OUTER_TRACE_ONLY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Opt in at a model entry point whose own checkpoints must retain the
/// production batching. Only an explicit filter consisting entirely of the
/// model's checkpoints permits this. Restore the previous policy on exit.
#[cfg(feature = "parity-trace")]
pub(crate) struct OuterTraceScope {
    previous: bool,
    _thread_bound: std::marker::PhantomData<std::rc::Rc<()>>,
}

#[cfg(feature = "parity-trace")]
impl OuterTraceScope {
    pub(crate) fn new(prefix: &str) -> Self {
        let outer_only = std::env::var("RMI_PARITY_FILTER")
            .is_ok_and(|filter| outer_only_filter(&filter, prefix));
        Self::set(outer_only)
    }

    fn set(outer_only: bool) -> Self {
        let previous = OUTER_TRACE_ONLY.replace(outer_only);
        Self {
            previous,
            _thread_bound: std::marker::PhantomData,
        }
    }
}

#[cfg(feature = "parity-trace")]
impl Drop for OuterTraceScope {
    fn drop(&mut self) {
        OUTER_TRACE_ONLY.set(self.previous);
    }
}

#[cfg(feature = "parity-trace")]
fn outer_only_filter(filter: &str, prefix: &str) -> bool {
    !prefix.is_empty() && filter.split(',').all(|name| name.starts_with(prefix))
}

/// Preserve the original token-major contract for all trunk callers by
/// default, including when they use a model-qualified parity filter.
#[cfg(feature = "parity-trace")]
pub(crate) fn token_major() -> bool {
    std::env::var_os("RMI_PARITY_TRACE").is_some() && !OUTER_TRACE_ONLY.get()
}

/// Emit one checkpoint. A no-op unless the crate is built with the
/// `parity-trace` feature and `RMI_PARITY_TRACE` is set.
pub(crate) fn checkpoint(
    name: &str,
    layer: Option<usize>,
    step: usize,
    shape: &[usize],
    values: &[f32],
) {
    #[cfg(feature = "parity-trace")]
    crate::parity_trace::report(crate::parity_trace::checkpoint_at(
        name,
        layer,
        Some(step),
        shape,
        values,
    ));
    #[cfg(not(feature = "parity-trace"))]
    let _ = (name, layer, step, shape, values);
}

/// True when this checkpoint would actually be written. Lets a caller skip
/// staging a buffer that only exists to be dumped.
pub(crate) fn trace_enabled(name: &str) -> bool {
    #[cfg(feature = "parity-trace")]
    {
        crate::parity_trace::enabled(name)
    }
    #[cfg(not(feature = "parity-trace"))]
    {
        let _ = name;
        false
    }
}

/// Emit a per-layer checkpoint whose shape is one-dimensional.
pub(crate) fn layer_1d(name: &str, layer: usize, step: usize, values: &[f32]) {
    checkpoint(name, Some(layer), step, &[values.len()], values);
}

/// Emit a whole-model checkpoint (embedding, final norm, logits).
pub(crate) fn global(name: &str, step: usize, values: &[f32]) {
    checkpoint(name, None, step, &[values.len()], values);
}

/// Emit the integer top-k expert selection.
///
/// The oracle writes the I32 `ffn_moe_topk` node; expert ids are small integers
/// that survive the f32 round-trip exactly, so the Rust side emits them as an
/// ordinary checkpoint and stays joinable on `(name, layer, step)`. This is the
/// join key that proves routing agrees, as opposed to merely observing that the
/// output looks plausible.
pub(crate) fn ids(name: &str, layer: usize, step: usize, values: &[u32]) {
    #[cfg(feature = "parity-trace")]
    {
        let widened: Vec<f32> = values.iter().map(|value| *value as f32).collect();
        layer_1d(name, layer, step, &widened);
    }
    #[cfg(not(feature = "parity-trace"))]
    let _ = (name, layer, step, values);
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "parity-trace")]
    #[test]
    fn outer_trace_requires_an_explicit_model_only_filter_and_restores_scope() {
        use super::{outer_only_filter, OuterTraceScope, OUTER_TRACE_ONLY};

        assert!(outer_only_filter("model.input,model.logits", "model."));
        for filter in [
            "",
            "qwen4.hc_mixed",
            "qwen35.greedy_token_ids",
            "model.input,result_output",
        ] {
            assert!(!outer_only_filter(filter, "model."));
        }
        assert!(!OUTER_TRACE_ONLY.get());
        {
            let _outer = OuterTraceScope::set(true);
            assert!(OUTER_TRACE_ONLY.get());
            assert!(!std::thread::spawn(|| OUTER_TRACE_ONLY.get())
                .join()
                .unwrap());
            {
                let _inner = OuterTraceScope::set(false);
                assert!(!OUTER_TRACE_ONLY.get());
            }
            assert!(OUTER_TRACE_ONLY.get());
        }
        assert!(!OUTER_TRACE_ONLY.get());
    }

    /// The oracle writes `ffn_moe_topk` as I32; this side writes f32 so both
    /// traces share one join key. That only works if every expert id survives
    /// the widening exactly, which is what makes "the same experts were
    /// selected" checkable instead of merely plausible.
    #[test]
    fn expert_ids_survive_the_f32_widening_exactly() {
        let ids: Vec<u32> = (0..256).collect();
        let widened: Vec<f32> = ids.iter().map(|&value| value as f32).collect();
        assert_eq!(widened.len(), ids.len(), "no id may be dropped");
        for (got, want) in widened.iter().zip(&ids) {
            assert_eq!(
                *got as u32, *want,
                "expert id {want} must round-trip exactly"
            );
        }
    }

    /// Top-8 of 256 is the qwen35moe shape. The order is the descending-
    /// probability order, so the widened vector must keep that order rather
    /// than being sorted or de-duplicated on the way out.
    #[test]
    fn topk_order_is_preserved() {
        let chosen: Vec<u32> = vec![67, 140, 206, 3, 199, 12, 88, 251];
        let widened: Vec<f32> = chosen.iter().map(|&value| value as f32).collect();
        assert_eq!(
            widened,
            vec![67.0, 140.0, 206.0, 3.0, 199.0, 12.0, 88.0, 251.0]
        );
    }
}
