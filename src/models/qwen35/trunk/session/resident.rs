//! Exclusive reuse of a plain hybrid decoder. Each cache belongs to one
//! immutable model and one role. No lock is held across a callback or a
//! dispatch. A concurrent caller can make progress with its own session.
use super::*;
use crate::core::tensor::TensorSource;
use std::ops::{Deref, DerefMut};
#[cfg(feature = "vulkan")]
use std::sync::Mutex;
#[cfg(feature = "vulkan")]
use std::sync::Weak;

pub(crate) const MAX_IDLE_CAPACITY: usize = 2048;

pub(crate) struct DecoderCache {
    #[cfg(feature = "vulkan")]
    idle: Mutex<Option<Idle>>,
    max_idle_capacity: usize,
}

impl Default for DecoderCache {
    fn default() -> Self {
        Self {
            #[cfg(feature = "vulkan")]
            idle: Mutex::new(None),
            max_idle_capacity: MAX_IDLE_CAPACITY,
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Output {
    Features,
    Fixed,
    Logits,
}

#[cfg(feature = "vulkan")]
#[derive(PartialEq, Clone, Copy)]
struct Key {
    capacity: usize,
    batch: usize,
    layers: usize,
    kv: KvFormat,
    output: Output,
    features: bool,
    policy: ComputePolicy,
}

#[cfg(feature = "vulkan")]
struct Idle {
    key: Key,
    source: Weak<dyn TensorSource>,
    gpu: Qwen35VulkanSession,
    prefix: Option<Prefix>,
}

#[cfg(feature = "vulkan")]
struct Prefix {
    ids: Vec<u32>,
    kv: KvCache,
    conv: Vec<f32>,
    ssm: Vec<f32>,
}

pub(crate) struct Lease<'a, 'm, M: HybridTrunkModel<'m>> {
    session: HybridSession<'a, 'm, M>,
    #[cfg(feature = "vulkan")]
    key: Key,
    #[cfg(feature = "vulkan")]
    owner: &'a DecoderCache,
    #[cfg(feature = "vulkan")]
    source: Weak<dyn TensorSource>,
    #[cfg(feature = "vulkan")]
    saved_ids: Option<Vec<u32>>,
    #[cfg(feature = "vulkan")]
    prefix: Option<Prefix>,
}

impl<'a, 'm, M: HybridTrunkModel<'m>> Deref for Lease<'a, 'm, M> {
    type Target = HybridSession<'a, 'm, M>;
    fn deref(&self) -> &Self::Target {
        &self.session
    }
}
impl<'m, M: HybridTrunkModel<'m>> DerefMut for Lease<'_, 'm, M> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.session
    }
}

impl DecoderCache {
    pub(crate) fn with_max_idle_capacity(max_idle_capacity: usize) -> Self {
        Self {
            #[cfg(feature = "vulkan")]
            idle: Mutex::new(None),
            max_idle_capacity,
        }
    }

    /// Only the same model instance can check out a device. The weak
    /// reference also prevents an allocator ABA hit after a model reload.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lease<'a, 'm, M: HybridTrunkModel<'m>>(
        &'a self,
        model: &'a mut M,
        _source: &Arc<dyn TensorSource>,
        capacity: usize,
        batch: usize,
        pool: Arc<ComputePool>,
        policy: ComputePolicy,
        kv: KvFormat,
        output: Output,
    ) -> Result<Lease<'a, 'm, M>, String> {
        if model.trunk().mtp.is_some() {
            return Err("Resident sessions require a plain trunk".into());
        }
        #[cfg(feature = "vulkan")]
        if model.stream_routing().is_some() {
            return Err("Resident sessions do not support loop routing".into());
        }
        let features = output != Output::Logits;
        #[cfg(feature = "parity-trace")]
        let features = features && !crate::models::qwen35::trunk::trace::token_major();
        #[cfg(feature = "vulkan")]
        let key = Key {
            capacity,
            batch,
            layers: model.trunk().config.n_layer_impl(),
            kv,
            output,
            features,
            policy,
        };
        #[cfg(feature = "vulkan")]
        let source = Arc::downgrade(_source);
        #[cfg(feature = "vulkan")]
        let (reuse, prefix) = if policy.context().map_err(|e| e.to_string())?.is_some() {
            let idle = self
                .idle
                .lock()
                .map_err(|_| "Poisoned decoder cache")?
                .take();
            if let Some(mut idle) = idle.filter(|i| i.key == key && i.source.ptr_eq(&source)) {
                let reset = idle.gpu.set_capture_after(&[]).and_then(|()| {
                    if idle.prefix.is_none() {
                        idle.gpu.reset()
                    } else {
                        Ok(())
                    }
                });
                match reset {
                    Ok(()) => {
                        if std::env::var_os("RMI_COMPUTE_TRACE").is_some() {
                            eprintln!(
                                "compute decoder_reused=true layers={} capacity={capacity}",
                                key.layers
                            );
                        }
                        (Some(idle.gpu), idle.prefix)
                    }
                    Err(e) if policy == ComputePolicy::Vulkan => return Err(e.to_string()),
                    Err(e) => {
                        eprintln!("[GPU] Discarding stale decoder: {e}");
                        (None, None)
                    }
                }
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };
        let session = HybridSession::new_with_options(
            model,
            capacity,
            batch,
            pool,
            policy,
            0,
            false,
            kv,
            features,
            #[cfg(feature = "vulkan")]
            reuse,
        )?;
        Ok(Lease {
            session,
            #[cfg(feature = "vulkan")]
            key,
            #[cfg(feature = "vulkan")]
            owner: self,
            #[cfg(feature = "vulkan")]
            source,
            #[cfg(feature = "vulkan")]
            saved_ids: None,
            #[cfg(feature = "vulkan")]
            prefix,
        })
    }
}

impl<'a, 'm, M: HybridTrunkModel<'m>> Lease<'a, 'm, M> {
    /// Only for an immutable prefix (including any media). Suffix KV writes
    /// are append-only. Rewind the device cursor and restore both copies of
    /// the recurrent state before a fresh continuation. Auto needs the host
    /// shadow even on a hit, in case a later device dispatch fails.
    pub(crate) fn fixed_prefix(
        &mut self,
        ids: &[u32],
        prepare: impl FnOnce(&mut HybridSession<'a, 'm, M>) -> Result<(), String>,
    ) -> Result<(), String> {
        let s = &mut self.session;
        #[cfg(feature = "vulkan")]
        if self.key.output != Output::Fixed || s.processed_tokens != 0 {
            return Err("Fixed prompts require a fresh speech decoder".into());
        }
        #[cfg(feature = "vulkan")]
        if let Some(prefix) = self.prefix.take() {
            let gpu = s.gpu.as_mut().ok_or("Missing resident decoder")?;
            let hit = ids == prefix.ids;
            let restored = if hit {
                gpu.rewind(ids.len())
                    .and_then(|()| gpu.restore_recurrent_state(&prefix.conv, &prefix.ssm))
            } else {
                gpu.reset()
            };
            if let Err(e) = restored {
                if self.key.policy == ComputePolicy::Vulkan {
                    return Err(e.to_string());
                }
                // No logical positions have been committed on the host yet.
                // Rebuild the prompt on CPU without using a partial restore.
                eprintln!("[GPU] Discarding cached prefix: {e}");
                s.gpu = None;
                s.full_model_gpu_failed = true;
            } else if hit {
                s.mtp_state_backup = Some((prefix.conv, prefix.ssm));
                s.restore_mtp_state();
                s.kv_cache = prefix.kv;
                self.saved_ids = Some(prefix.ids);
                s.processed_tokens = ids.len();
                s.next_position = ids.len();
                if std::env::var_os("RMI_COMPUTE_TRACE").is_some() {
                    eprintln!("compute prefix_reused=true rows={}", ids.len());
                }
                return Ok(());
            }
        }
        prepare(s)?;
        if s.processed_tokens != ids.len() || s.next_position != ids.len() {
            return Err("Expected a contiguous fixed prefix".into());
        }
        #[cfg(feature = "vulkan")]
        if s.gpu.is_some() && self.key.features && self.key.capacity <= self.owner.max_idle_capacity
        {
            s.save_mtp_state();
            self.saved_ids = Some(ids.to_vec());
        }
        Ok(())
    }
}

#[cfg(feature = "vulkan")]
impl<'m, M: HybridTrunkModel<'m>> Drop for Lease<'_, 'm, M> {
    fn drop(&mut self) {
        if self.key.capacity > self.owner.max_idle_capacity || std::thread::panicking() {
            return;
        }
        let Some(gpu) = self.session.gpu.take() else {
            return;
        };
        if let Ok(mut slot) = self.owner.idle.lock() {
            if slot.is_some() {
                return;
            }
            let prefix = self
                .session
                .mtp_state_backup
                .take()
                .and_then(|(conv, ssm)| {
                    let ids = self.saved_ids.take()?;
                    let kv =
                        std::mem::replace(&mut self.session.kv_cache, KvCache::new_f32(0, 0, 0));
                    Some(Prefix { ids, kv, conv, ssm })
                });
            *slot = Some(Idle {
                key: self.key,
                gpu,
                prefix,
                source: self.source.clone(),
            });
        }
    }
}
