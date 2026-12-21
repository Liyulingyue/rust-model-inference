//! Speech conditioned on the Thinker's own rows, for both dictated text and live replies.
use super::{
    codec::Codec,
    net::{Net, Result},
    state,
    talker::Talker,
    Runtime,
};
use crate::models::qwen35::trunk::session::resident::{DecoderCache, Output};
use crate::{
    app::text::RuntimeOptions,
    core::{
        tensor::{GGMLType, TensorSource},
        tokenizer::EncodeOptions,
    },
    models::{hybrid::HybridTextModel, qwen35::trunk::HybridSession},
    ops::generation_runtime::{Finish, GeneratedText, GenerationRequest, TokenSink},
};
use std::sync::Arc;

pub(crate) struct Voice {
    pub(super) opts: RuntimeOptions,
    weights: Arc<dyn TensorSource>,
    pub(super) thinker: DecoderCache,
    pub(super) decision: DecoderCache,
    #[cfg(feature = "vulkan")]
    pub(super) encoder: super::device::Cache,
    #[cfg(feature = "vulkan")]
    decoder: super::device::Cache,
    #[cfg(feature = "vulkan")]
    pub(super) schedule: super::device::Schedule,
}
pub(crate) const SAMPLE_RATE: u32 = 24000;
type Emit<'a> = dyn FnMut(&[f32], usize) -> bool + 'a;
pub(super) type Session<'a, 'm> = HybridSession<'a, 'm, HybridTextModel<'m>>;

pub(super) fn feature(session: &Session<'_, '_>, id: u32) -> Result<Vec<f32>> {
    let mut row = session.embed_tokens(&[id])?;
    row.extend_from_slice(session.captured_row(0, 0)?);
    row.extend_from_slice(session.last_hidden_state()?);
    state::normalize(&mut row);
    #[cfg(feature = "parity-trace")]
    crate::parity_trace::report(crate::parity_trace::checkpoint_at(
        "edgeinstant.voice_feature",
        None,
        None,
        &[3, 2048],
        &row,
    ));
    Ok(row)
}

impl Voice {
    pub(crate) fn new(opts: RuntimeOptions, weights: Arc<dyn TensorSource>) -> Result<Self> {
        Runtime::new(opts.clone())?;
        let s = weights.as_ref();
        super::expect(s, "general.architecture", "edgeinstant_voice")?;
        super::expect(s, "edgeinstant.revision", super::REVISION)?;
        for (name, dims) in [
            ("talker.prefix", &[1024, 9, 1][..]),
            ("talker.text_embedding.proj.weight", &[6144, 1024]),
            ("state_head.pos", &[256, 49]),
            ("decision.temperature", &[2]),
        ] {
            super::tensor(s, name, dims, &[GGMLType::F32])?;
        }
        Ok(Self {
            opts,
            weights,
            thinker: DecoderCache::default(),
            decision: DecoderCache::default(),
            #[cfg(feature = "vulkan")]
            encoder: Default::default(),
            #[cfg(feature = "vulkan")]
            decoder: Default::default(),
            #[cfg(feature = "vulkan")]
            schedule: Default::default(),
        })
    }
    pub(super) fn net(&self) -> Net<'_> {
        Net {
            s: self.weights.as_ref(),
            pool: &self.opts.pool,
            #[cfg(feature = "vulkan")]
            device: None,
        }
    }

    pub(super) fn conversation(
        &self,
        history: &[String],
        max_tokens: usize,
    ) -> Result<GenerationRequest> {
        use crate::prompt::jinja::{render_tokens, template_from_source, ChatMessage};
        let system = self
            .weights
            .metadata("edgeinstant.reply_prompt")
            .and_then(|m| m.to_string_val())
            .ok_or("Missing EdgeInstant reply prompt")?;
        let template = template_from_source(&|key| self.opts.source.metadata(key).cloned())
            .ok_or("Missing EdgeInstant chat template")??;
        let mut messages = vec![ChatMessage::text("system", system)];
        let user = super::user_prompt("Listen to the user's speech and answer.", 1, 0, None)?;
        for text in history {
            messages.push(ChatMessage::text("user", &user));
            messages.push(ChatMessage::text("assistant", text));
        }
        messages.push(ChatMessage::text("user", &user));
        let ids = render_tokens(
            self.opts.tokenizer.as_ref(),
            &template,
            &messages,
            true,
            Some(false),
        )?;
        Ok(GenerationRequest::new(ids, max_tokens))
    }

    pub(crate) fn synthesize(
        &self,
        text: &str,
        seed: u64,
        greedy: bool,
        emit: &mut Emit<'_>,
    ) -> Result<()> {
        #[cfg(feature = "parity-trace")]
        let _trace = super::outer_trace_scope();
        let text = text.trim();
        let ids = self.opts.tokenizer.encode(
            text,
            EncodeOptions {
                add_special: false,
                parse_special: true,
            },
        );
        if ids.is_empty() || ids.len() > 896 || ids.iter().any(|&id| id >= 248044) {
            return Err(
                "EdgeInstant speech requires 1..896 text tokens without reserved tags".into(),
            );
        }
        // The official speak() conditions forced text on one second of silence.
        let request = self.conversation(&[], ids.len())?;
        let audio = [vec![0.; 16000]];
        let plan = super::media::Plan::new(&self.opts, &request, &audio)?;
        let mut model = HybridTextModel::from_source(self.opts.source.as_ref())?;
        let mut session = self.thinker.lease(
            &mut model,
            &self.opts.source,
            super::runtime::cache_capacity(&self.opts, plan.ids.len() + ids.len()),
            self.opts.prefill_batch_size,
            self.opts.pool.clone(),
            self.opts.compute,
            self.opts.kv_format,
            Output::Fixed,
        )?;
        session.enable_streaming()?;
        // Only this immutable one-second silence prompt may be resumed.
        // Reply audio, conversation history and forced tokens never enter it.
        session.fixed_prefix(&plan.ids, |session| {
            let mut embeddings = session.embed_tokens(&plan.ids)?;
            plan.inject(&self.opts, &audio, &mut embeddings, Some(self))?;
            session.step_features(&embeddings, &plan.positions)
        })?;
        session.enable_hidden_rows(&[16])?;
        #[cfg(feature = "vulkan")]
        let lease = self.decoder.acquire(self.opts.compute, true)?;
        let net = self.net();
        #[cfg(feature = "vulkan")]
        let net = super::net::Net {
            device: lease.graph.as_ref(),
            ..net
        };
        let mut stream = Speech::new(self, net, seed, greedy, emit);
        for (i, id) in ids.into_iter().enumerate() {
            let p = plan.next + i;
            let input = session.embed_tokens(&[id])?;
            session.step_features(&input, &[[p, p, p, 0]])?;
            if !stream.push(Some(&feature(&session, id)?))? {
                return Ok(());
            }
        }
        stream.push(None)?;
        Ok(())
    }

    pub(crate) fn reply(
        &self,
        request: &GenerationRequest,
        audio: &[Vec<f32>],
        sink: &mut dyn TokenSink,
        emit: &mut Emit<'_>,
    ) -> Result<GeneratedText> {
        let s = &request.sampling;
        let offsets = std::cell::RefCell::new(vec![0usize]);
        let mut report = |pcm: &[f32], completed: usize| emit(pcm, offsets.borrow()[completed]);
        #[cfg(feature = "vulkan")]
        let lease = self.decoder.acquire(self.opts.compute, true)?;
        let net = self.net();
        #[cfg(feature = "vulkan")]
        let net = super::net::Net {
            device: lease.graph.as_ref(),
            ..net
        };
        let mut speech = Speech::new(
            self,
            net,
            s.seed.unwrap_or_else(rand::random),
            s.temperature == 0.,
            &mut report,
        );
        let mut result = Runtime::new(self.opts.clone())?
            .run(
                request,
                audio,
                Some(sink),
                Some(self),
                Some(&mut |row, bytes| {
                    offsets.borrow_mut().push(bytes);
                    speech.push(Some(row))
                }),
            )?
            .1;
        if !result.token_ids.is_empty()
            && result.finish != Finish::Cancelled
            && !speech.push(None)?
        {
            result.finish = Finish::Cancelled;
        }
        Ok(result)
    }

    /// Run the Apple Auto speech decoder on a separate worker while the
    /// microphone and the next text token use Vulkan. One queued feature
    /// bounds lookahead. Offsets are recorded only as the talker consumes
    /// them, so playback acknowledgements still describe audible text.
    #[cfg(all(feature = "vulkan", target_os = "macos", target_arch = "aarch64"))]
    pub(super) fn concurrent_reply(
        &self,
        request: &GenerationRequest,
        audio: &[Vec<f32>],
        sink: &mut dyn TokenSink,
        emit: &mut (dyn FnMut(&[f32], usize) -> bool + Send),
    ) -> Result<GeneratedText> {
        use crate::compute::{ComputePolicy, UsedBackend};
        let runtime = Runtime::new(self.opts.clone())?;
        let seed = request.sampling.seed.unwrap_or_else(rand::random);
        let greedy = request.sampling.temperature == 0.;
        std::thread::scope(|scope| {
            let (tx, rx) = std::sync::mpsc::sync_channel::<Option<(Vec<f32>, usize)>>(1);
            let speech = scope.spawn(move || -> Result<bool> {
                let _cpu = ComputePolicy::Cpu.cpu_scope();
                let offsets = std::cell::RefCell::new(vec![0usize]);
                let mut report =
                    |pcm: &[f32], completed: usize| emit(pcm, offsets.borrow()[completed]);
                let mut stream = Speech::new(self, self.net(), seed, greedy, &mut report);
                self.opts
                    .compute
                    .trace("duplex_speech", UsedBackend::Cpu, 1);
                for packet in rx {
                    let Some((row, bytes)) = packet else {
                        return stream.push(None);
                    };
                    offsets.borrow_mut().push(bytes);
                    if !stream.push(Some(&row))? {
                        return Ok(false);
                    }
                }
                Ok(false)
            });
            let result = runtime.run(
                request,
                audio,
                Some(sink),
                Some(self),
                Some(&mut |row, bytes| Ok(tx.send(Some((row.to_vec(), bytes))).is_ok())),
            );
            if let Ok((_, text)) = &result {
                if !text.token_ids.is_empty() && text.finish != Finish::Cancelled {
                    let _ = tx.send(None);
                }
            }
            drop(tx);
            let completed = speech.join().map_err(|_| "Speech worker panicked")??;
            let mut result = result?.1;
            if !completed && !result.token_ids.is_empty() {
                result.finish = Finish::Cancelled;
            }
            Ok(result)
        })
    }
}

struct Speech<'a> {
    #[cfg(feature = "vulkan")]
    schedule: &'a super::device::Schedule,
    #[cfg(feature = "vulkan")]
    warmed: bool,
    net: Net<'a>,
    talker: Talker,
    codec: Codec,
    emit: &'a mut Emit<'a>,
}
impl<'a> Speech<'a> {
    fn new(
        _voice: &'a Voice,
        net: Net<'a>,
        seed: u64,
        greedy: bool,
        emit: &'a mut Emit<'a>,
    ) -> Self {
        Self {
            net,
            #[cfg(feature = "vulkan")]
            schedule: &_voice.schedule,
            #[cfg(feature = "vulkan")]
            warmed: false,
            talker: Talker::new(seed, greedy),
            codec: Codec::new(),
            emit,
        }
    }
    // Consume exactly one text feature, then continue with padding until the
    // read head requests another. None at a read boundary drains through EOS.
    fn push(&mut self, mut feature: Option<&[f32]>) -> Result<bool> {
        loop {
            // Let the microphone through during cold weight uploads and
            // while the consumer waits on the network or plays the result.
            #[cfg(feature = "vulkan")]
            let permit = (self.warmed && self.net.device.is_some()).then(|| self.schedule.enter());
            let Some(codes) = self.talker.advance(self.net, feature.take())? else {
                break;
            };
            let pcm = self.codec.decode(self.net, &codes)?;
            #[cfg(feature = "vulkan")]
            {
                drop(permit);
                self.warmed = true;
            }
            if !(self.emit)(&pcm, self.talker.completed) {
                return Ok(false);
            }
            if self.talker.needs_text() {
                break;
            }
        }
        Ok(true)
    }
}
