//! Explicit one-second Omni units over the existing voice transport.
//! The reader remains responsive to cancellation while both workers run.
use super::{
    io, json, pcm16_bytes, timeout, BufReader, Duration, Ordering, OwnedSemaphorePermit, Transport,
    Value, WebSocket, STANDARD,
};
use crate::app::{
    minicpmo::{read_reference, reference_base64, seed},
    CliOptions,
};
use crate::models::minicpmo::{
    conversation::VoiceEngine,
    duplex::{Chunk, Session, SAMPLES},
    speech::{Talker, SAMPLE_RATE},
};
use base64::Engine as _;
use serde::Deserialize;
use std::{
    collections::VecDeque,
    sync::{atomic::AtomicU64, Arc},
};
use tokio::io::AsyncBufReadExt;
use tokio::sync::mpsc;

#[derive(Deserialize)]
#[serde(tag = "type", deny_unknown_fields)]
enum Command {
    #[serde(rename = "session.update")]
    Update {
        reference_audio: Option<String>,
        temperature: Option<f32>,
        tts_temperature: Option<f32>,
        seed: Option<u64>,
    },
    #[serde(rename = "input_audio_buffer.append")]
    Append {
        audio: String,
        image: Option<String>,
    },
    #[serde(rename = "input_audio_buffer.clear")]
    Clear,
    #[serde(rename = "input_audio_buffer.commit")]
    Commit,
    #[serde(rename = "response.cancel")]
    Cancel { response_id: u64 },
    #[serde(rename = "session.finish")]
    Finish,
}

struct Config {
    reference: Option<Vec<f32>>,
    temperature: f32,
    tts_temperature: f32,
    seed: u64,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            reference: None,
            temperature: 0.7,
            tts_temperature: 0.8,
            seed: 42,
        }
    }
}

#[derive(Default)]
struct Input {
    samples: Vec<f32>,
    image: Option<Vec<u8>>,
}

impl Input {
    fn append(&mut self, audio: &str, image: Option<&str>) -> Result<(), String> {
        if audio.len() > (2 * SAMPLES).div_ceil(3) * 4 {
            return Err("Append at most one second of PCM16".into());
        }
        let bytes = STANDARD
            .decode(audio)
            .map_err(|_| "Expected base64 audio")?;
        if bytes.is_empty() || bytes.len() % 2 != 0 || bytes.len() > 2 * SAMPLES {
            return Err("Expected 1–16000 mono PCM16 samples".into());
        }
        if let Some(data) = image {
            if self.image.is_some() || data.is_empty() || data.len() > 1024 * 1024 {
                return Err("Expected one frame up to 1 MiB per unit".into());
            }
            self.image = Some(
                STANDARD
                    .decode(data)
                    .map_err(|_| "Expected a base64 frame")?,
            );
        }
        self.samples.extend(
            bytes
                .chunks_exact(2)
                .map(|p| f32::from(i16::from_le_bytes([p[0], p[1]])) / 32768.),
        );
        Ok(())
    }

    fn take(&mut self) -> Self {
        self.samples.resize(self.samples.len().max(SAMPLES), 0.);
        Self {
            samples: self.samples.drain(..SAMPLES).collect(),
            image: self.image.take(),
        }
    }

    fn frame(&self) -> Result<Option<image::RgbImage>, String> {
        let Some(bytes) = &self.image else {
            return Ok(None);
        };
        let mut reader = image::ImageReader::new(std::io::Cursor::new(bytes))
            .with_guessed_format()
            .map_err(|e| e.to_string())?;
        let mut limits = image::Limits::default();
        limits.max_image_width = Some(4096);
        limits.max_image_height = Some(4096);
        limits.max_alloc = Some(64 * 1024 * 1024);
        reader.limits(limits);
        reader
            .decode()
            .map(|im| Some(im.into_rgb8()))
            .map_err(|e| format!("Invalid duplex frame: {e}"))
    }
}

struct Render {
    id: u64,
    chunk: Chunk,
}

struct Events {
    tx: mpsc::Sender<Result<Value, String>>,
    cancelled: Arc<AtomicU64>,
}

impl Events {
    fn send(&self, event: Value) -> Result<(), String> {
        self.tx
            .blocking_send(Ok(event))
            .map_err(|_| "duplex closed".into())
    }
    fn cancelled(&self, id: u64) -> bool {
        self.tx.is_closed() || id <= self.cancelled.load(Ordering::Acquire)
    }
}

fn listen(
    engine: &VoiceEngine,
    cfg: &Config,
    mut mic: mpsc::Receiver<Input>,
    speech: mpsc::Sender<Render>,
    out: &Events,
) -> Result<(), String> {
    let _scope = engine.compute.enter_legacy_scope();
    let mut session = Session::new(engine, cfg.reference.as_deref(), cfg.temperature, cfg.seed)?;
    let mut frame = 0;
    let mut id = 0;
    let mut active = false;
    let mut text = engine.llm.tokenizer.streaming_decoder(false);
    while let Some(input) = mic.blocking_recv() {
        if out.tx.is_closed() {
            break;
        }
        // Keep the cancelled id until listen or turn end. A continuation
        // already queued by the microphone must not open a fresh response.
        if active && out.cancelled(id) {
            session.interrupt()?;
        }
        let result = session.step(&input.samples, input.frame()?.as_ref(), &|| {
            out.tx.is_closed()
        })?;
        out.send(json!({"type":"input_audio_buffer.decision","frame":frame,"action":if result.speech.is_some(){"speak"}else{"listen"},"token_ids":result.tokens}))?;
        frame += 1;
        let Some(chunk) = result.speech else {
            active = false;
            continue;
        };
        if !active {
            id += 1;
            text = engine.llm.tokenizer.streaming_decoder(false);
            out.send(json!({"type":"response.created","response_id":id}))?;
        }
        active = !chunk.end;
        if out.cancelled(id) {
            continue;
        }
        let mut delta = String::new();
        for token in chunk.text_tokens() {
            delta.push_str(&text.push(token));
        }
        if chunk.end {
            delta.push_str(&text.finish());
            text = engine.llm.tokenizer.streaming_decoder(false);
        }
        if !delta.is_empty() {
            out.send(json!({"type":"response.text.delta","response_id":id,"delta":delta}))?;
        }
        speech
            .blocking_send(Render { id, chunk })
            .map_err(|_| "speech worker stopped")?;
    }
    Ok(())
}

fn emit_audio(
    out: &Events,
    id: u64,
    seq: &mut usize,
    pad: bool,
    pcm: &[f32],
) -> Result<(), String> {
    *seq += 1;
    let mut bytes = pcm16_bytes(pcm)?;
    if pad && bytes.len() < SAMPLE_RATE * 2 {
        let padding = SAMPLE_RATE * 2 - bytes.len();
        bytes.resize(SAMPLE_RATE * 2, 0);
        bytes.rotate_right(padding);
    }
    out.send(json!({"type":"response.audio.delta","response_id":id,"seq":*seq,"delta":STANDARD.encode(bytes)}))
}

fn render(
    engine: &VoiceEngine,
    cfg: &Config,
    mut queue: mpsc::Receiver<Render>,
    out: &Events,
) -> Result<(), String> {
    let _scope = engine.compute.enter_legacy_scope();
    let mut talker = Talker::new(&engine.speech, cfg.seed)?;
    #[cfg(feature = "vulkan")]
    let mut template = engine
        .speech
        .prepare_voice(cfg.reference.as_deref(), &|| out.tx.is_closed())?;
    #[cfg(not(feature = "vulkan"))]
    let mut template = None;
    let mut stream = None;
    let mut seq = 0;
    let mut current = 0;
    while let Some(Render { id, chunk }) = queue.blocking_recv() {
        let cancel = || out.cancelled(id);
        if cancel() {
            continue;
        }
        let first = current != id;
        if first {
            current = id;
            seq = 0;
            talker.reset();
            if template.is_none() {
                template = Some(
                    engine
                        .speech
                        .voice(cfg.reference.as_deref(), &|| out.tx.is_closed())?,
                );
            }
            stream = template
                .clone()
                .map(|v| v.stream(&engine.speech, cfg.seed.wrapping_add(id - 1)));
        }
        let result = chunk.render(
            &mut talker,
            stream.as_mut().ok_or("Missing speech stream")?,
            first,
            cfg.tts_temperature,
            &cancel,
            &mut |pcm| emit_audio(out, id, &mut seq, !chunk.end, pcm),
        );
        if !cancel() {
            result?;
            if chunk.end {
                out.send(json!({"type":"response.done","response_id":id,"frames":seq}))?;
                stream = None;
            }
        }
    }
    // A half-closed microphone may leave a final partial utterance.
    if let Some(mut stream) = stream {
        let cancel = || out.cancelled(current);
        if !cancel() {
            let flushed = stream.push(&[], true, &cancel, &mut |pcm| {
                emit_audio(out, current, &mut seq, false, pcm)
            });
            if !cancel() {
                flushed?;
                out.send(json!({"type":"response.done","response_id":current,"frames":seq,"incomplete":true}))?;
            }
        }
    }
    Ok(())
}

fn start(
    engine: Arc<VoiceEngine>,
    cfg: Config,
    mic: mpsc::Receiver<Input>,
    out: Events,
    permit: Option<OwnedSemaphorePermit>,
) {
    tokio::task::spawn_blocking(move || {
        // Keep the generation slot until both workers have observed shutdown.
        let _permit = permit;
        let (speech, queue) = mpsc::channel(8);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                if let Err(e) = render(&engine, &cfg, queue, &out) {
                    let _ = out.tx.blocking_send(Err(e));
                }
            });
            if let Err(e) = listen(&engine, &cfg, mic, speech, &out) {
                let _ = out.tx.blocking_send(Err(e));
            }
        })
    });
}

async fn send(transport: &mut Transport, event: Value) -> Result<(), String> {
    timeout(Duration::from_secs(5), transport.send(&event))
        .await
        .map_err(|_| "Voice client stalled")?
}

async fn drive(
    mut transport: Transport,
    engine: Arc<VoiceEngine>,
    mut cfg: Config,
    permit: Option<OwnedSemaphorePermit>,
) -> Result<(), String> {
    let (tx, mut events) = mpsc::channel(32);
    let cancelled = Arc::new(AtomicU64::new(0));
    let (mic, inputs) = mpsc::channel::<Input>(16);
    let mut setup = Some((
        inputs,
        Events {
            tx,
            cancelled: cancelled.clone(),
        },
        permit,
    ));
    let mut mic = Some(mic);
    let mut pending = Input::default();
    let mut active = VecDeque::new();
    send(&mut transport,json!({"type":"session.created","input_rate":SAMPLES,"output_rate":SAMPLE_RATE,"frame_samples":SAMPLES,"auto_response":true})).await?;
    let stdio = matches!(transport, Transport::Stdio(_));
    loop {
        // Keep a slot for the partial PCM unit on commit or EOF. Backpressure
        // stdin, but keep the socket readable for cancellation while draining.
        let can_read = !stdio || mic.as_ref().is_some_and(|tx| tx.capacity() > 1);
        let command = tokio::select! {
            result=events.recv()=>{
                let Some(result)=result else{break};
                let event=match result{
                    Ok(event)=>event,
                    Err(e)=>{
                        send(&mut transport,json!({"type":"error","message":e})).await?;
                        return Err(e)
                    }
                };
                if let Some(id)=event["response_id"].as_u64(){
                    if id<=cancelled.load(Ordering::Acquire){continue}
                    match event["type"].as_str(){
                        Some("response.created")=>active.push_back(id),
                        Some("response.done")=>{active.pop_front();},
                        _=>{}
                    }
                }
                send(&mut transport,event).await?;
                continue
            }
            input=timeout(Duration::from_secs(300),transport.recv::<Command>()),if can_read=>match input{
                Ok(Some(cmd))=>cmd,
                Ok(None) if stdio=>Ok(Command::Finish),
                _=>return Ok(())
            }
        };
        let result: Result<Option<Value>, String> = async {
            let command = command?;
            if mic.is_none() && !matches!(command, Command::Cancel { .. }) {
                return Err("Microphone already finished".into());
            }
            let mut finish = false;
            match command {
                Command::Update {
                    reference_audio,
                    temperature,
                    tts_temperature,
                    seed,
                } => {
                    if setup.is_none() {
                        return Err("Update the session before sending the first unit".into());
                    }
                    if [temperature, tts_temperature]
                        .into_iter()
                        .flatten()
                        .any(|x| !(0.0..=2.).contains(&x))
                    {
                        return Err("Temperatures must be in [0,2]".into());
                    }
                    if let Some(encoded) = reference_audio {
                        if engine.speech.reference.is_none() {
                            return Err("Voice cloning requires reference.gguf".into());
                        }
                        cfg.reference = Some(
                            tokio::task::spawn_blocking(move || reference_base64(&encoded))
                                .await
                                .map_err(|e| e.to_string())??,
                        );
                    }
                    cfg.temperature = temperature.unwrap_or(cfg.temperature);
                    cfg.tts_temperature = tts_temperature.unwrap_or(cfg.tts_temperature);
                    cfg.seed = seed.unwrap_or(cfg.seed);
                    return Ok(Some(json!({"type":"session.updated"})));
                }
                Command::Clear => {
                    pending = Input::default();
                    return Ok(Some(json!({"type":"input_audio_buffer.cleared"})));
                }
                Command::Cancel { response_id } => {
                    if active.front() != Some(&response_id) {
                        return Err("No such active response".into());
                    }
                    active.pop_front();
                    cancelled.store(response_id, Ordering::Release);
                    return Ok(Some(
                        json!({"type":"response.cancelled","response_id":response_id}),
                    ));
                }
                Command::Append { audio, image } => {
                    if image.is_some() && engine.vision.is_none() {
                        return Err("Duplex frames require --mmproj".into());
                    }
                    if mic.as_ref().is_some_and(|tx| tx.capacity() <= 1) {
                        return Err("Microphone queue full, retry after a decision".into());
                    }
                    pending.append(&audio, image.as_deref())?;
                    if pending.samples.len() < SAMPLES {
                        return Ok(None);
                    }
                }
                Command::Commit => {
                    if pending.samples.is_empty() {
                        return Ok(Some(json!({"type":"input_audio_buffer.committed"})));
                    }
                }
                Command::Finish => finish = true,
            }
            if !pending.samples.is_empty() {
                let slot = mic
                    .as_ref()
                    .ok_or("Already finished")?
                    .try_reserve()
                    .map_err(|_| "Microphone queue full, wait for a decision")?;
                if let Some((inputs, out, permit)) = setup.take() {
                    start(
                        engine.clone(),
                        std::mem::take(&mut cfg),
                        inputs,
                        out,
                        permit,
                    );
                }
                slot.send(pending.take());
            }
            if finish {
                mic.take();
                setup.take();
            }
            Ok(None)
        }
        .await;
        match result {
            Ok(Some(event)) => send(&mut transport, event).await?,
            Ok(None) => {}
            Err(e) => send(&mut transport, json!({"type":"error","message":e})).await?,
        }
    }
    send(&mut transport, json!({"type":"session.closed"})).await
}

pub(crate) fn stdio(engine: Arc<VoiceEngine>, opts: &CliOptions) -> Result<(), String> {
    let cfg = Config {
        reference: read_reference(opts)?,
        temperature: opts.temperature.unwrap_or(0.7),
        seed: seed(opts)?,
        ..Config::default()
    };
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| e.to_string())?;
    let result = runtime.block_on(async {
        drive(
            Transport::Stdio(BufReader::new(io::stdin()).lines()),
            engine,
            cfg,
            None,
        )
        .await
    });
    runtime.shutdown_timeout(Duration::from_secs(2));
    result
}

pub(crate) async fn run(ws: WebSocket, engine: Arc<VoiceEngine>, permit: OwnedSemaphorePermit) {
    let _ = drive(
        Transport::Web(Box::new(ws)),
        engine,
        Config::default(),
        Some(permit),
    )
    .await;
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn duplex_rejects_bad_frames_without_queuing_audio() {
        let mut input = Input::default();
        assert!(input.append("AAAA", None).is_err());
        assert!(input.append("AAA=", Some("???")).is_err());
        assert!(input.samples.is_empty());
        assert!(input
            .append(&STANDARD.encode(vec![0; SAMPLES * 2 + 2]), None)
            .is_err());
        assert!(serde_json::from_str::<Command>(
            r#"{"type":"session.update","reference_path":"/tmp/test"}"#
        )
        .is_err());
        let (tx, mut rx) = mpsc::channel(1);
        let out = Events {
            tx,
            cancelled: Arc::new(AtomicU64::new(5)),
        };
        assert!(out.cancelled(5));
        assert!(!out.cancelled(6));
        let mut seq = 0;
        emit_audio(&out, 6, &mut seq, true, &[0.5]).unwrap();
        let frame = rx.try_recv().unwrap().unwrap();
        assert_eq!(frame["seq"], 1);
        let pcm = STANDARD.decode(frame["delta"].as_str().unwrap()).unwrap();
        assert_eq!(pcm.len(), SAMPLE_RATE * 2);
        assert!(pcm[..pcm.len() - 2].iter().all(|&x| x == 0));
        assert_ne!(&pcm[pcm.len() - 2..], &[0, 0]);
        drop(rx);
        assert!(out.cancelled(6));
    }
    #[test]
    fn microphone_preserves_partial_pcm_and_frame() {
        let mut pcm = Input::default();
        assert!(pcm.append("AA==", None).is_err());
        pcm.append(&STANDARD.encode([0, 128, 255, 127]), Some("AQ=="))
            .unwrap();
        pcm.append(&STANDARD.encode([0; SAMPLES * 2]), None)
            .unwrap();
        let unit = pcm.take();
        assert_eq!(unit.samples.len(), SAMPLES);
        assert_eq!(unit.samples[0], -1.);
        assert!(unit.samples[1] > 0.999);
        assert_eq!(unit.image, Some(vec![1]));
        assert_eq!(pcm.samples, [0., 0.]);
        assert!(pcm.image.is_none());
        assert_eq!(pcm.take().samples, vec![0.; SAMPLES]);
    }
}
