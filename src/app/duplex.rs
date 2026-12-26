//! Shared JSONL/WebSocket event loop for live voice. Model work stays off the I/O thread.
pub(crate) mod minicpmo;
use crate::{format::wav::pcm16_bytes, models::edgeinstant::Voice};
use crate::{
    models::edgeinstant::duplex::{
        Action, Detector, MicrophoneFrame, Playback, Reading, Trigger, Turn, FRAME,
    },
    ops::generation_runtime::{Flow, TokenSink},
};
use axum::extract::ws::{Message, WebSocket};
use base64::{engine::general_purpose::STANDARD, Engine as _};
use serde::Deserialize;
use serde_json::{json, Value};
use std::sync::Arc;
use std::{
    sync::atomic::{AtomicBool, Ordering},
    time::Duration,
};
use tokio::sync::{mpsc, OwnedSemaphorePermit};
use tokio::{
    io::{self, AsyncBufReadExt, AsyncWriteExt, BufReader, Lines, Stdin},
    time::timeout,
};

#[derive(Deserialize)]
#[serde(tag = "type", deny_unknown_fields)]
enum Command {
    #[serde(rename = "session.update")]
    Configure {
        auto_response: Option<bool>,
        max_tokens: Option<usize>,
    },
    #[serde(rename = "input_audio_buffer.append")]
    Append {
        audio: String,
        playing: Option<bool>,
    },
    #[serde(rename = "input_audio_buffer.clear")]
    Clear,
    #[serde(rename = "input_audio_buffer.commit", alias = "response.create")]
    Commit,
    #[serde(rename = "response.cancel")]
    Cancel { response_id: u64 },
    #[serde(rename = "response.audio.ack")]
    Ack { response_id: u64, seq: usize },
}

enum Event {
    Reading(Reading),
    Failed(String),
    Decision(u64, usize, Result<(Action, [f32; 3]), String>),
    Text(u64, String),
    Audio(u64, Vec<u8>, usize),
    Done(u64, Result<(), String>),
    Backchannel(u64, Result<Vec<u8>, String>),
}

struct Output<'a> {
    id: u64,
    tx: &'a mpsc::Sender<Event>,
    stop: &'a AtomicBool,
}
impl TokenSink for Output<'_> {
    fn push_text(&mut self, chunk: &str) -> Flow {
        if self.stop.load(Ordering::Acquire)
            || self
                .tx
                .blocking_send(Event::Text(self.id, chunk.into()))
                .is_err()
        {
            Flow::Stop
        } else {
            Flow::Continue
        }
    }
}

struct Response {
    id: u64,
    stop: Arc<AtomicBool>,
    play: Playback,
    input: Vec<f32>,
    queued: tokio::task::AbortHandle,
}
impl Drop for Response {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        self.queued.abort();
    }
}

struct Session {
    voice: Arc<Voice>,
    mic: mpsc::Sender<MicrophoneFrame>,
    reset_window: bool,
    observed: usize,
    last_speech: Option<usize>,
    tx: mpsc::Sender<Event>,
    detector: Detector,
    frames: usize,
    start: usize,
    buffer: Vec<f32>,
    auto: bool,
    limit: usize,
    generation: u64,
    response: Option<Response>,
    history: Vec<(Vec<f32>, String)>,
    acked: bool,
    deciding: bool,
    backchannel: bool,
    worker: Arc<tokio::sync::Semaphore>,
    // A dropped socket must not admit another model while its workers unwind.
    slot: Option<Arc<OwnedSemaphorePermit>>,
}

impl Session {
    fn release_audio(&mut self, end: usize) {
        let n = (end - self.start) * FRAME;
        self.buffer.drain(..n);
        self.start = end;
    }
    fn discard(&mut self, end: usize) {
        self.release_audio(end);
        self.last_speech = None;
        self.detector.reset_turn();
        self.generation += 1;
    }
    fn settle(&mut self) -> Option<Value> {
        let mut r = self.response.take()?;
        r.stop.store(true, Ordering::Release);
        let heard = r.play.heard().to_owned();
        if !heard.is_empty() {
            self.history
                .push((std::mem::take(&mut r.input), heard.clone()));
            if self.history.len() > 2 {
                self.history.remove(0);
            }
        }
        self.generation += 1;
        Some(
            json!({"type":if r.play.complete(){"response.played"}else{"response.cancelled"},"response_id":r.id,"heard":heard,"seq":r.play.ack}),
        )
    }
    fn begin(&mut self, end: usize) -> Result<Value, String> {
        if end <= self.start || end > self.frames {
            return Err("No uncommitted audio".into());
        }
        if self.response.is_some() {
            return Err("Cancel or acknowledge the current response first".into());
        }
        let input = self.buffer[..(end - self.start) * FRAME].to_vec();
        let turn = Turn::new(&self.history, &input, self.limit);
        self.discard(end);
        let id = self.generation;
        let stop = Arc::new(AtomicBool::new(false));
        let cancel = stop.clone();
        let slot = self.slot.clone();
        let (voice, tx, worker) = (self.voice.clone(), self.tx.clone(), self.worker.clone());
        let job = tokio::spawn(async move {
            let Ok(permit) = worker.acquire_owned().await else {
                return;
            };
            if stop.load(Ordering::Acquire) || tx.is_closed() {
                return;
            }
            tokio::task::spawn_blocking(move || {
                let _permit = (permit, slot);
                if stop.load(Ordering::Acquire) || tx.is_closed() {
                    return;
                }
                let mut sink = Output {
                    id,
                    tx: &tx,
                    stop: &stop,
                };
                let mut emit = |samples: &[f32], end| {
                    if stop.load(Ordering::Acquire) {
                        return false;
                    }
                    match pcm16_bytes(samples) {
                        Ok(bytes) => tx.blocking_send(Event::Audio(id, bytes, end)).is_ok(),
                        Err(e) => {
                            let _ = tx.blocking_send(Event::Done(id, Err(e)));
                            false
                        }
                    }
                };
                let result = voice.answer(&turn, &mut sink, &mut emit).map(|_| ());
                let _ = tx.blocking_send(Event::Done(id, result));
            });
        });
        self.response = Some(Response {
            id,
            input,
            stop: cancel,
            play: Playback::default(),
            queued: job.abort_handle(),
        });
        Ok(json!({"type":"response.created","response_id":id}))
    }

    fn command(&mut self, cmd: Command) -> Result<Option<Value>, String> {
        match cmd {
            Command::Configure {
                auto_response,
                max_tokens,
            } => {
                if let Some(n) = max_tokens {
                    if !(1..=320).contains(&n) {
                        return Err("max_tokens must be in 1..320".into());
                    }
                    self.limit = n;
                }
                if let Some(auto) = auto_response {
                    self.auto = auto;
                    self.generation += 1;
                }
                Ok(Some(
                    json!({"type":"session.updated","auto_response":self.auto,"max_tokens":self.limit}),
                ))
            }
            Command::Append { audio, playing } => {
                let bytes = STANDARD
                    .decode(audio)
                    .map_err(|_| "Invalid base64 microphone data")?;
                if bytes.len() != FRAME * 2 {
                    return Err("Expected 2560 PCM16LE samples per frame".into());
                }
                if self.frames - self.start >= 96 {
                    return Err("Microphone buffer full, commit or clear it".into());
                }
                let samples: Vec<_> = bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&b| i16::from_le_bytes(b) as f32 / 32768.)
                    .collect();
                self.mic
                    .try_send(MicrophoneFrame {
                        samples: samples.clone(),
                        playing: playing.unwrap_or(self.acked),
                        reset: self.reset_window,
                        automatic: self.auto,
                    })
                    .map_err(|_| "Microphone queue full, wait for state events")?;
                self.reset_window = false;
                self.acked = false;
                self.frames += 1;
                self.buffer.extend(samples);
                Ok(None)
            }
            Command::Clear => {
                self.reset_window = true;
                self.discard(self.frames);
                Ok(Some(json!({"type":"input_audio_buffer.cleared"})))
            }
            Command::Commit => self.begin(self.frames).map(Some),
            Command::Cancel { response_id } => {
                self.current(response_id)?;
                Ok(self.settle())
            }
            Command::Ack { response_id, seq } => {
                let p = self.current(response_id)?;
                p.acknowledge(seq)?;
                let done = p.complete();
                self.acked = true;
                Ok(if done { self.settle() } else { None })
            }
        }
    }
    fn current(&mut self, id: u64) -> Result<&mut Playback, String> {
        self.response
            .as_mut()
            .filter(|x| x.id == id)
            .map(|x| &mut x.play)
            .ok_or_else(|| "Unknown response_id".into())
    }

    fn observe(&mut self, r: Reading, out: &mut Vec<Value>) {
        let covered = r.frame + 1 - self.observed;
        self.observed = r.frame + 1;
        out.push(json!({"type":"input_audio_buffer.state","frame":r.frame,"covered_frames":covered,"probabilities":r.scores,"playing":r.playing}));
        if r.frame < self.start {
            return;
        }
        let played = self.response.as_ref().is_some_and(|v| v.play.ack > 0);
        let (edge, trigger) = self.detector.observe(r, self.response.is_some(), played);
        if let Some((start, frame)) = edge {
            out.push(json!({"type":if start{"input_audio_buffer.speech_started"}else{"input_audio_buffer.speech_stopped"},"frame":frame}));
        }
        if !self.auto {
            return;
        }
        if r.speaking() {
            self.last_speech = Some(r.frame);
        }
        if !self.deciding {
            self.release_audio(self.detector.retain_from(r.frame).max(self.start));
        }
        let (voice, tx, id) = (self.voice.clone(), self.tx.clone(), self.generation);
        match trigger {
            Some(Trigger::BeforePlayback) => out.extend(self.settle()),
            Some(Trigger::Endpoint | Trigger::Interrupt) if !self.deciding => {
                let end = r.frame + 1;
                let input = &self.buffer[..(end - self.start) * FRAME];
                let mut history = self.history.clone();
                if let Some(reply) = self
                    .response
                    .as_ref()
                    .filter(|v| !v.play.heard().is_empty())
                {
                    history.push((reply.input.clone(), reply.play.heard().to_owned()));
                }
                let turn = Turn::new(&history, input, self.limit);
                self.deciding = true;
                let slot = self.slot.clone();
                tokio::task::spawn_blocking(move || {
                    let _slot = slot;
                    if tx.is_closed() {
                        return;
                    }
                    let _ = tx.blocking_send(Event::Decision(id, end, voice.candidate(&turn, r)));
                });
            }
            Some(Trigger::Backchannel(text)) if !self.backchannel => {
                self.backchannel = true;
                let slot = self.slot.clone();
                tokio::task::spawn_blocking(move || {
                    let _slot = slot;
                    if tx.is_closed() {
                        return;
                    }
                    let mut clip = Vec::new();
                    let result = voice
                        .synthesize(text, 42, true, &mut |pcm, _| {
                            clip.extend_from_slice(pcm);
                            clip.len() < 13200 && !tx.is_closed()
                        })
                        .and_then(|_| pcm16_bytes(&clip[..clip.len().min(13200)]));
                    let _ = tx.blocking_send(Event::Backchannel(id, result));
                });
            }
            _ => {}
        }
    }

    fn event(&mut self, event: Event, out: &mut Vec<Value>) -> Result<(), String> {
        match event {
            Event::Reading(r) => self.observe(r, out),
            Event::Failed(e) => return Err(e),
            Event::Decision(id, end, result) => {
                self.deciding = false;
                if self.generation != id {
                    return Ok(());
                }
                let (action, probabilities) = result?;
                if matches!(action, Action::Answer | Action::Ignore)
                    && self.last_speech.is_some_and(|frame| frame >= end)
                {
                    return Ok(());
                }
                out.push(json!({"type":"input_audio_buffer.decision","frame":end-1,"action":action.name(),"probabilities":probabilities}));
                match action {
                    Action::Answer => out.push(self.begin(end)?),
                    Action::Ignore => self.discard(end),
                    Action::Yield => out.extend(self.settle()),
                    _ => {}
                }
            }
            Event::Backchannel(id, result) => {
                self.backchannel = false;
                if self.generation == id {
                    out.push(
                        json!({"type":"response.backchannel","audio":STANDARD.encode(result?)}),
                    );
                }
            }
            Event::Text(id, delta) => {
                if let Ok(p) = self.current(id) {
                    p.text.push_str(&delta);
                    out.push(json!({"type":"response.text.delta","response_id":id,"delta":delta}));
                }
            }
            Event::Audio(id, pcm, end) => {
                if let Ok(p) = self.current(id) {
                    p.ends.push(end);
                    out.push(json!({"type":"response.audio.delta","response_id":id,"seq":p.ends.len(),"delta":STANDARD.encode(pcm)}));
                }
            }
            Event::Done(id, result) => {
                if let Ok(p) = self.current(id) {
                    if let Err(e) = result {
                        out.extend(self.settle());
                        return Err(e);
                    }
                    p.done = true;
                    out.push(json!({"type":"response.done","response_id":id,"frames":p.ends.len(),"text":p.text}));
                    if p.complete() {
                        out.extend(self.settle());
                    }
                }
            }
        }
        Ok(())
    }
}

enum Transport {
    Web(Box<WebSocket>),
    Stdio(Lines<BufReader<Stdin>>),
}
impl Transport {
    async fn recv<T: serde::de::DeserializeOwned>(&mut self) -> Option<Result<T, String>> {
        let line = match self {
            Self::Web(ws) => loop {
                match ws.recv().await? {
                    Ok(Message::Text(text)) => break text.to_string(),
                    Ok(Message::Ping(_) | Message::Pong(_)) => continue,
                    Ok(Message::Binary(_)) => return Some(Err("Use JSON text frames".into())),
                    _ => return None,
                }
            },
            Self::Stdio(input) => input.next_line().await.ok()??,
        };
        Some(serde_json::from_str(&line).map_err(|e| e.to_string()))
    }
    async fn send(&mut self, event: &Value) -> Result<(), String> {
        match self {
            Self::Web(ws) => ws
                .send(Message::Text(event.to_string().into()))
                .await
                .map_err(|e| e.to_string()),
            Self::Stdio(_) => {
                let mut stdout = io::stdout();
                stdout
                    .write_all(format!("{event}\n").as_bytes())
                    .await
                    .map_err(|e| e.to_string())?;
                stdout.flush().await.map_err(|e| e.to_string())
            }
        }
    }
}
pub(crate) fn stdio(voice: Arc<Voice>) -> Result<(), String> {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| e.to_string())?;
    let result = runtime.block_on(async {
        let input = BufReader::new(io::stdin()).lines();
        drive(Transport::Stdio(input), voice, None).await
    });
    runtime.shutdown_timeout(Duration::from_secs(2));
    result
}
pub(super) async fn run(ws: WebSocket, voice: Arc<Voice>, permit: OwnedSemaphorePermit) {
    let _ = drive(Transport::Web(Box::new(ws)), voice, Some(permit)).await;
}
async fn drive(
    mut transport: Transport,
    voice: Arc<Voice>,
    permit: Option<OwnedSemaphorePermit>,
) -> Result<(), String> {
    let (tx, mut rx) = mpsc::channel(128);
    let (mic, mut frames) = mpsc::channel(32);
    let permit = permit.map(Arc::new);
    let mut s = Session {
        slot: permit.clone(),
        voice: voice.clone(),
        mic,
        reset_window: false,
        observed: 0,
        last_speech: None,
        tx: tx.clone(),
        detector: Detector::default(),
        frames: 0,
        start: 0,
        buffer: Vec::new(),
        auto: true,
        limit: 320,
        generation: 0,
        response: None,
        history: Vec::new(),
        acked: false,
        deciding: false,
        backchannel: false,
        worker: Arc::new(tokio::sync::Semaphore::new(1)),
    };
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let mut pending = None;
        let result = voice.monitor(
            || {
                if tx.is_closed() {
                    None
                } else {
                    let first = pending.take().or_else(|| frames.blocking_recv())?;
                    let mut batch = vec![first];
                    while batch.last().is_some_and(|m| m.automatic) {
                        let Ok(frame) = frames.try_recv() else {
                            break;
                        };
                        // Manual frames, clear and playback transitions need
                        // their own state readings even under backpressure.
                        if !frame.automatic || frame.reset || frame.playing != batch[0].playing {
                            pending = Some(frame);
                            break;
                        }
                        batch.push(frame);
                    }
                    Some(batch)
                }
            },
            |r| tx.blocking_send(Event::Reading(r)).is_ok(),
        );
        if let Err(e) = result {
            let _ = tx.blocking_send(Event::Failed(e));
        }
    });
    let mut pending = vec![
        json!({"type":"session.created","input_rate":16000,"output_rate":24000,"frame_samples":FRAME,"auto_response":true}),
    ];
    loop {
        for event in pending.drain(..) {
            timeout(Duration::from_secs(5), transport.send(&event))
                .await
                .map_err(|_| "Voice client stalled")??;
        }
        let result = tokio::select! {
            event=rx.recv()=>match event{
                Some(Event::Failed(e))=>{
                    let _=timeout(Duration::from_secs(5),transport.send(&json!({"type":"error","message":e}))).await;
                    return Err(e);
                }
                Some(e)=>s.event(e,&mut pending),
                None=>break,
            },
            input=timeout(Duration::from_secs(300),transport.recv::<Command>())=>match input{
                Ok(Some(command))=>command.and_then(|cmd|s.command(cmd)).map(|e|pending.extend(e)),
                _=>break,
            }
        };
        if let Err(e) = result {
            pending.push(json!({"type":"error","message":e}));
        }
    }
    Ok(())
}
