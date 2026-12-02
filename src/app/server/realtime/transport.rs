use super::{AppState, Backend, ClientEvent, Session, SileroVadModel};
use axum::{
    extract::{
        ws::{Message, Utf8Bytes, WebSocket, WebSocketUpgrade},
        Query, State,
    },
    http::StatusCode,
    response::{IntoResponse, Response},
};
use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine as _};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{hash_map::Entry, HashMap, VecDeque},
    sync::{Arc, Mutex},
    time::Duration,
};
use tokio::{
    sync::{mpsc, Semaphore},
    time::{sleep, timeout, Instant},
};

const MAX_MESSAGE_BYTES: usize = 2 * 1024 * 1024;
const MAX_REPLAY_BYTES: usize = 8 * 1024 * 1024;
const MAX_REPLAY_EVENTS: usize = 4096;
const MAX_DETACHED_SESSIONS: usize = 16;
const REPLAY_TTL: Duration = Duration::from_secs(120);
const DISCONNECT_GRACE: Duration = Duration::from_secs(30);
const IDLE_TIMEOUT: Duration = Duration::from_secs(300);
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);
const SEND_TIMEOUT: Duration = Duration::from_secs(5);

type TokenDigest = [u8; 32];

struct Resume {
    socket: WebSocket,
    proof: TokenDigest,
    cursor: u64,
}

pub(super) struct Sessions {
    handles: Mutex<HashMap<String, mpsc::Sender<Resume>>>,
    detached: Semaphore,
}

impl Sessions {
    pub(super) fn new() -> Self {
        Self {
            handles: Mutex::new(HashMap::new()),
            detached: Semaphore::new(MAX_DETACHED_SESSIONS),
        }
    }

    fn register(&self, id: &str) -> Option<(Registration<'_>, mpsc::Receiver<Resume>)> {
        let mut handles = self.handles.lock().unwrap();
        let Entry::Vacant(entry) = handles.entry(id.to_owned()) else {
            return None;
        };
        let (sender, receiver) = mpsc::channel(1);
        entry.insert(sender);
        Some((
            Registration {
                sessions: self,
                id: id.to_owned(),
            },
            receiver,
        ))
    }

    fn lookup(&self, id: &str) -> Option<mpsc::Sender<Resume>> {
        self.handles.lock().unwrap().get(id).cloned()
    }
}

struct Registration<'a> {
    sessions: &'a Sessions,
    id: String,
}

impl Drop for Registration<'_> {
    fn drop(&mut self) {
        self.sessions.handles.lock().unwrap().remove(&self.id);
    }
}

#[derive(Deserialize)]
pub(in crate::app::server) struct RealtimeQuery {
    model: Option<String>,
    duplex: Option<String>,
    autostart: Option<String>,
    resume: Option<String>,
}

fn disabled(value: &str) -> bool {
    matches!(value, "0" | "false" | "off")
}

pub(in crate::app::server) async fn handle(
    State(state): State<AppState>,
    Query(query): Query<RealtimeQuery>,
    ws: WebSocketUpgrade,
) -> Response {
    if query.model.is_some_and(|model| model != state.model_name) {
        return (StatusCode::NOT_FOUND, "unknown realtime model").into_response();
    }
    if query.duplex.as_deref().is_some_and(disabled) {
        return (StatusCode::BAD_REQUEST, "this endpoint requires duplex").into_response();
    }
    let Backend::AudioChat(backend) = state.model.as_ref() else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let Some(realtime) = &backend.realtime else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let sessions = Arc::clone(&realtime.sessions);
    let vad = Arc::clone(&realtime.vad);
    let resume_only = query.autostart.as_deref().is_some_and(disabled)
        || query
            .resume
            .as_deref()
            .is_some_and(|value| !disabled(value));
    ws.max_message_size(MAX_MESSAGE_BYTES)
        .max_frame_size(MAX_MESSAGE_BYTES)
        .on_upgrade(move |socket| async move {
            if resume_only {
                receive_resume(socket, &sessions).await;
            } else {
                run(socket, state, vad, &sessions).await;
            }
        })
}

#[derive(Deserialize)]
#[serde(tag = "type")]
enum Handshake {
    #[serde(rename = "session.resume")]
    Resume {
        session_id: String,
        resume_token: String,
        last_received_server_event_seq: u64,
    },
}

async fn receive_resume(mut socket: WebSocket, sessions: &Sessions) {
    let Ok(Some(message)) = timeout(HANDSHAKE_TIMEOUT, async {
        while let Some(Ok(message)) = socket.recv().await {
            match message {
                Message::Close(_) => break,
                Message::Ping(_) | Message::Pong(_) => (),
                message => return Some(message),
            }
        }
        None
    })
    .await
    else {
        return;
    };
    let request = match message {
        Message::Text(text) => serde_json::from_str::<Handshake>(text.as_str()).ok(),
        _ => None,
    };
    let Some(Handshake::Resume {
        session_id,
        resume_token,
        last_received_server_event_seq,
    }) = request.filter(
        |Handshake::Resume {
             session_id,
             resume_token,
             ..
         }| { !session_id.is_empty() && !resume_token.is_empty() },
    )
    else {
        handshake_error(
            &mut socket,
            "invalid_session_resume",
            "session.resume requires a session ID, token and non-negative event sequence",
        )
        .await;
        return;
    };
    let Some(sender) = sessions.lookup(&session_id) else {
        expired(&mut socket).await;
        return;
    };
    let resume = Resume {
        socket,
        proof: token_digest(&resume_token),
        cursor: last_received_server_event_seq,
    };
    if let Err(error) = sender.try_send(resume) {
        match error {
            mpsc::error::TrySendError::Full(mut request) => {
                handshake_error(
                    &mut request.socket,
                    "session_resume_conflict",
                    "another attachment is pending",
                )
                .await;
            }
            mpsc::error::TrySendError::Closed(mut request) => expired(&mut request.socket).await,
        }
    }
}

#[derive(Default)]
struct Journal {
    entries: VecDeque<JournalEntry>,
    bytes: usize,
    sequence: u64,
    dropped_through: u64,
}

struct JournalEntry {
    frame: Utf8Bytes,
    sequence: u64,
    recorded_at: Instant,
}

#[derive(Debug, PartialEq, Eq)]
enum ReplayError {
    Gap,
    Future,
}

impl Journal {
    fn push(&mut self, now: Instant, frame: Utf8Bytes) {
        self.prune(now);
        self.sequence += 1;
        self.bytes += frame.len();
        self.entries.push_back(JournalEntry {
            frame,
            sequence: self.sequence,
            recorded_at: now,
        });
        while self.bytes > MAX_REPLAY_BYTES || self.entries.len() > MAX_REPLAY_EVENTS {
            self.drop_front();
        }
    }

    fn drop_front(&mut self) {
        let old = self.entries.pop_front().unwrap();
        self.bytes -= old.frame.len();
        self.dropped_through = old.sequence;
    }

    fn prune(&mut self, now: Instant) {
        while self
            .entries
            .front()
            .is_some_and(|entry| now.duration_since(entry.recorded_at) >= REPLAY_TTL)
        {
            self.drop_front();
        }
    }

    fn acknowledge(&mut self, cursor: u64) -> Result<(), String> {
        if cursor > self.sequence {
            return Err("server_event_seq is newer than the session".into());
        }
        while self
            .entries
            .front()
            .is_some_and(|entry| entry.sequence <= cursor)
        {
            self.drop_front();
        }
        Ok(())
    }

    fn replay_after(
        &mut self,
        cursor: u64,
        now: Instant,
    ) -> Result<impl Iterator<Item = &Utf8Bytes>, ReplayError> {
        self.prune(now);
        if cursor < self.dropped_through {
            return Err(ReplayError::Gap);
        }
        if cursor > self.sequence {
            return Err(ReplayError::Future);
        }
        Ok(self
            .entries
            .iter()
            .filter(move |entry| entry.sequence > cursor)
            .map(|entry| &entry.frame))
    }
}

fn token_digest(token: &str) -> TokenDigest {
    Sha256::digest(token.as_bytes()).into()
}

fn new_token() -> String {
    URL_SAFE_NO_PAD.encode(rand::random::<[u8; 32]>())
}

fn verifies(expected: &TokenDigest, observed: &TokenDigest) -> bool {
    expected
        .iter()
        .zip(observed)
        .fold(0, |different, (a, b)| different | (a ^ b))
        == 0
}

struct Transport {
    socket: Option<WebSocket>,
    journal: Journal,
    credential: TokenDigest,
    recovery: Option<TokenDigest>,
    generation: u64,
}

impl Transport {
    async fn emit(&mut self, session: &Session, events: Vec<Value>) {
        for mut event in events {
            let sequence = self.journal.sequence + 1;
            event["server_event_seq"] = json!(sequence);
            event["event_id"] = json!(format!("evt_{}_{sequence}", session.id));
            event["session_id"] = json!(session.id);
            event["epoch"] = json!(session.epoch);
            if event["type"] == "session.updated" {
                event["attachment_generation"] = json!(self.generation);
            }
            let frame: Utf8Bytes = event.to_string().into();
            self.journal.push(Instant::now(), frame.clone());
            if let Some(socket) = &mut self.socket {
                if !send(socket, Message::Text(frame)).await {
                    self.socket = None;
                }
            }
        }
    }

    async fn attach(&mut self, session: &Session, state: &AppState, mut request: Resume) -> bool {
        if !verifies(&self.credential, &request.proof)
            && !self
                .recovery
                .as_ref()
                .is_some_and(|digest| verifies(digest, &request.proof))
        {
            handshake_error(
                &mut request.socket,
                "invalid_resume_token",
                "Invalid duplex session resume token",
            )
            .await;
            return false;
        }
        let frames = match self.journal.replay_after(request.cursor, Instant::now()) {
            Ok(frames) => frames,
            Err(ReplayError::Gap) => {
                send_json(&mut request.socket, json!({
                    "type":"session.resync_required","session_id":session.id,"reason":"journal_gap",
                })).await;
                return false;
            }
            Err(ReplayError::Future) => {
                handshake_error(
                    &mut request.socket,
                    "session_resume_conflict",
                    "replay cursor is newer than the session",
                )
                .await;
                return false;
            }
        };

        let previous = self.socket.take();
        let previous_generation = self.generation;
        let token = new_token();
        self.credential = token_digest(&token);
        self.generation += 1;
        let resumed = json!({
            "type":"session.resumed","session_id":session.id,"session":session.describe(state),
            "attachment_generation":self.generation,"resume_token":token,
        });
        let delivered = timeout(SEND_TIMEOUT, async {
            request
                .socket
                .send(Message::Text(resumed.to_string().into()))
                .await?;
            for frame in frames {
                request.socket.send(Message::Text(frame.clone())).await?;
            }
            Ok::<_, axum::Error>(())
        })
        .await;
        if matches!(delivered, Ok(Ok(()))) {
            self.socket = Some(request.socket);
            self.recovery = None;
        } else {
            // After a partial delivery the client may know either credential.
            self.recovery = Some(request.proof);
        }
        if let Some(mut socket) = previous {
            let replaced = json!({
                "type":"session.replaced","session_id":session.id,
                "attachment_generation":previous_generation,
            });
            let _ = timeout(SEND_TIMEOUT, async {
                socket
                    .send(Message::Text(replaced.to_string().into()))
                    .await?;
                socket.send(Message::Close(None)).await
            })
            .await;
        }
        self.socket.is_some()
    }
}

async fn run(socket: WebSocket, state: AppState, vad: Arc<SileroVadModel>, sessions: &Sessions) {
    let token = new_token();
    let mut transport = Transport {
        socket: Some(socket),
        journal: Journal::default(),
        credential: token_digest(&token),
        recovery: None,
        generation: 1,
    };
    let mut session = Session::new(vad);
    let Some((_registration, mut resumes)) = sessions.register(&session.id) else {
        return;
    };
    let (updates, mut receiver) = mpsc::channel(16);
    transport.emit(&session, vec![json!({
        "type":"session.created","attachment_generation":1,"session":session.describe(&state),
        "resume_token":token,
    })]).await;

    let deadline = sleep(IDLE_TIMEOUT);
    tokio::pin!(deadline);
    let mut detached = None;
    loop {
        let attached = transport.socket.is_some();
        if attached {
            detached = None;
        } else if detached.is_none() {
            let Ok(permit) = sessions.detached.try_acquire() else {
                break;
            };
            detached = Some(permit);
            deadline.as_mut().reset(Instant::now() + DISCONNECT_GRACE);
        }
        let mut events = tokio::select! {
            message = async { transport.socket.as_mut().unwrap().recv().await }, if attached => {
                deadline.as_mut().reset(Instant::now() + IDLE_TIMEOUT);
                match message {
                    Some(Ok(Message::Text(text))) => handle_text(&mut session, &state, &mut transport.journal, text.as_str()),
                    Some(Ok(Message::Binary(_))) => vec![client_error("realtime requires JSON text frames", None)],
                    Some(Ok(Message::Ping(_) | Message::Pong(_))) => continue,
                    Some(Ok(Message::Close(_))) | Some(Err(_)) | None => {
                        transport.socket = None;
                        continue;
                    }
                }
            }
            Some(mut request) = resumes.recv() => {
                if !attached && deadline.is_elapsed() {
                    expired(&mut request.socket).await;
                    break;
                }
                if transport.attach(&session, &state, request).await {
                    deadline.as_mut().reset(Instant::now() + IDLE_TIMEOUT);
                }
                continue;
            }
            Some(update) = receiver.recv() => {
                if attached {
                    deadline.as_mut().reset(Instant::now() + IDLE_TIMEOUT);
                }
                session.update(update)
            }
            _ = &mut deadline, if !attached || (session.reply.is_none() && session.check.is_none()) => {
                if !attached {
                    break;
                }
                vec![json!({"type":"session.closed","reason":"timeout"})]
            }
        };
        let closed = events.iter().any(|event| event["type"] == "session.closed");
        if !closed {
            session.drive(&state, &updates, &mut events);
        }
        transport.emit(&session, events).await;
        if closed {
            if let Some(mut socket) = transport.socket.take() {
                let _ = send(&mut socket, Message::Close(None)).await;
            }
            break;
        }
    }
    resumes.close();
    if let Ok(mut request) = resumes.try_recv() {
        expired(&mut request.socket).await;
    }
}

fn handle_text(
    session: &mut Session,
    state: &AppState,
    journal: &mut Journal,
    text: &str,
) -> Vec<Value> {
    let mut event_id = None;
    let result = serde_json::from_str::<Value>(text)
        .map_err(|error| error.to_string())
        .and_then(|value| {
            event_id = value
                .get("event_id")
                .and_then(Value::as_str)
                .map(str::to_owned);
            serde_json::from_value(value).map_err(|error| error.to_string())
        })
        .and_then(|command| {
            if let ClientEvent::EventAck {
                server_event_seq: Some(cursor),
            } = command
            {
                journal.acknowledge(cursor)?;
            }
            session.handle(command, state)
        });
    result.unwrap_or_else(|message| vec![client_error(&message, event_id)])
}

fn client_error(message: &str, event_id: Option<String>) -> Value {
    json!({"type":"error","error":{"type":"invalid_request_error","code":"invalid_event",
        "message":message,"event_id":event_id}})
}

async fn expired(socket: &mut WebSocket) {
    handshake_error(
        socket,
        "session_resume_expired",
        "Unknown or expired duplex session",
    )
    .await;
}

async fn handshake_error(socket: &mut WebSocket, code: &str, error: &str) {
    send_json(socket, json!({"type":"error","error":error,"code":code})).await;
}

async fn send_json(socket: &mut WebSocket, value: Value) {
    let _ = send(socket, Message::Text(value.to_string().into())).await;
}

async fn send(socket: &mut WebSocket, message: Message) -> bool {
    matches!(
        timeout(SEND_TIMEOUT, socket.send(message)).await,
        Ok(Ok(()))
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn journal_replays_original_frames_and_acknowledges_only_valid_sequences() {
        let now = Instant::now();
        let mut journal = Journal::default();
        journal.push(now, "first audio".into());
        journal.push(now, "terminal event".into());
        assert_eq!(
            journal
                .replay_after(0, now)
                .unwrap()
                .map(|frame| frame.as_str())
                .collect::<Vec<_>>(),
            ["first audio", "terminal event"]
        );
        assert!(journal.acknowledge(3).is_err());
        assert!(matches!(
            journal.replay_after(3, now),
            Err(ReplayError::Future)
        ));
        journal.acknowledge(1).unwrap();
        journal.acknowledge(0).unwrap();
        assert!(matches!(
            journal.replay_after(0, now),
            Err(ReplayError::Gap)
        ));
        assert_eq!(
            journal
                .replay_after(1, now)
                .unwrap()
                .next()
                .unwrap()
                .as_str(),
            "terminal event"
        );
        assert!(matches!(
            journal.replay_after(1, now + REPLAY_TTL),
            Err(ReplayError::Gap)
        ));
        assert_eq!(
            journal.replay_after(2, now + REPLAY_TTL).unwrap().count(),
            0
        );
    }

    #[test]
    fn full_journal_reports_a_gap_and_keeps_the_recent_replay() {
        let now = Instant::now();
        let mut journal = Journal::default();
        journal.push(now, "x".repeat(MAX_REPLAY_BYTES).into());
        journal.push(now, "recent".into());
        assert!(matches!(
            journal.replay_after(0, now),
            Err(ReplayError::Gap)
        ));
        assert_eq!(
            journal
                .replay_after(1, now)
                .unwrap()
                .next()
                .unwrap()
                .as_str(),
            "recent"
        );
        assert_eq!(journal.bytes, "recent".len());
    }
}
