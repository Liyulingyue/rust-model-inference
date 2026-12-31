//! JSONL and WebSocket framing, shared deadlines and session handshake.
use axum::extract::ws::{Message, WebSocket};
use serde_json::Value;
use std::time::Duration;
use tokio::{
    io::{self, AsyncBufReadExt, AsyncWriteExt, BufReader, Lines, Stdin},
    time::timeout,
};

pub(super) enum Transport {
    Web(Box<WebSocket>),
    Stdio(Lines<BufReader<Stdin>>),
}
impl Transport {
    pub(super) fn stdio<F>(drive: impl FnOnce(Self) -> F) -> Result<(), String>
    where
        F: std::future::Future<Output = Result<(), String>>,
    {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|e| e.to_string())?;
        let result = runtime
            .block_on(async { drive(Self::Stdio(BufReader::new(io::stdin()).lines())).await });
        runtime.shutdown_timeout(Duration::from_secs(2));
        result
    }

    pub(super) async fn command<T: serde::de::DeserializeOwned>(
        &mut self,
    ) -> Result<Option<Result<T, String>>, tokio::time::error::Elapsed> {
        timeout(Duration::from_secs(300), self.recv()).await
    }

    pub(super) async fn send(&mut self, event: Value) -> Result<(), String> {
        timeout(Duration::from_secs(5), self.write(event))
            .await
            .map_err(|_| "Voice client stalled")?
    }

    pub(super) async fn start(
        &mut self,
        frame_samples: usize,
        output_rate: usize,
    ) -> Result<(), String> {
        self.send(serde_json::json!({"type":"session.created","input_rate":16000,"output_rate":output_rate,"frame_samples":frame_samples,"auto_response":true})).await
    }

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
    async fn write(&mut self, event: Value) -> Result<(), String> {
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
