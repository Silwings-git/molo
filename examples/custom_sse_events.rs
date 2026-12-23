//! Self-contained custom SSE event example.
//!
//! A loopback OpenAI-compatible server sends progress events on
//! `zephyr.queue` before the model's answer. The client opts in with
//! [`OpenAiProvider::with_custom_sse_events`] and reads the progress events
//! and the normal reply from the same stream. No real provider is called.
//!
//! Run: `cargo run --example custom_sse_events --features openai`

use std::time::Duration;

use futures::StreamExt;
use molo::{ChatRequest, Message, OpenAiProvider, Provider, StreamEvent};

fn chunk(frame: &str) -> Vec<u8> {
    format!("{:x}\r\n{frame}\r\n", frame.len()).into_bytes()
}

async fn read_request(socket: &mut tokio::net::TcpStream) {
    use tokio::io::AsyncReadExt;

    let mut bytes = Vec::new();
    let mut buf = [0u8; 4096];
    loop {
        let n = match socket.read(&mut buf).await {
            Ok(0) | Err(_) => return,
            Ok(n) => n,
        };
        bytes.extend_from_slice(&buf[..n]);
        let Some(end) = bytes
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .map(|index| index + 4)
        else {
            continue;
        };
        let head = String::from_utf8_lossy(&bytes[..end]).to_ascii_lowercase();
        let content_length = head
            .lines()
            .find_map(|line| line.strip_prefix("content-length:"))
            .and_then(|value| value.trim().parse::<usize>().ok())
            .unwrap_or(0);
        if bytes.len() >= end + content_length {
            return;
        }
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    use tokio::io::AsyncWriteExt;

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let (first_seen_tx, first_seen_rx) = tokio::sync::oneshot::channel::<()>();

    // The local server sends the first progress event, then waits until the
    // client has received it before sending any model text.
    let server = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        read_request(&mut socket).await;
        socket
            .write_all(
                b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\nconnection: close\r\n\r\n",
            )
            .await
            .unwrap();
        socket
            .write_all(&chunk(
                "event: zephyr.queue\ndata: {\"status\":\"waiting\",\"position\":2}\n\n",
            ))
            .await
            .unwrap();
        socket.flush().await.unwrap();
        let _ = first_seen_rx.await;

        let rest = [
            "event: zephyr.queue\ndata: {\"status\":\"running\"}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"OK\"},\"finish_reason\":null}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":1,\"total_tokens\":11}}\n\n",
            "data: [DONE]\n\n",
        ];
        for frame in rest {
            tokio::time::sleep(Duration::from_millis(30)).await;
            socket.write_all(&chunk(frame)).await.unwrap();
        }
        socket.write_all(b"0\r\n\r\n").await.unwrap();
        socket.flush().await.unwrap();
    });

    let provider = OpenAiProvider::new(format!("http://{addr}"), "sk-local", "local-model")
        .with_custom_sse_events(["zephyr.queue"]);
    let request = ChatRequest {
        messages: vec![Message::user("Say OK")],
        ..Default::default()
    };
    let mut stream = provider.stream_chat(request).await?;
    let mut first_seen = Some(first_seen_tx);
    let mut text = String::new();

    while let Some(event) = stream.next().await {
        match event? {
            StreamEvent::Custom { event, data } => {
                println!("[custom {event}] {data}");
                if let Some(tx) = first_seen.take() {
                    let _ = tx.send(());
                }
            }
            StreamEvent::Delta(delta) => {
                print!("{delta}");
                text.push_str(&delta);
            }
            StreamEvent::Reasoning(_) | StreamEvent::ToolCall { .. } => {}
            StreamEvent::Done { reason, usage } => {
                println!("\ndone: {reason:?}, usage: {usage:?}");
            }
            // StreamEvent is non_exhaustive: ignore future variants.
            _ => {}
        }
    }

    server.await?;
    assert_eq!(text, "OK");
    Ok(())
}
