#![cfg(feature = "openai")]

//! Public-path coverage for custom SSE events through the `molo` facade.
//! Uses only a loopback HTTP server and synthetic SSE frames.

use futures::StreamExt;
use molo::{
    ChatRequest, FinishReason, Message, OpenAiProvider, Provider, ProviderRequestContext,
    RunContext, StreamEvent, Usage,
};

const SAMPLE: &str = concat!(
    "event: zephyr.queue\n",
    "data: {\"status\":\"waiting\",\"position\":2}\n",
    "\n",
    "event: zephyr.queue\n",
    "data: {\"status\":\"waiting\",\"position\":2}\n",
    "\n",
    "event: zephyr.queue\n",
    "data: {\"status\":\"running\"}\n",
    "\n",
    "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"OK\"},\"finish_reason\":null}]}\n",
    "\n",
    "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n",
    "\n",
    "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":1,\"total_tokens\":11}}\n",
    "\n",
    "data: [DONE]\n",
    "\n",
);

fn sse_response(body: &str) -> String {
    format!(
        "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\n\r\n{}",
        body.len(),
        body
    )
}

async fn one_shot_server(
    response: String,
) -> (std::net::SocketAddr, tokio::task::JoinHandle<String>) {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let mut bytes = Vec::new();
        let mut buf = [0u8; 8192];
        loop {
            let n = socket.read(&mut buf).await.unwrap();
            if n == 0 {
                break;
            }
            bytes.extend_from_slice(&buf[..n]);
            let Some(headers_end) = bytes
                .windows(4)
                .position(|window| window == b"\r\n\r\n")
                .map(|index| index + 4)
            else {
                continue;
            };
            let head = String::from_utf8_lossy(&bytes[..headers_end]).to_ascii_lowercase();
            let content_length = head
                .lines()
                .find_map(|line| line.strip_prefix("content-length:"))
                .and_then(|value| value.trim().parse::<usize>().ok())
                .unwrap_or(0);
            if bytes.len() >= headers_end + content_length {
                break;
            }
        }
        socket.write_all(response.as_bytes()).await.unwrap();
        String::from_utf8_lossy(&bytes).into_owned()
    });
    (addr, server)
}

fn request() -> ChatRequest {
    ChatRequest {
        messages: vec![Message::user("hi")],
        ..Default::default()
    }
}

fn expected_custom_events() -> Vec<StreamEvent> {
    vec![
        StreamEvent::Custom {
            event: "zephyr.queue".into(),
            data: serde_json::json!({"status": "waiting", "position": 2}),
        },
        StreamEvent::Custom {
            event: "zephyr.queue".into(),
            data: serde_json::json!({"status": "waiting", "position": 2}),
        },
        StreamEvent::Custom {
            event: "zephyr.queue".into(),
            data: serde_json::json!({"status": "running"}),
        },
        StreamEvent::Delta("OK".into()),
        StreamEvent::Done {
            reason: FinishReason::Stop,
            usage: Some(Usage::new(10, 1)),
        },
    ]
}

async fn collect(
    mut stream: futures::stream::BoxStream<'static, Result<StreamEvent, molo::ProviderError>>,
) -> Vec<StreamEvent> {
    let mut events = Vec::new();
    while let Some(event) = stream.next().await {
        events.push(event.expect("stream event must succeed"));
    }
    events
}

#[tokio::test]
async fn top_level_stream_chat_and_context_deliver_custom_events() {
    for with_context in [false, true] {
        let (addr, server) = one_shot_server(sse_response(SAMPLE)).await;
        let provider = OpenAiProvider::new(format!("http://{addr}"), "sk-test", "model")
            .with_custom_sse_events(["zephyr.queue"]);

        let stream = if with_context {
            let run = RunContext::generated();
            let context = ProviderRequestContext::from_run_context("top-level", &run);
            provider.stream_chat_with_context(request(), &context).await
        } else {
            provider.stream_chat(request()).await
        }
        .unwrap();

        assert_eq!(collect(stream).await, expected_custom_events());
        let wire = server.await.unwrap();
        assert!(wire.starts_with("POST /chat/completions HTTP/1.1"));
        assert!(!wire.contains("zephyr.queue"));
    }
}

#[tokio::test]
async fn top_level_default_provider_ignores_custom_event_names() {
    let (addr, server) = one_shot_server(sse_response(SAMPLE)).await;
    let provider = OpenAiProvider::new(format!("http://{addr}"), "sk-test", "model");
    let stream = provider.stream_chat(request()).await.unwrap();
    assert_eq!(
        collect(stream).await,
        vec![
            StreamEvent::Delta("OK".into()),
            StreamEvent::Done {
                reason: FinishReason::Stop,
                usage: Some(Usage::new(10, 1)),
            },
        ]
    );
    server.await.unwrap();
}

#[tokio::test]
async fn top_level_provider_facade_reexports_remain_usable() {
    // The `molo::provider::*` path used by existing callers keeps working.
    let provider: molo::provider::OpenAiProvider =
        molo::provider::OpenAiProvider::new("http://127.0.0.1:1", "sk-test", "model")
            .with_custom_sse_events(["zephyr.queue"]);
    let _: &dyn molo::provider::Provider = &provider;
}
