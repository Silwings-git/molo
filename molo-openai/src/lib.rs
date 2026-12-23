//! Provider implementation for OpenAI-compatible APIs.
//!
//! The `base_url` constructor argument can point at OpenAI-compatible
//! endpoints such as OpenAI / DeepSeek / Zhipu / Moonshot, as well as Ollama's
//! OpenAI-compatible interface (pass an empty string for `api_key`).

pub use molo_core::{message, provider, tool};

use crate::message::{ContentBlock, Message, ToolCall};
use crate::provider::{
    ChatRequest, ChatResponse, FinishReason, HttpError, ModelOptions, Provider,
    ProviderCapabilities, ProviderError, ProviderRequestContext, StreamEvent, TimeoutStage, Usage,
};
use crate::tool::ToolSchema;
use async_trait::async_trait;
use base64::Engine;
use futures::stream::{BoxStream, Stream, StreamExt, unfold};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};

/// Provider implementation for OpenAI-compatible APIs.
///
/// Binds base_url / api_key / model at construction; one instance serves one
/// model.
///
/// Timeouts are transport concerns owned by the implementation layer: `new`
/// ships defaults — connect 30s / non-streaming total 600s / streaming event
/// interval 60s / streaming total 30min, tunable via the chained
/// [`with_connect_timeout`](OpenAiProvider::with_connect_timeout) /
/// [`with_request_timeout`](OpenAiProvider::with_request_timeout) /
/// [`with_idle_timeout`](OpenAiProvider::with_idle_timeout) /
/// [`with_stream_timeout`](OpenAiProvider::with_stream_timeout).
///
/// Streaming has two timeouts with different roles: the idle timeout resets
/// on every received chunk and can only detect a "silent" connection; the
/// total duration is a wall-clock deadline — only it can terminate an active
/// but never-ending stream (an endpoint that keeps sending keep-alive lines).
///
/// Streaming can also opt in to named server-sent events with
/// [`with_custom_sse_events`](OpenAiProvider::with_custom_sse_events):
/// selected names are delivered as [`StreamEvent::Custom`] without changing
/// model-output or terminal handling. The default empty whitelist keeps the
/// legacy line-based parser.
///
/// Non-2xx responses are returned as
/// [`ProviderError::Http`]: vendor
/// code/type and `Retry-After` are preserved when present, while the message
/// is sanitized and bounded before it reaches logs or callers. 429 responses
/// are not classified by vendor-specific message text.
///
/// # Examples
///
/// ```rust
/// use molo_openai::OpenAiProvider;
///
/// // Construction makes no network request; base_url can point at compatible
/// // endpoints like DeepSeek / Ollama (pass an empty api_key for Ollama).
/// let provider = OpenAiProvider::new(
///     "https://api.deepseek.com",
///     "sk-your-key",
///     "deepseek-chat",
/// );
/// # let _ = provider;
/// ```
#[derive(Clone)]
pub struct OpenAiProvider {
    base_url: String,
    api_key: String,
    model: String,
    client: reqwest::Client,
    /// Request timeout: for non-streaming, covers until the response body is
    /// fully read; for streaming, covers connect and response-header waiting
    /// (the body-reading phase is covered by the idle / streaming-total
    /// timeouts; long SSE streams are not subject to this limit).
    request_timeout: Duration,
    /// Streaming event-interval idle timeout: no data between events means
    /// the connection is dead (reqwest has no read-timeout, so timing is done
    /// per chunk at the SSE parsing layer).
    idle_timeout: Duration,
    /// Streaming total duration budget (wall-clock deadline); default 30min.
    /// Divides labor with idle — idle is reset by every chunk, so only the
    /// total duration can terminate an active but never-ending stream (an
    /// endpoint that keeps sending keep-alive comment lines).
    stream_timeout: Duration,
    /// Transport shape for structured output (default
    /// [`StructuredOutputMode::Native`]).
    structured_mode: StructuredOutputMode,
    /// Receive-side SSE event-name whitelist for [`StreamEvent::Custom`].
    /// Empty means the legacy line-based parser (and no custom events).
    custom_sse_events: Arc<BTreeSet<String>>,
}

/// Transport shape for structured output (an OpenAiProvider construction
/// setting): decides how `response_format` is sent.
///
/// Only affects the **endpoint-side** best-effort constraint strength —
/// structural conformance is always guaranteed by framework-side validation
/// (jsonschema validation of the final answer + failure-feedback retries; see
/// the agent runtime's typed-output validation and
/// [`ModelOptions::structured`](crate::provider::ModelOptions::structured)).
///
/// # Choosing a mode
///
/// - [`Native`](StructuredOutputMode::Native): OpenAI-native structured output
///   (the `json_schema` shape); when the schema satisfies the strict-mode
///   preconditions, `strict: true` is enabled automatically — the strongest
///   endpoint-side constraint;
/// - [`JsonObject`](StructuredOutputMode::JsonObject): constrains only "must
///   be valid JSON", not the structure — use it when older compatible
///   endpoints do not support the `json_schema` shape; structure relies on
///   framework-side validation (which may cost extra retry rounds);
/// - [`Off`](StructuredOutputMode::Off): does not send `response_format` —
///   no structured constraint in the prompt; structure relies entirely on
///   framework-side validation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum StructuredOutputMode {
    /// Sends the `json_schema` shape of `response_format` (default).
    #[default]
    Native,
    /// Sends the `json_object` shape of `response_format`.
    JsonObject,
    /// Does not send `response_format`.
    Off,
}

impl std::fmt::Debug for OpenAiProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Hand-written Debug that masks api_key: derive would print the
        // credential in plain text, leaking the key through any {:?} logs or
        // panic messages.
        f.debug_struct("OpenAiProvider")
            .field("base_url", &self.base_url)
            .field("api_key", &"***")
            .field("model", &self.model)
            .field("request_timeout", &self.request_timeout)
            .field("idle_timeout", &self.idle_timeout)
            .field("stream_timeout", &self.stream_timeout)
            .field("structured_mode", &self.structured_mode)
            .field("custom_sse_events", &self.custom_sse_events)
            .finish_non_exhaustive()
    }
}

impl OpenAiProvider {
    /// Constructs with base_url / api_key / model; one instance serves one
    /// model.
    ///
    /// `base_url` may point at compatible endpoints such as OpenAI / DeepSeek
    /// / Zhipu / Moonshot, as well as Ollama's OpenAI-compatible interface
    /// (pass an empty string for `api_key`).
    pub fn new(
        base_url: impl Into<String>,
        api_key: impl Into<String>,
        model: impl Into<String>,
    ) -> Self {
        Self {
            base_url: base_url.into().trim_end_matches('/').to_string(),
            api_key: api_key.into(),
            model: model.into(),
            client: build_client(Duration::from_secs(30)),
            request_timeout: Duration::from_secs(600),
            idle_timeout: Duration::from_secs(60),
            stream_timeout: Duration::from_secs(1800),
            structured_mode: StructuredOutputMode::default(),
            custom_sse_events: Arc::new(BTreeSet::new()),
        }
    }

    /// Connect timeout (Client-level, shared by streaming / non-streaming);
    /// default 30s.
    pub fn with_connect_timeout(mut self, timeout: Duration) -> Self {
        self.client = build_client(timeout);
        self
    }

    /// Request timeout; default 600s. For non-streaming, covers until the
    /// response body is fully read; for streaming, covers connect and
    /// response-header waiting, while the body-reading phase is covered by
    /// [`with_idle_timeout`](Self::with_idle_timeout) /
    /// [`with_stream_timeout`](Self::with_stream_timeout).
    pub fn with_request_timeout(mut self, timeout: Duration) -> Self {
        self.request_timeout = timeout;
        self
    }

    /// Streaming event-interval idle timeout; default 60s. Deltas keep
    /// arriving during generation; an interval far exceeding this value means
    /// the connection is dead.
    pub fn with_idle_timeout(mut self, timeout: Duration) -> Self {
        self.idle_timeout = timeout;
        self
    }

    /// Streaming total duration budget; default 30min. A wall-clock deadline
    /// starting when the stream is established, dividing labor with the idle
    /// timeout: the idle timeout resets on every received chunk and can only
    /// detect a "silent" connection; only the total duration can terminate an
    /// active but never-ending stream (an endpoint that keeps sending
    /// keep-alive lines). When the deadline hits, the stream terminates with
    /// a [`ProviderError::Timeout`]
    /// error; complete lines already buffered before the deadline are
    /// delivered normally.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use molo_openai::OpenAiProvider;
    /// use std::time::Duration;
    ///
    /// let provider = OpenAiProvider::new("https://api.example.com", "sk", "model")
    ///     .with_connect_timeout(Duration::from_secs(10))
    ///     .with_idle_timeout(Duration::from_secs(120))
    ///     .with_stream_timeout(Duration::from_secs(900));
    /// # let _ = provider;
    /// ```
    pub fn with_stream_timeout(mut self, timeout: Duration) -> Self {
        self.stream_timeout = timeout;
        self
    }

    /// Replaces this instance's whitelist of custom SSE event names.
    ///
    /// The list is matched exactly and case-sensitively: there is no prefix
    /// or wildcard matching, and duplicates are collapsed. An empty list (the
    /// default) disables custom events and keeps the legacy line-based
    /// OpenAI-compatible parsing, including `data:` lines without blank-line
    /// terminators. With at least one name, the provider interprets the
    /// response as a WHATWG server-sent event stream and delivers each
    /// complete event whose name is listed as [`StreamEvent::Custom`] with
    /// its `data` parsed once as JSON.
    ///
    /// The reserved event names `message` and `error` keep their protocol
    /// meaning and are never delivered as custom events, even when listed.
    /// Unlisted named events are ignored together with their data; they never
    /// reach the ordinary Chat Completions parser. Custom events do not
    /// change text, reasoning, tool-call, usage or termination handling, and
    /// they do not alter the HTTP request: this is a receive-side setting
    /// only. The setting is per provider instance, so different instances can
    /// accept different names.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use molo_openai::OpenAiProvider;
    ///
    /// let provider = OpenAiProvider::new("https://api.example.com", "sk", "model")
    ///     .with_custom_sse_events(["zephyr.queue"]);
    /// # let _ = provider;
    /// ```
    pub fn with_custom_sse_events<I, S>(mut self, event_names: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        self.custom_sse_events = Arc::new(
            event_names
                .into_iter()
                .map(|name| name.as_ref().to_owned())
                .filter(|name| !name.is_empty())
                .collect(),
        );
        self
    }

    /// Transport shape for structured output; default
    /// [`Native`](StructuredOutputMode::Native).
    ///
    /// When older compatible endpoints do not support the `json_schema`
    /// shape, fall back to [`JsonObject`](StructuredOutputMode::JsonObject)
    /// (constrains only "is JSON") or [`Off`](StructuredOutputMode::Off)
    /// (do not send) — **no automatic retry-based downgrade**; transport
    /// policy and retries are decoupled. Structural conformance is always
    /// guaranteed by framework-side validation.
    pub fn with_structured_output_mode(mut self, mode: StructuredOutputMode) -> Self {
        self.structured_mode = mode;
        self
    }

    /// Builds the wire `response_format` per the transport mode (`Off` or no
    /// schema → not sent).
    fn wire_response_format(
        &self,
        schema: Option<&serde_json::Value>,
    ) -> Option<OpenAiResponseFormat> {
        match (self.structured_mode, schema) {
            (StructuredOutputMode::Off, _) | (_, None) => None,
            (StructuredOutputMode::Native, Some(schema)) => {
                Some(OpenAiResponseFormat::from_schema(schema))
            }
            (StructuredOutputMode::JsonObject, Some(_)) => {
                Some(OpenAiResponseFormat::json_object())
            }
        }
    }

    /// Builds the wire request for one turn; `stream` selects the streaming
    /// shape (`stream` + `stream_options`, which must be sent for the endpoint
    /// to report usage).
    ///
    /// Precedence follows [`ModelOptions`]' "explicit settings win" rule: an
    /// `extra` key naming a managed parameter suppresses the typed field, so
    /// the key reaches the endpoint exactly once with the caller's value
    /// (serializing both would emit a duplicate JSON key).
    fn wire_request(&self, request: &ChatRequest, stream: bool) -> OpenAiChatRequest {
        let options = &request.options;
        let extra = wire_extra(options);
        let temperature = if extra.contains_key("temperature") {
            None
        } else {
            options.temperature
        };
        let max_tokens = if extra.contains_key("max_tokens") {
            None
        } else {
            options.max_tokens
        };
        let response_format = if extra.contains_key("response_format") {
            None
        } else {
            self.wire_response_format(options.structured.as_ref())
        };

        OpenAiChatRequest {
            model: self.model.clone(),
            messages: request
                .messages
                .iter()
                .map(OpenAiMessage::from_message)
                .collect(),
            tools: request
                .tools
                .iter()
                .map(OpenAiToolDef::from_schema)
                .collect(),
            stream: stream.then_some(true),
            stream_options: stream.then_some(StreamOptions {
                include_usage: true,
            }),
            temperature,
            max_tokens,
            response_format,
            extra,
        }
    }

    /// Builds the HTTP request for one turn: caller headers first, then the
    /// framework's own auth.
    ///
    /// Header ownership (see [`ModelOptions::headers`]):
    /// - `reqwest`'s `.headers()` replaces by name and `.json()` only fills
    ///   `Content-Type` in when it is absent, so a caller-supplied
    ///   `Content-Type` survives and no header is ever sent twice;
    /// - `Authorization` is added **only when the caller did not supply one**:
    ///   an explicit header is a deliberate override of `api_key`, and
    ///   skipping `bearer_auth` keeps the request down to a single
    ///   `Authorization` header (appending would leave two, with the
    ///   endpoint's choice between them undefined).
    ///
    /// # Errors
    ///
    /// An unusable entry in [`ModelOptions::headers`] fails here, before
    /// anything is sent, as [`ProviderError::Protocol`].
    fn build_request(
        &self,
        wire: &OpenAiChatRequest,
        options: &ModelOptions,
    ) -> Result<reqwest::RequestBuilder, ProviderError> {
        let url = format!("{}/chat/completions", self.base_url);
        let headers = wire_headers(options)?;
        let caller_authorization = headers.contains_key(reqwest::header::AUTHORIZATION);
        let mut req = self.client.post(url).headers(headers).json(wire);
        if !self.api_key.is_empty() && !caller_authorization {
            req = req.bearer_auth(&self.api_key);
        }
        Ok(req)
    }
}

/// Builds the HTTP client: the connect timeout is configured at the Client
/// level; no TLS customization, so construction cannot fail.
fn build_client(connect_timeout: Duration) -> reqwest::Client {
    reqwest::Client::builder()
        .connect_timeout(connect_timeout)
        .build()
        .expect("reqwest Client::builder cannot fail without TLS config")
}

#[async_trait]
impl Provider for OpenAiProvider {
    fn model(&self) -> Option<&str> {
        Some(&self.model)
    }

    fn capabilities(&self) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            reasoning: true,
            tool_calls: true,
            parallel_tool_calls: true,
            structured_output: !matches!(self.structured_mode, StructuredOutputMode::Off),
            usage: true,
            context_cancellation: true,
            context_deadline: true,
        }
    }

    async fn chat(&self, request: ChatRequest) -> Result<ChatResponse, ProviderError> {
        let wire = self.wire_request(&request, false);
        // Non-streaming total timeout (per-request; default 600s). Timeout
        // errors are classified as the Request stage (reqwest cannot
        // distinguish them from connect timeouts; diagnose as a
        // "non-streaming request").
        let req = self
            .build_request(&wire, &request.options)?
            .timeout(self.request_timeout);

        let resp = req.send().await.map_err(|e| {
            if e.is_timeout() {
                ProviderError::Timeout(TimeoutStage::Request)
            } else {
                map_network_error(e)
            }
        })?;
        let status = resp.status();
        let headers = resp.headers().clone();
        if !status.is_success() {
            let (body, body_truncated) = read_error_body(resp).await?;
            return Err(map_status_error(
                status.as_u16(),
                &headers,
                &body,
                body_truncated,
            ));
        }
        let body = read_response_body(resp).await?;

        parse_response(&body)
    }

    async fn chat_with_context(
        &self,
        request: ChatRequest,
        context: &ProviderRequestContext,
    ) -> Result<ChatResponse, ProviderError> {
        run_with_context(context, self.chat(request)).await
    }

    async fn stream_chat(
        &self,
        request: ChatRequest,
    ) -> Result<BoxStream<'static, Result<StreamEvent, ProviderError>>, ProviderError> {
        let wire = self.wire_request(&request, true);
        let req = self.build_request(&wire, &request.options)?;
        // Streaming has no total timeout: reqwest's timeout spans from
        // sending the request to finishing the response body, which would kill
        // long SSE streams. Connect timeout is at the Client level, and event
        // intervals are covered by the parsing layer's idle timeout.
        // Response-header waiting gets its own timeout: an endpoint that
        // accepts the request but never sends response headers would hang
        // forever (idle timing only starts at the first body byte).
        let resp = match tokio::time::timeout(self.request_timeout, req.send()).await {
            Ok(result) => result.map_err(map_network_error)?,
            Err(_) => return Err(ProviderError::Timeout(TimeoutStage::Request)),
        };
        let status = resp.status();
        let headers = resp.headers().clone();
        if !status.is_success() {
            let (body, body_truncated) = read_error_body(resp).await?;
            return Err(map_status_error(
                status.as_u16(),
                &headers,
                &body,
                body_truncated,
            ));
        }

        let aggregator = Arc::new(Mutex::new(ToolCallAggregator::default()));
        let custom_sse_events = Arc::clone(&self.custom_sse_events);
        // An empty whitelist must keep the legacy line-based path byte for
        // byte (streams whose `data:` lines are not followed by a blank line
        // still work); the WHATWG event framing is enabled only when the
        // caller explicitly selected at least one event name.
        let stream: BoxStream<'static, Result<StreamEvent, ProviderError>> =
            if custom_sse_events.is_empty() {
                Box::pin(sse_stream(
                    resp.bytes_stream(),
                    self.idle_timeout,
                    self.stream_timeout,
                    aggregator,
                ))
            } else {
                Box::pin(sse_stream_with_custom(
                    resp.bytes_stream(),
                    self.idle_timeout,
                    self.stream_timeout,
                    aggregator,
                    custom_sse_events,
                ))
            };
        Ok(stream)
    }

    async fn stream_chat_with_context(
        &self,
        request: ChatRequest,
        context: &ProviderRequestContext,
    ) -> Result<BoxStream<'static, Result<StreamEvent, ProviderError>>, ProviderError> {
        let stream = run_with_context(context, self.stream_chat(request)).await?;
        Ok(Box::pin(stream_with_context(stream, context.clone())))
    }
}

async fn run_with_context<T, F>(
    context: &ProviderRequestContext,
    future: F,
) -> Result<T, ProviderError>
where
    F: std::future::Future<Output = Result<T, ProviderError>>,
{
    check_provider_context(context)?;
    match context.remaining() {
        Some(remaining) if remaining.is_zero() => {
            Err(ProviderError::Timeout(TimeoutStage::Request))
        }
        Some(remaining) => {
            tokio::select! {
                _ = context.cancellation.cancelled() => Err(ProviderError::Cancelled),
                _ = tokio::time::sleep(remaining) => Err(ProviderError::Timeout(TimeoutStage::Request)),
                output = future => output,
            }
        }
        None => {
            tokio::select! {
                _ = context.cancellation.cancelled() => Err(ProviderError::Cancelled),
                output = future => output,
            }
        }
    }
}

fn stream_with_context(
    mut stream: BoxStream<'static, Result<StreamEvent, ProviderError>>,
    context: ProviderRequestContext,
) -> impl futures::Stream<Item = Result<StreamEvent, ProviderError>> {
    async_stream::stream! {
        loop {
            if let Err(error) = check_provider_context(&context) {
                yield Err(error);
                break;
            }
            let next = match context.remaining() {
                Some(remaining) if remaining.is_zero() => {
                    yield Err(ProviderError::Timeout(TimeoutStage::StreamTotal));
                    break;
                }
                Some(remaining) => {
                    tokio::select! {
                        _ = context.cancellation.cancelled() => {
                            yield Err(ProviderError::Cancelled);
                            break;
                        }
                        _ = tokio::time::sleep(remaining) => {
                            yield Err(ProviderError::Timeout(TimeoutStage::StreamTotal));
                            break;
                        }
                        next = stream.next() => next,
                    }
                }
                None => {
                    tokio::select! {
                        _ = context.cancellation.cancelled() => {
                            yield Err(ProviderError::Cancelled);
                            break;
                        }
                        next = stream.next() => next,
                    }
                }
            };
            match next {
                Some(event) => yield event,
                None => break,
            }
        }
    }
}

fn check_provider_context(context: &ProviderRequestContext) -> Result<(), ProviderError> {
    if context.is_cancelled() {
        Err(ProviderError::Cancelled)
    } else if context.is_expired() {
        Err(ProviderError::Timeout(TimeoutStage::Request))
    } else {
        Ok(())
    }
}

/// Non-streaming response-body reading: Content-Length pre-check + streaming
/// read with cumulative truncation + total timeout.
///
/// An endpoint may lie about content-length or omit it entirely, so the read
/// still accumulates and checks ([`MAX_RESPONSE_BODY`]); exceeding the limit
/// produces [`ProviderError::ResponseTooLarge`] and terminates. The total
/// timeout is [`RESPONSE_BODY_TIMEOUT`] — when an error response body drips
/// data at a very low rate, streaming requests have no per-request total
/// timeout to fall back on, so without it the call would hang forever.
async fn read_response_body(resp: reqwest::Response) -> Result<String, ProviderError> {
    let result = tokio::time::timeout(RESPONSE_BODY_TIMEOUT, async {
        if let Some(len) = resp.content_length()
            && len > MAX_RESPONSE_BODY as u64
        {
            return Err(limit_error(MAX_RESPONSE_BODY));
        }
        let mut stream = resp.bytes_stream();
        let mut buf = Vec::new();
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.map_err(map_network_error)?;
            if buf.len() + chunk.len() > MAX_RESPONSE_BODY {
                return Err(limit_error(MAX_RESPONSE_BODY));
            }
            buf.extend_from_slice(&chunk);
        }
        Ok(String::from_utf8_lossy(&buf).into_owned())
    })
    .await;
    match result {
        Ok(r) => r,
        Err(_) => Err(ProviderError::Timeout(TimeoutStage::ResponseBody)),
    }
}

/// Non-2xx response-body reading: read at most [`MAX_ERROR_BODY`] bytes and
/// stop, marking the body as truncated instead of failing the whole error
/// mapping.
///
/// The HTTP status and whatever error metadata arrived before the limit are
/// still useful; turning an oversized error body into
/// [`ProviderError::ResponseTooLarge`] would hide both.
async fn read_error_body(resp: reqwest::Response) -> Result<(String, bool), ProviderError> {
    let result = tokio::time::timeout(RESPONSE_BODY_TIMEOUT, async {
        let mut stream = resp.bytes_stream();
        let mut buf = Vec::new();
        let mut truncated = false;
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.map_err(map_network_error)?;
            let remaining = MAX_ERROR_BODY.saturating_sub(buf.len());
            if chunk.len() > remaining {
                buf.extend_from_slice(&chunk[..remaining]);
                truncated = true;
                break;
            }
            buf.extend_from_slice(&chunk);
        }
        Ok((String::from_utf8_lossy(&buf).into_owned(), truncated))
    })
    .await;
    match result {
        Ok(result) => result,
        Err(_) => Err(ProviderError::Timeout(TimeoutStage::ResponseBody)),
    }
}

/// Total timeout for response-body reading (60s): a slowly dripping error
/// response body no longer hangs forever.
const RESPONSE_BODY_TIMEOUT: Duration = Duration::from_secs(60);

/// SSE parsing pipeline: parse line by line → aggregate → fall back to the
/// stashed Done when the stream terminates.
///
/// Error semantics: after the first Err item no success events are produced;
/// the stream terminates after transport-level errors (connection drop / idle
/// stall), while line-level errors do not terminate the stream.
fn sse_stream(
    chunks: impl Stream<Item = Result<impl AsRef<[u8]>, reqwest::Error>> + Unpin,
    idle_timeout: Duration,
    stream_timeout: Duration,
    aggregator: Arc<Mutex<ToolCallAggregator>>,
) -> impl Stream<Item = Result<StreamEvent, ProviderError>> {
    let tail = aggregator.clone();
    sse_lines(chunks, idle_timeout, stream_timeout)
        .map(move |line| match line {
            Err(e) => {
                let mut agg = aggregator.lock().expect("SSE aggregator lock poisoned");
                // Transport-level errors (connection drop / idle stall)
                // after Done has been delivered carry no information; drop
                // them — the stream terminates with either Done or Err, never
                // both.
                if agg.finished {
                    return Vec::new();
                }
                // Errors terminate the stream: set the errored latch and drop
                // the stashed Done — after an error no success events are
                // produced, and a finish_reason resent by the endpoint cannot
                // resurrect the Done.
                agg.set_errored();
                vec![Err(e)]
            }
            Ok(line) => {
                let mut agg = aggregator.lock().expect("SSE aggregator lock poisoned");
                // Data after [DONE] is dead; drop it: Done is always the last
                // success event on the stream.
                if agg.finished {
                    Vec::new()
                } else {
                    parse_sse_line(&line, &mut agg)
                }
            }
        })
        .flat_map(futures::stream::iter)
        // When the stream ends naturally (EOF without [DONE]), fall back to
        // emitting the stashed Done.
        // `once` evaluates lazily: the future only runs when the chain is
        // polled (after the stream has been consumed); with eager evaluation
        // done_reason would always be None when the chain is built, and the
        // EOF fallback would never fire.
        .chain(
            futures::stream::once(async move {
                tail.lock()
                    .expect("SSE aggregator lock poisoned")
                    .flush_done()
            })
            .flat_map(futures::stream::iter),
        )
}

/// One complete server-sent event: the `event:` field value (empty means the
/// default `message` type) and its `data` lines joined with `\n`.
#[derive(Debug, Clone, PartialEq, Eq)]
struct SseFrame {
    event: String,
    data: String,
}

/// Leading UTF-8 byte-order mark, stripped only at the start of a stream.
const UTF8_BOM: &[u8] = b"\xEF\xBB\xBF";

/// Cumulative limit for one event's joined `data` payload (1 MiB, including
/// the `\n` inserted between multiple `data:` lines); exceeding it is a size
/// error and terminates the stream.
const MAX_SSE_EVENT_DATA: usize = 1 << 20;

/// Incremental WHATWG server-sent event framing decoder.
///
/// Handles arbitrary chunk splits (including a split UTF-8 character, a split
/// CRLF, and several events per chunk), LF / CRLF / CR line endings, and one
/// leading UTF-8 BOM. A blank line dispatches the accumulated event; an event
/// without a `data` field is not dispatched; comment lines and `id` / `retry`
/// / unknown fields are ignored. Incomplete input at EOF is simply discarded
/// by the caller (no final frame is synthesized).
struct SseFrameDecoder {
    /// Small prefix buffer used until the optional stream-start BOM is
    /// resolved.
    start: Vec<u8>,
    at_start: bool,
    line: Vec<u8>,
    event: String,
    data: String,
    has_data: bool,
    /// The byte before the current position was a CR that produced a line;
    /// an immediately following LF belongs to the same CRLF terminator.
    skip_lf: bool,
}

impl SseFrameDecoder {
    fn new() -> Self {
        Self {
            start: Vec::new(),
            at_start: true,
            line: Vec::new(),
            event: String::new(),
            data: String::new(),
            has_data: false,
            skip_lf: false,
        }
    }

    /// Feeds bytes to the decoder. Returns every frame completed before a
    /// framing error together with that error, so already-complete events are
    /// still delivered before the stream terminates.
    fn push(&mut self, bytes: &[u8]) -> (Vec<SseFrame>, Option<ProviderError>) {
        let mut frames = Vec::new();
        if self.at_start {
            let mut combined = std::mem::take(&mut self.start);
            combined.extend_from_slice(bytes);
            if combined.starts_with(UTF8_BOM) {
                self.at_start = false;
                let error = self.feed(&combined[UTF8_BOM.len()..], &mut frames).err();
                return (frames, error);
            } else if combined.len() < UTF8_BOM.len() && UTF8_BOM.starts_with(&combined) {
                // Not enough bytes to decide yet: wait for the next chunk.
                self.start = combined;
                return (frames, None);
            } else {
                self.at_start = false;
                let error = self.feed(&combined, &mut frames).err();
                return (frames, error);
            }
        }
        let error = self.feed(bytes, &mut frames).err();
        (frames, error)
    }

    fn feed(&mut self, bytes: &[u8], frames: &mut Vec<SseFrame>) -> Result<(), ProviderError> {
        let mut index = 0;
        while index < bytes.len() {
            let byte = bytes[index];
            if self.skip_lf {
                self.skip_lf = false;
                if byte == b'\n' {
                    index += 1;
                    continue;
                }
            }
            match byte {
                b'\r' => {
                    index += 1;
                    self.skip_lf = true;
                    self.finish_line(frames)?;
                }
                b'\n' => {
                    index += 1;
                    self.finish_line(frames)?;
                }
                _ => {
                    let start = index;
                    while index < bytes.len() && bytes[index] != b'\r' && bytes[index] != b'\n' {
                        index += 1;
                    }
                    let segment = &bytes[start..index];
                    if self.line.len() + segment.len() > MAX_SSE_LINE {
                        return Err(limit_error(MAX_SSE_LINE));
                    }
                    self.line.extend_from_slice(segment);
                }
            }
        }
        Ok(())
    }

    fn finish_line(&mut self, frames: &mut Vec<SseFrame>) -> Result<(), ProviderError> {
        let line_bytes = std::mem::take(&mut self.line);
        let line = String::from_utf8_lossy(&line_bytes).into_owned();
        self.handle_line(&line, frames)
    }

    fn handle_line(&mut self, line: &str, frames: &mut Vec<SseFrame>) -> Result<(), ProviderError> {
        if line.is_empty() {
            if self.has_data {
                frames.push(SseFrame {
                    event: std::mem::take(&mut self.event),
                    data: std::mem::take(&mut self.data),
                });
            } else {
                self.event.clear();
            }
            self.has_data = false;
            return Ok(());
        }
        if line.starts_with(':') {
            return Ok(());
        }
        let (field, value) = match line.split_once(':') {
            Some((field, value)) => (field, value.strip_prefix(' ').unwrap_or(value)),
            None => (line, ""),
        };
        match field {
            "event" => self.event = value.to_string(),
            "data" => {
                let separator = usize::from(self.has_data);
                let new_len = self.data.len() + separator + value.len();
                if new_len > MAX_SSE_EVENT_DATA {
                    return Err(limit_error(MAX_SSE_EVENT_DATA));
                }
                if self.has_data {
                    self.data.push('\n');
                }
                self.data.push_str(value);
                self.has_data = true;
            }
            // `id`, `retry` and unknown fields have no effect: in particular
            // `retry` never triggers a reconnect.
            _ => {}
        }
        Ok(())
    }
}

/// WHATWG-style SSE event stream: frame bytes into complete events with the
/// same idle / total-duration timeouts as [`sse_lines`].
///
/// Frames are yielded as soon as their terminating blank line arrives; a
/// pending (incomplete) event at EOF is discarded rather than dispatched.
/// After a framing error (timeout / over-limit / network drop) the stream
/// terminates.
fn sse_events(
    chunks: impl Stream<Item = Result<impl AsRef<[u8]>, reqwest::Error>> + Unpin,
    idle_timeout: Duration,
    stream_timeout: Duration,
) -> impl Stream<Item = Result<SseFrame, ProviderError>> {
    let deadline = Instant::now() + stream_timeout;
    unfold(
        (
            chunks,
            SseFrameDecoder::new(),
            VecDeque::new(),
            None::<ProviderError>,
            false,
            deadline,
        ),
        move |(mut chunks, mut decoder, mut pending, mut pending_error, terminated, deadline)| async move {
            loop {
                // Complete frames already decoded are delivered before any
                // further read or deadline check (no false kills).
                if let Some(frame) = pending.pop_front() {
                    return Some((
                        Ok(frame),
                        (
                            chunks,
                            decoder,
                            pending,
                            pending_error,
                            terminated,
                            deadline,
                        ),
                    ));
                }
                if let Some(error) = pending_error.take() {
                    return Some((Err(error), (chunks, decoder, pending, None, true, deadline)));
                }
                if terminated {
                    return None;
                }
                let now = Instant::now();
                if now >= deadline {
                    return Some((
                        Err(ProviderError::Timeout(TimeoutStage::StreamTotal)),
                        (chunks, decoder, pending, None, true, deadline),
                    ));
                }
                // Never wait past the fixed total deadline: when the total
                // budget is shorter than the idle timeout, cap this read at
                // the remaining budget and report StreamTotal when it fires.
                let remaining = deadline.saturating_duration_since(now);
                let waiting_on_total = remaining <= idle_timeout;
                let wait = idle_timeout.min(remaining);
                let next = match tokio::time::timeout(wait, chunks.next()).await {
                    Ok(next) => next,
                    Err(_) => {
                        let stage = if waiting_on_total {
                            TimeoutStage::StreamTotal
                        } else {
                            TimeoutStage::Idle
                        };
                        return Some((
                            Err(ProviderError::Timeout(stage)),
                            (chunks, decoder, pending, None, true, deadline),
                        ));
                    }
                };
                match next {
                    Some(Ok(bytes)) => {
                        let (frames, error) = decoder.push(bytes.as_ref());
                        pending.extend(frames);
                        pending_error = error;
                    }
                    Some(Err(error)) => {
                        return Some((
                            Err(map_network_error(error)),
                            (chunks, decoder, pending, None, true, deadline),
                        ));
                    }
                    // EOF: an unterminated event / line is discarded.
                    None => return None,
                }
            }
        },
    )
}

/// SSE pipeline used when the provider has a non-empty custom-event
/// whitelist: WHATWG event framing → ordinary / custom dispatch → aggregate,
/// then the same EOF Done fallback as [`sse_stream`].
fn sse_stream_with_custom(
    chunks: impl Stream<Item = Result<impl AsRef<[u8]>, reqwest::Error>> + Unpin,
    idle_timeout: Duration,
    stream_timeout: Duration,
    aggregator: Arc<Mutex<ToolCallAggregator>>,
    custom_events: Arc<BTreeSet<String>>,
) -> impl Stream<Item = Result<StreamEvent, ProviderError>> {
    let tail = aggregator.clone();
    sse_events(chunks, idle_timeout, stream_timeout)
        .map(move |frame| {
            let mut agg = aggregator.lock().expect("SSE aggregator lock poisoned");
            // After Done or an error no further events are produced: an error
            // also drops the stashed Done (the aggregator latch), so a
            // success terminal event can never follow an error.
            if agg.finished || agg.errored {
                return Vec::new();
            }
            match frame {
                Ok(frame) => parse_sse_event(&frame, &mut agg, &custom_events),
                Err(error) => {
                    agg.set_errored();
                    vec![Err(error)]
                }
            }
        })
        .flat_map(futures::stream::iter)
        .chain(
            futures::stream::once(async move {
                tail.lock()
                    .expect("SSE aggregator lock poisoned")
                    .flush_done()
            })
            .flat_map(futures::stream::iter),
        )
}

/// Splits the byte stream into lines on `\n`; lines spanning chunks are
/// joined automatically.
///
/// `idle_timeout`: timeout for waiting on a new chunk — an event interval
/// exceeding it means the connection is dead; the stream terminates after
/// producing `ProviderError::Timeout` (reqwest has no read-timeout, so this
/// is done at the parsing layer).
///
/// `stream_timeout`: total stream duration budget (wall-clock deadline,
/// counted from construction) — checked before every network read; when it
/// elapses, produce `ProviderError::Timeout` and terminate the stream. It
/// divides labor with idle: idle is reset by every chunk, so only the total
/// duration can terminate an active but never-ending stream (an endpoint
/// that keeps sending keep-alive comment lines). Complete lines already
/// buffered are delivered normally before the deadline; no false kills (the
/// deadline is only checked before network reads).
///
/// The line buffer has a size limit ([`MAX_SSE_LINE`]): when a broken
/// endpoint keeps sending chunks without `\n`, exceeding the limit produces
/// an error and terminates the stream — otherwise memory would grow forever
/// and the idle timeout would never fire.
///
/// **Error semantics**: after any of the three error kinds — timeout / line
/// over-limit / network drop — the stream **terminates** (the next poll
/// returns None); no buffered leftovers are produced after the error item.
fn sse_lines(
    chunks: impl Stream<Item = Result<impl AsRef<[u8]>, reqwest::Error>> + Unpin,
    idle_timeout: Duration,
    stream_timeout: Duration,
) -> impl Stream<Item = Result<String, ProviderError>> {
    // State element 3 = terminated flag: after a timeout / over-limit error,
    // the next poll returns None and the stream ends naturally (the idle
    // timeout does not terminate the underlying stream — pending never ends,
    // so the flag stops it);
    // State element 4 = total-duration deadline (wall clock, counted from
    // construction).
    let deadline = Instant::now() + stream_timeout;
    unfold(
        (chunks, Vec::new(), false, deadline),
        move |(mut chunks, mut buf, terminated, deadline)| async move {
            if terminated {
                return None;
            }
            loop {
                // Buffered lines are produced first: deadline and idle checks
                // only happen when new data must be read.
                if let Some(line) = pop_line(&mut buf) {
                    return Some((Ok(line), (chunks, buf, false, deadline)));
                }
                // Total duration budget: an active but never-ending stream
                // is killed when it expires (idle is reset by every chunk;
                // this is the only fallback).
                let now = Instant::now();
                if now >= deadline {
                    return Some((
                        Err(ProviderError::Timeout(TimeoutStage::StreamTotal)),
                        (chunks, buf, true, deadline),
                    ));
                }
                // Cap the read at the fixed total budget so a long idle
                // timeout cannot keep waiting past the stream deadline.
                let remaining = deadline.saturating_duration_since(now);
                let waiting_on_total = remaining <= idle_timeout;
                let wait = idle_timeout.min(remaining);
                let next = match tokio::time::timeout(wait, chunks.next()).await {
                    Ok(next) => next,
                    Err(_) => {
                        let stage = if waiting_on_total {
                            TimeoutStage::StreamTotal
                        } else {
                            TimeoutStage::Idle
                        };
                        return Some((
                            Err(ProviderError::Timeout(stage)),
                            (chunks, buf, true, deadline),
                        ));
                    }
                };
                match next {
                    Some(Ok(bytes)) => {
                        if buf.len() + bytes.as_ref().len() > MAX_SSE_LINE {
                            return Some((
                                Err(ProviderError::ResponseTooLarge {
                                    limit_bytes: MAX_SSE_LINE,
                                }),
                                (chunks, buf, true, deadline),
                            ));
                        }
                        buf.extend_from_slice(bytes.as_ref());
                    }
                    // Transport drop: surface the error and terminate the
                    // stream — otherwise undelivered buffered lines would
                    // appear as Ok after the error item, violating the
                    // "errors terminate the stream as an Err item" semantics.
                    Some(Err(e)) => {
                        return Some((Err(map_network_error(e)), (chunks, buf, true, deadline)));
                    }
                    None => {
                        if buf.is_empty() {
                            return None;
                        }
                        return Some((
                            Ok(to_line(std::mem::take(&mut buf))),
                            (chunks, buf, false, deadline),
                        ));
                    }
                }
            }
        },
    )
}

/// Per-line SSE buffer limit (1 MiB); exceeding it is treated as a malicious
/// / broken endpoint: an error is produced and the stream terminates.
const MAX_SSE_LINE: usize = 1 << 20;
/// Non-streaming response-body limit (16 MiB): Content-Length pre-check +
/// streaming read with cumulative truncation — a large response body from a
/// broken endpoint could exhaust memory (the total timeout only limits rate,
/// not size).
const MAX_RESPONSE_BODY: usize = 16 << 20;
/// Maximum bytes read from a non-2xx error response body (64 KiB).
const MAX_ERROR_BODY: usize = 64 * 1024;
/// Maximum bytes kept in a sanitized error message (2 KiB).
const MAX_ERROR_MESSAGE: usize = 2 * 1024;

/// Takes one line from the front of the buffer (including its terminator);
/// returns `None` when no complete line is buffered yet.
fn pop_line(buf: &mut Vec<u8>) -> Option<String> {
    let pos = buf.iter().position(|&b| b == b'\n')?;
    let rest = buf.split_off(pos + 1);
    let line = std::mem::replace(buf, rest);
    Some(to_line(line))
}

/// Strips the trailing `\r\n` / `\n` and converts the bytes to text.
fn to_line(mut bytes: Vec<u8>) -> String {
    while matches!(bytes.last(), Some(b'\r' | b'\n')) {
        bytes.pop();
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Parses one SSE line, producing 0..N events.
///
/// Non-data lines — empty lines / comment lines / `event:` lines — are
/// skipped; `data: [DONE]` marks the end of the stream, producing the stashed
/// [`StreamEvent::Done`] after which the stream terminates itself; when the
/// JSON after `data:` fails to parse, an error event is produced.
///
/// Tool-call fragments go into the aggregator first; when the model finishes
/// this turn (finish_reason arrives), all of this turn's calls are emitted
/// whole in complete form from the aggregator. **Done is not produced
/// here** — the streaming usage (the usage-only trailing chunk) arrives after
/// the finish_reason chunk, so Done is deferred until the stream terminates
/// ([DONE] / EOF) and is emitted together with the usage.
///
/// **Error semantics**: in-line errors (parse failure / aggregation limit)
/// are produced via [`line_error`] — it sets the errored latch and drops the
/// stashed Done, so "no success events after an error" (a finish_reason
/// resent by the endpoint cannot resurrect the Done). Line-level errors do
/// not terminate the stream (one bad line does not affect later lines).
fn parse_sse_line(
    line: &str,
    tool_calls: &mut ToolCallAggregator,
) -> Vec<Result<StreamEvent, ProviderError>> {
    if line.is_empty() || line.starts_with(':') {
        return Vec::new();
    }
    let Some(data) = line.strip_prefix("data:") else {
        return Vec::new();
    };
    let data = data.trim_start();
    if data == "[DONE]" {
        // [DONE] = end-of-stream marker: first emit the closing item (Done,
        // or the "no finish_reason" error), then set finished — every line
        // arriving afterwards is dropped.
        let events = tool_calls.flush_done();
        tool_calls.finished = true;
        return events;
    }

    let chunk = match serde_json::from_str::<OpenAiStreamChunk>(data) {
        Ok(chunk) => chunk,
        Err(_) => {
            return line_error(
                tool_calls,
                ProviderError::Decode {
                    message: format!("invalid stream event: {}", extract_error_message(data)),
                },
            );
        }
    };

    parse_stream_chunk(chunk, tool_calls)
}

/// Dispatches one complete WHATWG-framed SSE event.
///
/// The default / empty event name and `message` keep the ordinary Chat
/// Completions semantics (including `[DONE]`); `error` keeps its protocol
/// error handling; any other name is delivered as [`StreamEvent::Custom`]
/// only when it is exactly listed in `custom_events`. Unlisted named events
/// are ignored unless their name is a reserved protocol name, and their data
/// never reaches the ordinary parser. No named event can terminate the
/// stream: only `[DONE]` in a default / `message` frame can.
fn parse_sse_event(
    frame: &SseFrame,
    tool_calls: &mut ToolCallAggregator,
    custom_events: &BTreeSet<String>,
) -> Vec<Result<StreamEvent, ProviderError>> {
    match frame.event.as_str() {
        "" | "message" => {
            if frame.data == "[DONE]" {
                let events = tool_calls.flush_done();
                tool_calls.finished = true;
                return events;
            }
            let chunk = match serde_json::from_str::<OpenAiStreamChunk>(&frame.data) {
                Ok(chunk) => chunk,
                Err(_) => {
                    // The enabled framing path never echoes the raw payload
                    // into errors or logs.
                    return line_error(
                        tool_calls,
                        ProviderError::Decode {
                            message: "invalid stream event JSON".to_string(),
                        },
                    );
                }
            };
            parse_stream_chunk(chunk, tool_calls)
        }
        "error" => parse_sse_error_event(&frame.data, tool_calls),
        name if custom_events.contains(name) => {
            match serde_json::from_str::<serde_json::Value>(&frame.data) {
                Ok(data) => {
                    if tool_calls.errored {
                        Vec::new()
                    } else {
                        vec![Ok(StreamEvent::Custom {
                            event: name.to_string(),
                            data,
                        })]
                    }
                }
                Err(_) => line_error(
                    tool_calls,
                    ProviderError::Decode {
                        message: "invalid JSON in custom SSE event".to_string(),
                    },
                ),
            }
        }
        // Unknown named events are ignored as a whole: their data is never
        // handed to the ordinary OpenAI parser and cannot fake content or
        // termination.
        _ => Vec::new(),
    }
}

/// Handles a named `error` event.
///
/// Preserves the streamed OpenAI error shape (`{"error": {...}}`) and also
/// accepts the common vendor-named-error shape with top-level `message` /
/// `code` / `type`. Such a frame becomes [`ProviderError::StreamError`] (not
/// a custom event), sets the error latch, and never terminates successfully.
fn parse_sse_error_event(
    data: &str,
    tool_calls: &mut ToolCallAggregator,
) -> Vec<Result<StreamEvent, ProviderError>> {
    let value: serde_json::Value = match serde_json::from_str(data) {
        Ok(value) => value,
        Err(_) => {
            return line_error(
                tool_calls,
                ProviderError::Decode {
                    message: "invalid JSON in stream error event".to_string(),
                },
            );
        }
    };

    // A named `error` event is error-only. It must never reach the ordinary
    // chunk handler, which could otherwise emit content / tool calls or stash
    // a finish reason and let a named frame forge model output or termination.
    let detail = parse_error_detail(data).unwrap_or_default();
    let has_error_member = value.get("error").is_some_and(|error| !error.is_null());
    let has_detail =
        detail.message.is_some() || detail.code.is_some() || detail.error_type.is_some();
    if has_error_member || has_detail {
        let raw_message = detail
            .message
            .unwrap_or_else(|| "stream error without message".to_string());
        let (message, message_truncated) = sanitize_error_message(&raw_message);
        return line_error(
            tool_calls,
            ProviderError::StreamError {
                code: detail.code,
                error_type: detail.error_type,
                message,
                message_truncated,
            },
        );
    }

    // Valid JSON with no recognizable vendor error fields is still an
    // `error` protocol frame, not model output: surface a generic StreamError
    // (never echo the payload and never aggregate it).
    line_error(
        tool_calls,
        ProviderError::StreamError {
            code: None,
            error_type: None,
            message: "stream error without message".to_string(),
            message_truncated: false,
        },
    )
}

/// Handles one decoded OpenAI stream chunk: vendor error, stashed usage,
/// content / reasoning fragments, tool-call aggregation and finish_reason.
fn parse_stream_chunk(
    chunk: OpenAiStreamChunk,
    tool_calls: &mut ToolCallAggregator,
) -> Vec<Result<StreamEvent, ProviderError>> {
    let mut events = Vec::new();

    // Vendor error chunk (the OpenAI streamed-error shape `{"error": {...}}`):
    // parsed explicitly, then emitted as a structured StreamError with the
    // latch set.
    if let Some(error) = chunk.error {
        let raw_message = error
            .message
            .as_ref()
            .and_then(json_value_to_string)
            .unwrap_or_else(|| "stream error without message".to_string());
        let (message, message_truncated) = sanitize_error_message(&raw_message);
        return line_error(
            tool_calls,
            ProviderError::StreamError {
                code: error.code.as_ref().and_then(json_value_to_string),
                error_type: error.error_type.as_ref().and_then(json_value_to_string),
                message,
                message_truncated,
            },
        );
    }

    // The usage-only trailing chunk (empty choices) is stashed first; when
    // finish_reason or EOF arrives it is emitted whole with the Done. It may
    // arrive in the same chunk as finish_reason or later.
    if let Some(usage) = chunk.usage {
        tool_calls.push_usage(usage);
    }
    let Some(choice) = chunk.choices.into_iter().next() else {
        return events;
    };
    // No success events after an error: Delta obeys the same latch as other
    // branches (currently unreachable thanks to the stream termination
    // semantics; defense in depth).
    if let Some(content) = choice.delta.content
        && !tool_calls.errored
    {
        events.push(Ok(StreamEvent::Delta(content)));
    }
    if let Some(reasoning) = choice.delta.reasoning_content
        && !tool_calls.errored
    {
        // Reasoning fragments are forwarded as they arrive (like Delta), not
        // deferred to the end of the turn: consumers render thinking in real
        // time. Each fragment is bounded by the SSE line limit, so no
        // aggregation-side size check is needed.
        events.push(Ok(StreamEvent::Reasoning(reasoning)));
    }

    if let Some(calls) = choice.delta.tool_calls {
        for call in calls {
            if let Err(e) = tool_calls.push_chunk(call) {
                return line_error(tool_calls, e);
            }
        }
    }
    if let Some(finish_reason) = choice.finish_reason {
        // No success events after an error has been seen: ToolCall is
        // blocked just like Done / usage.
        if !tool_calls.errored {
            // The model has finished this turn: all tool-request fragments
            // have necessarily arrived; emit them whole.
            for call in tool_calls.take_all() {
                events.push(Ok(StreamEvent::ToolCall {
                    id: call.id,
                    name: call.name,
                    arguments: call.arguments,
                }));
            }
        }
        tool_calls.set_done_reason(map_finish_reason(&finish_reason));
    }
    events
}

/// Maps the vendor's finish_reason string to
/// [`FinishReason`](crate::provider::FinishReason).
///
/// Common reasons map to typed variants; "tool_calls" means the model ended
/// this turn by requesting tool calls, which is semantically a natural stop;
/// other vendor-specific reasons are surfaced as their raw strings.
fn map_finish_reason(reason: &str) -> FinishReason {
    match reason {
        "stop" | "tool_calls" => FinishReason::Stop,
        "length" => FinishReason::Length,
        "content_filter" => FinishReason::ContentFilter,
        other => FinishReason::Other(other.to_string()),
    }
}

/// Aggregator for streamed tool-call fragments.
///
/// The model may request several tools in one turn; fragments are attributed
/// by `index`. `arguments` fragments with the same index are concatenated in
/// arrival order; id / name are only carried by the first fragment. Reasoning
/// (thinking) is not aggregated here: reasoning fragments are forwarded as
/// they arrive (see [`parse_sse_line`]).
///
/// It also stashes the Done that only becomes complete at the end of the
/// stream: the reason is recorded when finish_reason arrives (tools are
/// emitted whole then), usage arrives later (the usage-only trailing chunk),
/// and when the stream terminates
/// ([`flush_done`](ToolCallAggregator::flush_done)) all three are combined
/// into the Done.
#[derive(Default)]
struct ToolCallAggregator {
    /// Tool calls received so far, in order of first appearance.
    calls: Vec<AccumulatedCall>,
    /// The model has finished this turn (finish_reason has arrived); the Done
    /// is emitted with the usage when the stream terminates.
    done_reason: Option<FinishReason>,
    /// This turn's usage (carried by the usage-only trailing chunk); None
    /// when the endpoint did not return it.
    usage: Option<Usage>,
    /// Error-seen latch: once set, no new Done stash / usage is accepted —
    /// no success events after an error (a finish_reason resent by the
    /// endpoint after an error cannot resurrect the Done).
    errored: bool,
    /// `[DONE]` has arrived and the Done has been produced: every line
    /// arriving afterwards is dropped — `Done` is always the last success
    /// event on the stream, regardless of whether the endpoint behaves.
    finished: bool,
}

/// Maximum number of tool calls per turn; exceeding it is treated as a
/// malicious / broken endpoint: an error is produced and the stream
/// terminates.
const MAX_TOOL_CALLS: usize = 64;
/// Cumulative limit for aggregated tool-argument text (1 MiB); exceeding it
/// produces an error and terminates the stream.
const MAX_ACCUMULATED_TEXT: usize = 1 << 20;

/// Unified error for size-limit violations.
fn limit_error(limit_bytes: usize) -> ProviderError {
    ProviderError::ResponseTooLarge { limit_bytes }
}

/// In-line parse error: produce an error event and **set the errored latch**
/// (dropping the stashed Done) — "no success events after an error".
/// Otherwise, a bad line after finish_reason was stashed would still let the
/// later [DONE] flush an Ok(Done).
fn line_error(
    tool_calls: &mut ToolCallAggregator,
    e: ProviderError,
) -> Vec<Result<StreamEvent, ProviderError>> {
    tool_calls.set_errored();
    vec![Err(e)]
}

/// The accumulated state of one tool call.
struct AccumulatedCall {
    index: usize,
    id: String,
    name: String,
    arguments: String,
}

impl ToolCallAggregator {
    fn push_chunk(&mut self, chunk: OpenAiToolCallChunk) -> Result<(), ProviderError> {
        // Count and cumulative-length limits: guard against unbounded growth
        // and O(n²) degradation from broken endpoints (linear find per
        // chunk).
        let name = chunk
            .function
            .as_ref()
            .and_then(|f| f.name.clone())
            .unwrap_or_default();
        let arguments = chunk
            .function
            .as_ref()
            .and_then(|f| f.arguments.clone())
            .unwrap_or_default();
        if let Some(call) = self.calls.iter_mut().find(|c| c.index == chunk.index) {
            if call.id.is_empty() {
                call.id = chunk.id.unwrap_or_default();
            }
            if call.name.is_empty() {
                call.name = name;
            }
            if call.arguments.len() + arguments.len() > MAX_ACCUMULATED_TEXT {
                return Err(limit_error(MAX_ACCUMULATED_TEXT));
            }
            call.arguments.push_str(&arguments);
        } else {
            // The count limit only applies to new calls: continuation
            // fragments for existing indices are not wrongly rejected (when
            // the 64th call exactly hits the limit, its continuations can
            // still be appended).
            if self.calls.len() >= MAX_TOOL_CALLS {
                return Err(ProviderError::Protocol {
                    message: "tool call count exceeds limit".to_string(),
                });
            }
            // The first fragment of a new call is also subject to the text
            // limit (a soft limit not backed by the line limit).
            if arguments.len() > MAX_ACCUMULATED_TEXT {
                return Err(limit_error(MAX_ACCUMULATED_TEXT));
            }
            self.calls.push(AccumulatedCall {
                index: chunk.index,
                id: chunk.id.unwrap_or_default(),
                name,
                arguments,
            });
        }
        Ok(())
    }

    /// Takes all aggregated calls from this turn and clears them.
    fn take_all(&mut self) -> Vec<AccumulatedCall> {
        std::mem::take(&mut self.calls)
    }

    /// Records this turn's end reason (Done stashed, emitted when the stream
    /// terminates); no-op after an error has been seen.
    fn set_done_reason(&mut self, reason: FinishReason) {
        if !self.errored {
            self.done_reason = Some(reason);
        }
    }

    /// Stashes this turn's usage (carried by the usage-only trailing chunk;
    /// within one turn, a later one overrides an earlier one); no-op after an
    /// error has been seen.
    fn push_usage(&mut self, usage: OpenAiUsage) {
        if !self.errored {
            self.usage = Some(map_usage(usage));
        }
    }

    /// Emits the closing event when the stream terminates; four states:
    /// - errored (an Err has been produced) → empty: the error is delivered;
    ///   nothing more is produced;
    /// - finished ([DONE] processed) → empty: the [DONE] branch has already
    ///   produced the closing item; the EOF fallback produces nothing
    ///   (otherwise the taken done_reason would wrongly yield "without
    ///   finish_reason");
    /// - done_reason stashed → `Ok(Done{reason, usage})` (normal / EOF
    ///   fallback);
    /// - never stashed → `Err("stream ended without finish_reason")`: a
    ///   truncated / empty stream is an error, no longer silently treated as
    ///   a successful turn end (EOF strictness, matching the chat path's
    ///   error on empty choices).
    fn flush_done(&mut self) -> Vec<Result<StreamEvent, ProviderError>> {
        if self.errored || self.finished {
            return Vec::new();
        }
        let Some(reason) = self.done_reason.take() else {
            return vec![Err(ProviderError::Protocol {
                message: "stream ended without finish_reason".into(),
            })];
        };
        let usage = self.usage.take();
        vec![Ok(StreamEvent::Done { reason, usage })]
    }

    /// When the stream terminates with an error, sets the latch and drops the
    /// stashed Done: no success events after an error (a finish_reason resent
    /// by the endpoint cannot resurrect the Done).
    fn set_errored(&mut self) {
        self.errored = true;
        self.done_reason = None;
    }
}

/// Maps the vendor's wire usage to [`Usage`](crate::provider::Usage).
///
/// The cache count prefers the nested `prompt_tokens_details.cached_tokens`
/// (the OpenAI / DeepSeek shape) and falls back to the flat
/// `prompt_cache_hit_tokens` (endpoints sending only DeepSeek's older flat
/// form); when neither is present the breakdown is reported as absent rather
/// than as zero.
fn map_usage(wire: OpenAiUsage) -> Usage {
    let cached_tokens = wire
        .prompt_tokens_details
        .and_then(|details| details.cached_tokens)
        .or(wire.prompt_cache_hit_tokens);
    Usage {
        prompt_tokens: wire.prompt_tokens,
        completion_tokens: wire.completion_tokens,
        total_tokens: wire.total_tokens,
        cached_tokens,
    }
}

/// Maps a transport error to
/// [`ProviderError`](crate::provider::ProviderError); details are carried as
/// text, without introducing reqwest's concrete error types.
/// Timeouts get their own category,
/// [`ProviderError::Timeout`](crate::provider::ProviderError::Timeout), which
/// is retryable and distinct from business errors.
fn map_network_error(e: reqwest::Error) -> ProviderError {
    if e.is_timeout() {
        ProviderError::Timeout(TimeoutStage::Transport)
    } else {
        // reqwest errors may embed the full request URL (including query
        // strings). Keep only the endpoint origin as diagnostic context and
        // drop the URL before formatting the rest of the error.
        let endpoint = e.url().map(|url| url.origin().ascii_serialization());
        let detail = e.without_url().to_string();
        let message = match endpoint {
            Some(endpoint) => format!("{detail} ({endpoint})"),
            None => detail,
        };
        ProviderError::Network(message)
    }
}

/// Parsed vendor error fields from a non-2xx response body.
#[derive(Default)]
struct ParsedErrorDetail {
    code: Option<String>,
    error_type: Option<String>,
    message: Option<String>,
}

/// Non-success status codes → [`ProviderError::Http`].
///
/// Every non-2xx response (including 429) carries the complete HTTP metadata:
/// status, vendor code/type, sanitized message, and parsed `Retry-After`.
/// There is deliberately no vendor-specific classification here.
fn map_status_error(
    status: u16,
    headers: &reqwest::header::HeaderMap,
    body: &str,
    body_truncated: bool,
) -> ProviderError {
    let detail = parse_error_detail(body).unwrap_or_default();
    let raw_message = detail.message.unwrap_or_else(|| {
        if body.is_empty() {
            format!("provider returned an empty HTTP {status} error response")
        } else {
            body.to_string()
        }
    });
    let (message, message_truncated) = sanitize_error_message(&raw_message);
    let mut error =
        HttpError::new(status, message).with_message_truncated(body_truncated || message_truncated);
    if let Some(code) = detail.code {
        error = error.with_code(code);
    }
    if let Some(error_type) = detail.error_type {
        error = error.with_error_type(error_type);
    }
    if let Some(retry_after) = extract_retry_after(headers) {
        error = error.with_retry_after(retry_after);
    }
    ProviderError::Http(error)
}

/// Parses a vendor error body across the common OpenAI-compatible shapes:
///
/// - `{"error": {"code": ..., "type": ..., "message": ...}}`
/// - `{"error": "text"}`
/// - top-level `{"code": ..., "type": ..., "message": ...}`
fn parse_error_detail(body: &str) -> Option<ParsedErrorDetail> {
    let value: serde_json::Value = serde_json::from_str(body).ok()?;
    let mut detail = ParsedErrorDetail::default();
    if let Some(error) = value.get("error") {
        match error {
            serde_json::Value::Object(object) => {
                detail.code = object.get("code").and_then(json_value_to_string);
                detail.error_type = object.get("type").and_then(json_value_to_string);
                detail.message = object.get("message").and_then(json_value_to_string);
            }
            serde_json::Value::String(message) => detail.message = Some(message.clone()),
            _ => {}
        }
    }
    if detail.code.is_none() {
        detail.code = value.get("code").and_then(json_value_to_string);
    }
    if detail.error_type.is_none() {
        detail.error_type = value.get("type").and_then(json_value_to_string);
    }
    if detail.message.is_none() {
        detail.message = value.get("message").and_then(json_value_to_string);
    }
    Some(detail)
}

/// Converts a JSON string/number scalar to text; other JSON types are absent.
fn json_value_to_string(value: &serde_json::Value) -> Option<String> {
    match value {
        serde_json::Value::String(value) => Some(value.clone()),
        serde_json::Value::Number(value) => Some(value.to_string()),
        _ => None,
    }
}

/// Parses the `Retry-After` response header: numeric seconds or an HTTP date
/// (RFC 7231). A date in the past yields a zero delay.
fn extract_retry_after(headers: &reqwest::header::HeaderMap) -> Option<Duration> {
    let value = headers
        .get(reqwest::header::RETRY_AFTER)?
        .to_str()
        .ok()?
        .trim();
    if let Ok(seconds) = value.parse::<u64>() {
        return Some(Duration::from_secs(seconds));
    }
    let retry_at = httpdate::parse_http_date(value).ok()?;
    Some(
        retry_at
            .duration_since(SystemTime::now())
            .unwrap_or(Duration::ZERO),
    )
}

/// Extracts the vendor's error message from an error response body and
/// sanitizes it; falls back to the sanitized raw body when extraction fails.
fn extract_error_message(body: &str) -> String {
    let raw = parse_error_detail(body)
        .and_then(|detail| detail.message)
        .unwrap_or_else(|| body.to_string());
    sanitize_error_message(&raw).0
}

/// Sanitizes an error message and bounds it to [`MAX_ERROR_MESSAGE`] bytes.
///
/// HTML tags are stripped, whitespace/control characters are collapsed into
/// single spaces, and truncation preserves UTF-8 character boundaries. The
/// returned bool reports whether length truncation occurred.
fn sanitize_error_message(input: &str) -> (String, bool) {
    let cleaned = strip_html_and_collapse_whitespace(input);
    truncate_error_message(&cleaned, MAX_ERROR_MESSAGE)
}

/// Best-effort HTML tag stripping plus whitespace/control-character collapse.
fn strip_html_and_collapse_whitespace(input: &str) -> String {
    let mut output = String::with_capacity(input.len().min(MAX_ERROR_MESSAGE));
    let mut chars = input.chars().peekable();
    let mut in_tag = false;
    let mut pending_space = false;
    while let Some(character) = chars.next() {
        if in_tag {
            if character == '>' {
                in_tag = false;
            }
            continue;
        }
        if character == '<'
            && chars
                .peek()
                .is_some_and(|next| next.is_ascii_alphabetic() || matches!(next, '/' | '!' | '?'))
        {
            in_tag = true;
            continue;
        }
        if character.is_whitespace() || character.is_control() {
            if !output.is_empty() {
                pending_space = true;
            }
            continue;
        }
        if pending_space {
            output.push(' ');
            pending_space = false;
        }
        output.push(character);
    }
    output
}

/// Truncates text to at most `max_bytes` bytes, appending an ellipsis and
/// returning whether truncation happened.
fn truncate_error_message(input: &str, max_bytes: usize) -> (String, bool) {
    if input.len() <= max_bytes {
        return (input.to_string(), false);
    }
    const ELLIPSIS: &str = "…";
    let mut end = max_bytes.saturating_sub(ELLIPSIS.len());
    while end > 0 && !input.is_char_boundary(end) {
        end -= 1;
    }
    let mut output = String::with_capacity(end + ELLIPSIS.len());
    output.push_str(&input[..end]);
    output.push_str(ELLIPSIS);
    (output, true)
}

/// Parses a vendor response into [`ChatResponse`](crate::provider::ChatResponse).
///
/// One wire reply (text + reasoning + multiple tool requests from the same
/// turn) maps to **one** [`Message::Assistant`] message, one-to-one with the
/// vendor wire structure; splitting it apart would break conversation-history
/// validation at vendors like DeepSeek.
fn parse_response(body: &str) -> Result<ChatResponse, ProviderError> {
    let parsed: OpenAiChatResponse =
        serde_json::from_str(body).map_err(|e| ProviderError::Decode {
            message: format!("invalid provider response: {e}"),
        })?;
    let choice = parsed
        .choices
        .into_iter()
        .next()
        .ok_or_else(|| ProviderError::Protocol {
            message: "provider returned empty choices".to_string(),
        })?;

    let wire = choice.message;
    // Reply content is currently text; future multimodal replies fall back
    // to serializing as text.
    let content = match wire.content {
        Some(serde_json::Value::String(s)) => s,
        Some(other) => other.to_string(),
        None => String::new(),
    };
    let raw_tool_calls = wire.tool_calls.unwrap_or_default();
    // Count limit: same constant as the streaming aggregator — a malicious
    // endpoint could pack a huge response body with massive tool calls, each
    // executing user code.
    if raw_tool_calls.len() > MAX_TOOL_CALLS {
        return Err(ProviderError::Protocol {
            message: format!("too many tool calls ({})", raw_tool_calls.len()),
        });
    }
    let tool_calls: Vec<ToolCall> = raw_tool_calls
        .into_iter()
        .map(|call| ToolCall {
            id: call.id,
            name: call.function.name,
            arguments: call.function.arguments,
        })
        .collect();
    // When the model produced nothing it is still an empty Assistant,
    // keeping the convention that each turn has exactly one reply.
    // Usage presence is preserved: compatible endpoints that omit usage in
    // non-streaming responses yield None, matching the streaming `Done`
    // semantics ("not reported" stays distinguishable from a reported zero).
    Ok(ChatResponse {
        message: Message::Assistant {
            content,
            reasoning: wire.reasoning_content,
            tool_calls,
        },
        finish_reason: map_finish_reason(&choice.finish_reason),
        usage: parsed.usage.map(map_usage),
    })
}

/// The wire request format for OpenAI-compatible APIs (sent only, never
/// parsed).
#[derive(serde::Serialize)]
struct OpenAiChatRequest {
    model: String,
    messages: Vec<OpenAiMessage>,
    /// Tool definitions; not sent when empty.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tools: Vec<OpenAiToolDef>,
    /// Must be explicitly enabled for streaming requests; not sent for
    /// non-streaming requests.
    #[serde(skip_serializing_if = "Option::is_none")]
    stream: Option<bool>,
    /// Explicitly enables usage reporting for streaming requests (otherwise
    /// streamed endpoint responses never carry usage); sent only when
    /// streaming.
    #[serde(skip_serializing_if = "Option::is_none")]
    stream_options: Option<StreamOptions>,
    /// Sampling temperature; vendor default when unset.
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    /// Maximum number of tokens for the reply; vendor default when unset.
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<u32>,
    /// Structured output: endpoint-side best-effort constraint (the
    /// OpenAI-compatible `json_schema` shape); unsupported endpoints ignore
    /// it or error, with framework-side validation as the fallback.
    #[serde(skip_serializing_if = "Option::is_none")]
    response_format: Option<OpenAiResponseFormat>,
    /// Vendor extension parameters: keys are wire field names, serialized
    /// into the request body verbatim.
    #[serde(flatten)]
    extra: BTreeMap<String, serde_json::Value>,
}

/// Wire shapes of `response_format`: `json_schema` (OpenAI-native structured
/// output, optionally strict) or `json_object` (the degraded shape that only
/// constrains "is valid JSON").
#[derive(Serialize)]
struct OpenAiResponseFormat {
    #[serde(rename = "type")]
    kind: &'static str,
    /// Strict-mode switch (the `strict` parameter of OpenAI-native structured
    /// output); not carried by the `json_object` shape.
    #[serde(skip_serializing_if = "Option::is_none")]
    strict: Option<bool>,
    /// Schema container; not carried by the `json_object` shape.
    #[serde(skip_serializing_if = "Option::is_none")]
    json_schema: Option<OpenAiJsonSchema>,
}

#[derive(Serialize)]
struct OpenAiJsonSchema {
    name: &'static str,
    schema: serde_json::Value,
}

impl OpenAiResponseFormat {
    /// Builds the `json_schema` shape from the schema in
    /// ModelOptions.structured.
    ///
    /// **strict strengthening**: when the schema satisfies OpenAI's
    /// strict-mode preconditions (top-level object with `required` covering
    /// all properties; the `schemars` generation path satisfies this
    /// naturally), add `additionalProperties: false` and set `strict: true`
    /// — the endpoint constraint is upgraded from best-effort to strict; when
    /// the preconditions are not met, send non-strict (hand-written schemas
    /// are not reshaped automatically; conformance is guaranteed by
    /// framework-side validation retries).
    fn from_schema(schema: &serde_json::Value) -> Self {
        if schema.get("type").and_then(|t| t.as_str()) == Some("object")
            && let (Some(properties), Some(required)) = (
                schema.get("properties").and_then(|p| p.as_object()),
                schema.get("required").and_then(|r| r.as_array()),
            )
            && required.len() == properties.len()
            && required.iter().all(|k| k.is_string())
        {
            let mut strict_schema = schema.clone();
            strict_schema["additionalProperties"] = serde_json::Value::Bool(false);
            Self {
                kind: "json_schema",
                strict: Some(true),
                json_schema: Some(OpenAiJsonSchema {
                    name: "output",
                    schema: strict_schema,
                }),
            }
        } else {
            Self {
                kind: "json_schema",
                strict: None,
                json_schema: Some(OpenAiJsonSchema {
                    name: "output",
                    schema: schema.clone(),
                }),
            }
        }
    }

    /// The `json_object` shape: constrains only "is valid JSON" (the degraded
    /// shape for older compatible endpoints).
    fn json_object() -> Self {
        Self {
            kind: "json_object",
            strict: None,
            json_schema: None,
        }
    }
}

/// Extracts vendor extension parameters from [`ModelOptions`].
///
/// Only the request **envelope** is filtered out (model / messages / tools /
/// stream / stream_options): those keys describe the request the framework is
/// driving (and, for `model`, the identity it reports in run summaries), so a
/// caller value would replace it rather than tune it. Everything else passes
/// through verbatim — including keys naming a managed parameter
/// (`temperature` / `max_tokens` / `response_format`), where the explicit wire
/// value wins over the typed field (see `wire_request`).
fn wire_extra(options: &ModelOptions) -> BTreeMap<String, serde_json::Value> {
    options
        .extra
        .iter()
        .filter(|(key, _)| {
            !matches!(
                key.as_str(),
                "model" | "messages" | "tools" | "stream" | "stream_options"
            )
        })
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect()
}

/// Headers the framework owns because they describe the request it actually
/// sends: a caller value would contradict the body or the connection instead
/// of customizing the endpoint call (a stale `Content-Length` corrupts the
/// framing of the JSON body). Entries with these names are dropped from
/// [`ModelOptions::headers`].
///
/// `Content-Type` is deliberately *not* here — a vendor media type or charset
/// is a legitimate per-endpoint requirement, and the body stays the same JSON
/// either way.
const FRAMEWORK_HEADERS: [&str; 5] = [
    "content-length",
    "transfer-encoding",
    "connection",
    "host",
    "upgrade",
];

/// Converts [`ModelOptions::headers`] into an HTTP header map.
///
/// Invalid names and values are **reported, never dropped**: a header that
/// silently never arrives looks like an endpoint problem, while a failed
/// request names the culprit. Rejecting values carrying control characters
/// (CR / LF) is also what makes header injection through a value impossible.
fn wire_headers(options: &ModelOptions) -> Result<reqwest::header::HeaderMap, ProviderError> {
    let mut headers = reqwest::header::HeaderMap::new();
    for (name, value) in &options.headers {
        if FRAMEWORK_HEADERS
            .iter()
            .any(|owned| name.eq_ignore_ascii_case(owned))
        {
            continue;
        }
        let header_name =
            reqwest::header::HeaderName::from_bytes(name.as_bytes()).map_err(|_| {
                ProviderError::Protocol {
                    message: format!("invalid request header name: {name:?}"),
                }
            })?;
        let header_value =
            reqwest::header::HeaderValue::from_str(value).map_err(|_| ProviderError::Protocol {
                message: format!("invalid value for request header {name:?}"),
            })?;
        headers.insert(header_name, header_value);
    }
    Ok(headers)
}

/// Usage switch for streaming requests (the OpenAI `stream_options`
/// parameter).
#[derive(serde::Serialize)]
struct StreamOptions {
    include_usage: bool,
}

/// The wire message format for OpenAI-compatible APIs (shared by requests
/// and responses).
#[derive(serde::Serialize, serde::Deserialize)]
struct OpenAiMessage {
    role: String,
    /// Content: a string (single text block) or an array of content blocks
    /// (multiple blocks, e.g. image-text mixes).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    content: Option<serde_json::Value>,
    /// The model's reasoning; provided by thinking models like DeepSeek /
    /// Qwen3.
    ///
    /// Must be carried back verbatim when the history is sent again, or the
    /// API rejects the request; the `alias` accommodates endpoints like
    /// Ollama that use the `reasoning` field name.
    #[serde(default, skip_serializing_if = "Option::is_none", alias = "reasoning")]
    reasoning_content: Option<String>,
    /// The model's tool-call requests; carried only by assistant messages.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<OpenAiToolCall>>,
    /// Which call the tool result corresponds to; carried only by messages
    /// with role=tool.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    tool_call_id: Option<String>,
}

impl OpenAiMessage {
    fn from_message(message: &Message) -> Self {
        match message {
            Message::System(content) => Self::text("system", content),
            Message::User(blocks) => Self {
                role: "user".to_string(),
                content: user_content(blocks),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
            },
            Message::Assistant {
                content,
                reasoning,
                tool_calls,
            } => Self {
                role: "assistant".to_string(),
                // A pure-tool turn (no text) does not send an empty content
                // field, matching vendor wire conventions.
                content: (!content.is_empty()).then(|| serde_json::Value::String(content.clone())),
                reasoning_content: reasoning.clone(),
                tool_calls: (!tool_calls.is_empty()).then(|| {
                    tool_calls
                        .iter()
                        .map(|call| OpenAiToolCall {
                            id: call.id.clone(),
                            kind: "function".to_string(),
                            function: OpenAiFunctionCall {
                                name: call.name.clone(),
                                arguments: call.arguments.clone(),
                            },
                        })
                        .collect()
                }),
                tool_call_id: None,
            },
            Message::ToolResult { id, content } => Self {
                role: "tool".to_string(),
                content: Some(serde_json::Value::String(content.clone())),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: Some(id.clone()),
            },
        }
    }

    fn text(role: &str, content: &str) -> Self {
        Self {
            role: role.to_string(),
            content: Some(serde_json::Value::String(content.to_string())),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
        }
    }
}

/// Maps the content blocks of a user message to the wire content field.
///
/// A single text block stays a string (compatible with existing wire
/// shapes); multiple blocks (mixed text / image / pass-through) serialize to
/// an array of content blocks `[{"type": "text", "text": "..."},
/// {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}]`.
fn user_content(blocks: &[ContentBlock]) -> Option<serde_json::Value> {
    match blocks {
        [ContentBlock::Text(text)] => Some(serde_json::Value::String(text.clone())),
        blocks => {
            let parts: Vec<serde_json::Value> = blocks.iter().map(content_block_wire).collect();
            (!parts.is_empty()).then_some(serde_json::Value::Array(parts))
        }
    }
}

/// One content block → the wire content-block shape.
///
/// Images are carried as the OpenAI-compatible `image_url` block with a
/// base64 data URL built from the raw bytes (no URL passed through: the
/// framework only ships images it holds itself; callers with a hosted URL
/// can still reference it via a text block).
fn content_block_wire(block: &ContentBlock) -> serde_json::Value {
    match block {
        ContentBlock::Text(text) => serde_json::json!({"type": "text", "text": text}),
        ContentBlock::Image(image) => serde_json::json!({
            "type": "image_url",
            "image_url": {
                "url": format!(
                    "data:{};base64,{}",
                    image.mime_type,
                    base64::engine::general_purpose::STANDARD.encode(&image.data)
                )
            }
        }),
        // Pass-through: the caller built the wire block (e.g. `input_audio`
        // / `file`), the provider ships it verbatim.
        ContentBlock::Wire(value) => value.clone(),
    }
}

/// One tool call in the wire format.
#[derive(serde::Serialize, serde::Deserialize)]
struct OpenAiToolCall {
    id: String,
    /// Tool type; always "function".
    #[serde(rename = "type")]
    kind: String,
    function: OpenAiFunctionCall,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct OpenAiFunctionCall {
    name: String,
    /// Arguments generated by the model (JSON text).
    arguments: String,
}

/// A tool definition in the wire format.
#[derive(serde::Serialize)]
struct OpenAiToolDef {
    #[serde(rename = "type")]
    kind: &'static str,
    function: OpenAiFunctionDef,
}

#[derive(serde::Serialize)]
struct OpenAiFunctionDef {
    name: String,
    description: String,
    parameters: serde_json::Value,
}

impl OpenAiToolDef {
    fn from_schema(schema: &ToolSchema) -> Self {
        Self {
            kind: "function",
            function: OpenAiFunctionDef {
                name: schema.name.clone(),
                description: schema.description.clone(),
                parameters: schema.parameters.clone(),
            },
        }
    }
}

/// The wire usage format for OpenAI-compatible APIs (shared by non-streaming
/// responses and streamed trailing chunks).
#[derive(serde::Deserialize)]
struct OpenAiUsage {
    prompt_tokens: u32,
    completion_tokens: u32,
    total_tokens: u32,
    /// Prompt breakdown; absent on endpoints that do not report one (kept
    /// optional so "not reported" stays distinguishable from a reported
    /// zero, matching the enclosing usage semantics).
    #[serde(default)]
    prompt_tokens_details: Option<OpenAiPromptTokensDetails>,
    /// DeepSeek's flat cache-hit count; compatible endpoints that predate the
    /// nested breakdown only send this form.
    #[serde(default)]
    prompt_cache_hit_tokens: Option<u32>,
}

/// The wire prompt breakdown (OpenAI `usage.prompt_tokens_details`; DeepSeek
/// documents its `cached_tokens` as the same value as
/// `prompt_cache_hit_tokens`).
#[derive(serde::Deserialize)]
struct OpenAiPromptTokensDetails {
    /// Prompt tokens served from the prompt cache.
    #[serde(default)]
    cached_tokens: Option<u32>,
}

/// The wire response format for OpenAI-compatible APIs (only the needed
/// fields).
#[derive(serde::Deserialize)]
struct OpenAiChatResponse {
    choices: Vec<OpenAiChoice>,
    /// Non-streaming usage; compatible endpoints that omit it deserialize to
    /// None (matches the streaming `Done` usage semantics — "not returned"
    /// stays distinguishable from a reported zero).
    #[serde(default)]
    usage: Option<OpenAiUsage>,
}

#[derive(serde::Deserialize)]
struct OpenAiChoice {
    message: OpenAiMessage,
    finish_reason: String,
}

/// The streamed response chunk format for OpenAI-compatible APIs (only the
/// needed fields).
#[derive(serde::Deserialize)]
struct OpenAiStreamChunk {
    /// Empty by default: a usage-only trailing chunk may omit the choices key
    /// (a compatible shape with the same semantics as "choices empty").
    #[serde(default)]
    choices: Vec<OpenAiStreamChoice>,
    /// Streamed usage: with include_usage on, the usage-only trailing chunk
    /// (empty choices) at the end of the stream carries this turn's totals;
    /// None for most chunks.
    #[serde(default)]
    usage: Option<OpenAiUsage>,
    /// Vendor error chunk (`{"error": {"message": ...}}`; the OpenAI
    /// streamed-error shape, parsed explicitly rather than inferred from
    /// missing fields).
    #[serde(default)]
    error: Option<OpenAiStreamError>,
}

/// A vendor streamed error.
#[derive(serde::Deserialize)]
struct OpenAiStreamError {
    /// Human-readable error text; missing/null/non-scalar becomes a generic
    /// fallback.
    #[serde(default)]
    message: Option<serde_json::Value>,
    /// Vendor machine-readable code (string or number).
    #[serde(default)]
    code: Option<serde_json::Value>,
    /// Vendor error type (string or number).
    #[serde(default, rename = "type")]
    error_type: Option<serde_json::Value>,
}

#[derive(serde::Deserialize)]
struct OpenAiStreamChoice {
    delta: OpenAiStreamDelta,
    /// null in most chunks; the end reason is only given in the last chunk.
    #[serde(default)]
    finish_reason: Option<String>,
}

#[derive(serde::Deserialize)]
struct OpenAiStreamDelta {
    /// Incremental content; null in most chunks (the first chunk only carries
    /// role).
    #[serde(default)]
    content: Option<String>,
    /// Incremental reasoning fragments; thinking models emit reasoning first,
    /// then content or tool requests.
    /// The `alias` accommodates endpoints like Ollama that use the
    /// `reasoning` field name.
    #[serde(default, alias = "reasoning")]
    reasoning_content: Option<String>,
    /// Tool-call fragments; the same call is distinguished by `index`, and
    /// `arguments` are fragments to be concatenated.
    #[serde(default)]
    tool_calls: Option<Vec<OpenAiToolCallChunk>>,
}

/// One tool-call fragment in a streamed response.
#[derive(serde::Deserialize)]
struct OpenAiToolCallChunk {
    /// Which call this fragment belongs to; fragments with the same index
    /// belong to the same call.
    index: usize,
    /// Call id; carried only by the first fragment.
    #[serde(default)]
    id: Option<String>,
    /// Function info; some fragments only carry an arguments increment.
    #[serde(default)]
    function: Option<OpenAiFunctionChunk>,
}

#[derive(serde::Deserialize)]
struct OpenAiFunctionChunk {
    /// Function name; carried only by the first fragment.
    #[serde(default)]
    name: Option<String>,
    /// An arguments fragment (part of the JSON text); fragments with the same
    /// index are concatenated in order into the complete JSON.
    #[serde(default)]
    arguments: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::message::ImageContent;
    use molo_core::run::RunContext;
    use reqwest::header::{HeaderMap, RETRY_AFTER};
    use serde_json::json;

    // —— HTTP error mapping ——

    fn http_error(error: ProviderError) -> HttpError {
        match error {
            ProviderError::Http(error) => error,
            other => panic!("expected Http error, got {other:?}"),
        }
    }

    #[test]
    fn status_429_preserves_quota_code_and_message_without_heuristic() {
        // The old implementation guessed `insufficient_quota` from the
        // message. The new mapping keeps it as ordinary vendor metadata.
        let body = r#"{"error":{"code":"insufficient_quota","type":"insufficient_quota","message":"You exceeded your current quota"}}"#;
        let error = http_error(map_status_error(429, &HeaderMap::new(), body, false));
        assert_eq!(error.status, 429);
        assert_eq!(error.code.as_deref(), Some("insufficient_quota"));
        assert_eq!(error.error_type.as_deref(), Some("insufficient_quota"));
        assert_eq!(error.message, "You exceeded your current quota");
        assert_eq!(error.retry_after, None);
        assert!(!error.message_truncated);
    }

    #[test]
    fn status_429_rate_limited_with_retry_after() {
        let mut headers = HeaderMap::new();
        headers.insert(RETRY_AFTER, "5".parse().unwrap());
        let body = r#"{"error":{"message":"rate limit exceeded"}}"#;
        let error = http_error(map_status_error(429, &headers, body, false));
        assert_eq!(error.status, 429);
        assert_eq!(error.retry_after, Some(Duration::from_secs(5)));
    }

    #[test]
    fn status_429_without_retry_after_header() {
        let body = r#"{"error":{"message":"rate limit exceeded"}}"#;
        let error = http_error(map_status_error(429, &HeaderMap::new(), body, false));
        assert_eq!(error.retry_after, None);
    }

    #[test]
    fn status_5xx_goes_to_http_with_status() {
        let body = r#"{"error":{"message":"server overloaded"}}"#;
        let error = http_error(map_status_error(503, &HeaderMap::new(), body, false));
        assert_eq!(error.status, 503);
        assert_eq!(error.message, "server overloaded");
    }

    #[test]
    fn maps_numeric_vendor_code_and_error_type() {
        let body = r#"{"error":{"code":4291,"type":"rate_limit_error","message":"slow down"}}"#;
        let error = http_error(map_status_error(429, &HeaderMap::new(), body, false));
        assert_eq!(error.code.as_deref(), Some("4291"));
        assert_eq!(error.error_type.as_deref(), Some("rate_limit_error"));
    }

    #[test]
    fn maps_error_string_and_top_level_shapes() {
        let error = http_error(map_status_error(
            502,
            &HeaderMap::new(),
            r#"{"error":"bad gateway"}"#,
            false,
        ));
        assert_eq!(error.message, "bad gateway");

        let error = http_error(map_status_error(
            400,
            &HeaderMap::new(),
            r#"{"code":"E123","message":"invalid input"}"#,
            false,
        ));
        assert_eq!(error.code.as_deref(), Some("E123"));
        assert_eq!(error.message, "invalid input");
    }

    #[test]
    fn sanitizes_html_and_bounds_error_message() {
        let body = format!("<html><body>Oops<br>{}</body></html>", "x".repeat(4096));
        let error = http_error(map_status_error(500, &HeaderMap::new(), &body, false));
        assert!(!error.message.contains('<'));
        assert!(error.message.len() <= MAX_ERROR_MESSAGE);
        assert!(error.message_truncated);
        assert!(error.message.ends_with('…'));
    }

    #[test]
    fn parses_retry_after_http_date() {
        let mut headers = HeaderMap::new();
        let retry_at = SystemTime::now() + Duration::from_secs(5);
        headers.insert(
            RETRY_AFTER,
            httpdate::fmt_http_date(retry_at).parse().unwrap(),
        );
        let error = http_error(map_status_error(
            429,
            &headers,
            r#"{"error":{"message":"rate limit exceeded"}}"#,
            false,
        ));
        let retry_after = error.retry_after.expect("HTTP-date must parse");
        assert!(retry_after >= Duration::from_secs(3) && retry_after <= Duration::from_secs(6));
    }

    #[test]
    fn empty_error_body_has_fallback_message() {
        let error = http_error(map_status_error(503, &HeaderMap::new(), "", false));
        assert!(error.message.contains("empty HTTP 503"));
    }

    #[test]
    fn network_error_redacts_url_path_query_and_userinfo() {
        // Build a reqwest error locally (invalid URL) and attach a sensitive
        // URL manually, so the test does not depend on network access.
        let err = reqwest::Client::new()
            .get("http://[::1")
            .build()
            .unwrap_err()
            .with_url(
                reqwest::Url::parse(
                    "http://user:secret@api.example.com:8080/private/path?token=secret",
                )
                .unwrap(),
            );
        match map_network_error(err) {
            ProviderError::Network(message) => {
                assert!(message.contains("api.example.com:8080"));
                assert!(!message.contains("user:secret"));
                assert!(!message.contains("private/path"));
                assert!(!message.contains("token=secret"));
            }
            other => panic!("expected Network error, got {other:?}"),
        }
    }

    #[test]
    fn maps_message_to_wire() {
        let message = Message::user("hi");
        let wire = OpenAiMessage::from_message(&message);
        assert_eq!(
            serde_json::to_value(&wire).unwrap(),
            json!({"role": "user", "content": "hi"})
        );
    }

    #[test]
    fn maps_multi_block_user_content_to_wire_parts() {
        // Multiple content blocks serialize to the wire's content-block
        // array; a single text block stays a string (see maps_message_to_wire).
        let message = Message::user_blocks(vec![
            ContentBlock::Text("take a look:".into()),
            ContentBlock::Text("see the attachment".into()),
        ]);
        assert_eq!(
            serde_json::to_value(OpenAiMessage::from_message(&message)).unwrap(),
            json!({
                "role": "user",
                "content": [
                    {"type": "text", "text": "take a look:"},
                    {"type": "text", "text": "see the attachment"}
                ]
            })
        );
    }

    #[test]
    fn maps_image_block_to_wire_data_url() {
        // An image block serializes to the OpenAI-compatible image_url block
        // with a base64 data URL; a single image block forces the array shape
        // (a bare string would not be a valid image carrier).
        let message = Message::user_blocks(vec![ContentBlock::Image(ImageContent::new(
            "image/png",
            b"fake-png-bytes".to_vec(),
        ))]);
        let expected_b64 = base64::engine::general_purpose::STANDARD.encode(b"fake-png-bytes");
        assert_eq!(
            serde_json::to_value(OpenAiMessage::from_message(&message)).unwrap(),
            json!({
                "role": "user",
                "content": [{
                    "type": "image_url",
                    "image_url": {"url": format!("data:image/png;base64,{expected_b64}")}
                }]
            })
        );
    }

    #[test]
    fn passes_through_wire_blocks() {
        // Vendor-shaped blocks (e.g. input_audio / file parts) pass through
        // into the content array verbatim — no framework-side knowledge of
        // the modality needed.
        let message = Message::user_blocks(vec![
            ContentBlock::Wire(json!({
                "type": "input_audio",
                "input_audio": {
                    "data": "UklGRi4A",
                    "format": "wav"
                }
            })),
            ContentBlock::Text("transcribe this".into()),
        ]);
        assert_eq!(
            serde_json::to_value(OpenAiMessage::from_message(&message)).unwrap(),
            json!({
                "role": "user",
                "content": [
                    {
                        "type": "input_audio",
                        "input_audio": {"data": "UklGRi4A", "format": "wav"}
                    },
                    {"type": "text", "text": "transcribe this"}
                ]
            })
        );
    }

    #[test]
    fn maps_mixed_text_and_image_blocks() {
        // Text + image in one user message: both serialize into the content
        // block array, text as text and image as image_url (the wire shape
        // consumed by qwen-vl / gpt-4o-class multimodal models).
        let message = Message::user_blocks(vec![
            ContentBlock::Text("what is this?".into()),
            ContentBlock::Image(ImageContent::new("image/jpeg", vec![1, 2, 3])),
        ]);
        assert_eq!(
            serde_json::to_value(OpenAiMessage::from_message(&message)).unwrap(),
            json!({
                "role": "user",
                "content": [
                    {"type": "text", "text": "what is this?"},
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AQID"}}
                ]
            })
        );
    }

    #[test]
    fn maps_system_and_assistant_roles() {
        assert_eq!(
            OpenAiMessage::from_message(&Message::system("s")).role,
            "system"
        );
        assert_eq!(
            OpenAiMessage::from_message(&Message::assistant("a")).role,
            "assistant"
        );
    }

    #[test]
    fn maps_tool_call_to_wire() {
        let message = Message::Assistant {
            content: String::new(),
            reasoning: None,
            tool_calls: vec![ToolCall {
                id: "call_1".into(),
                name: "calculator".into(),
                arguments: r#"{"expression":"1+1"}"#.into(),
            }],
        };
        assert_eq!(
            serde_json::to_value(OpenAiMessage::from_message(&message)).unwrap(),
            json!({
                "role": "assistant",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "calculator", "arguments": "{\"expression\":\"1+1\"}"}
                }]
            })
        );
    }

    #[test]
    fn maps_tool_result_to_wire() {
        let message = Message::ToolResult {
            id: "call_1".into(),
            content: "2".into(),
        };
        assert_eq!(
            serde_json::to_value(OpenAiMessage::from_message(&message)).unwrap(),
            json!({"role": "tool", "tool_call_id": "call_1", "content": "2"})
        );
    }

    #[test]
    fn maps_reasoning_to_wire() {
        let message = Message::assistant_with_reasoning("2", "thinking process");
        assert_eq!(
            serde_json::to_value(OpenAiMessage::from_message(&message)).unwrap(),
            json!({
                "role": "assistant",
                "content": "2",
                "reasoning_content": "thinking process"
            })
        );
    }

    #[test]
    fn omits_empty_reasoning_in_wire() {
        let message = Message::assistant("2");
        assert_eq!(
            serde_json::to_value(OpenAiMessage::from_message(&message)).unwrap(),
            json!({"role": "assistant", "content": "2"})
        );
    }

    #[test]
    fn parses_reasoning_content() {
        let body = r#"{"choices":[{"message":{"role":"assistant","content":"2","reasoning_content":"thinking process"},"finish_reason":"stop"}]}"#;
        let response = parse_response(body).unwrap();
        assert_eq!(
            response.message,
            Message::assistant_with_reasoning("2", "thinking process")
        );
    }

    #[test]
    fn parses_reasoning_with_tool_call() {
        // The model requests a tool after reasoning: content is empty and the
        // reasoning rides along with the tool call.
        let body = r#"{"choices":[{"message":{"role":"assistant","content":null,"reasoning_content":"decided","tool_calls":[{"id":"call_1","type":"function","function":{"name":"calculator","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}"#;
        let response = parse_response(body).unwrap();
        assert_eq!(
            response.message,
            Message::Assistant {
                content: String::new(),
                reasoning: Some("decided".into()),
                tool_calls: vec![ToolCall {
                    id: "call_1".into(),
                    name: "calculator".into(),
                    arguments: "{}".into(),
                }],
            }
        );
    }

    #[test]
    fn accepts_ollama_reasoning_field() {
        // Ollama's qwen3 uses the `reasoning` field name; deserialization
        // must accommodate it.
        let body = r#"{"choices":[{"message":{"role":"assistant","content":"2","reasoning":"thinking"},"finish_reason":"stop"}]}"#;
        let response = parse_response(body).unwrap();
        assert_eq!(
            response.message,
            Message::assistant_with_reasoning("2", "thinking")
        );
    }

    #[test]
    fn serializes_tool_defs() {
        let schema = ToolSchema::new(
            "calculator",
            "Evaluate expressions",
            json!({"type": "object"}),
        );
        let def = OpenAiToolDef::from_schema(&schema);
        assert_eq!(
            serde_json::to_value(&def).unwrap(),
            json!({
                "type": "function",
                "function": {
                    "name": "calculator",
                    "description": "Evaluate expressions",
                    "parameters": {"type": "object"}
                }
            })
        );
    }

    #[test]
    fn omits_empty_tools_in_request() {
        let request = OpenAiChatRequest {
            model: "m".into(),
            messages: vec![OpenAiMessage::from_message(&Message::user("hi"))],
            tools: vec![],
            stream: None,
            stream_options: None,
            temperature: None,
            max_tokens: None,
            response_format: None,
            extra: BTreeMap::new(),
        };
        assert_eq!(
            serde_json::to_value(&request).unwrap(),
            json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]})
        );
    }

    #[test]
    fn serializes_structured_output_as_response_format() {
        // Top-level object with required covering all properties → strict
        // mode triggers: additionalProperties: false is added and strict:
        // true is sent.
        let schema = json!({
            "type": "object",
            "properties": { "city": { "type": "string" } },
            "required": ["city"],
        });
        let options = ModelOptions {
            structured: Some(schema.clone()),
            ..Default::default()
        };
        let request = OpenAiChatRequest {
            model: "m".into(),
            messages: vec![OpenAiMessage::from_message(&Message::user("hi"))],
            tools: vec![],
            stream: None,
            stream_options: None,
            temperature: None,
            max_tokens: None,
            response_format: options
                .structured
                .as_ref()
                .map(OpenAiResponseFormat::from_schema),
            extra: BTreeMap::new(),
        };
        let mut expected_schema = schema.clone();
        expected_schema["additionalProperties"] = json!(false);
        assert_eq!(
            serde_json::to_value(&request).unwrap(),
            json!({
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
                "response_format": {
                    "type": "json_schema",
                    "strict": true,
                    "json_schema": { "name": "output", "schema": expected_schema }
                }
            })
        );
    }

    #[test]
    fn strict_mode_skipped_when_required_incomplete() {
        // Optional properties exist (required does not cover all) → the
        // strict-mode preconditions are not met: send non-strict
        // (best-effort), with the schema passed through unchanged.
        let schema = json!({
            "type": "object",
            "properties": {
                "city": { "type": "string" },
                "country": { "type": "string" },
            },
            "required": ["city"],
        });
        let request = OpenAiChatRequest {
            model: "m".into(),
            messages: vec![OpenAiMessage::from_message(&Message::user("hi"))],
            tools: vec![],
            stream: None,
            stream_options: None,
            temperature: None,
            max_tokens: None,
            response_format: Some(OpenAiResponseFormat::from_schema(&schema)),
            extra: BTreeMap::new(),
        };
        assert_eq!(
            serde_json::to_value(&request).unwrap(),
            json!({
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": { "name": "output", "schema": schema }
                }
            })
        );
    }

    #[test]
    fn json_object_mode_omits_schema() {
        // The degraded shape: constrains only "is valid JSON", without schema
        // / strict.
        let wire = OpenAiResponseFormat::json_object();
        assert_eq!(
            serde_json::to_value(&wire).unwrap(),
            json!({ "type": "json_object" })
        );
    }

    #[test]
    fn response_format_mode_gating() {
        // Transport-mode gating: Off sends nothing; JsonObject sends
        // json_object; Native sends json_schema (default); no schema means
        // nothing is ever sent.
        let schema = json!({ "type": "object" });
        let provider = OpenAiProvider::new("http://x", "k", "m");
        assert!(provider.wire_response_format(None).is_none());
        assert!(matches!(
            provider.wire_response_format(Some(&schema)),
            Some(OpenAiResponseFormat {
                kind: "json_schema",
                ..
            })
        ));

        let off = OpenAiProvider::new("http://x", "k", "m")
            .with_structured_output_mode(StructuredOutputMode::Off);
        assert!(off.wire_response_format(Some(&schema)).is_none());

        let json_object = OpenAiProvider::new("http://x", "k", "m")
            .with_structured_output_mode(StructuredOutputMode::JsonObject);
        assert!(matches!(
            json_object.wire_response_format(Some(&schema)),
            Some(OpenAiResponseFormat {
                kind: "json_object",
                ..
            })
        ));
    }

    #[test]
    fn serializes_model_options_in_request() {
        let request = OpenAiChatRequest {
            model: "m".into(),
            messages: vec![OpenAiMessage::from_message(&Message::user("hi"))],
            tools: vec![],
            stream: None,
            stream_options: None,
            temperature: Some(0.5), // exactly representable in f32, avoiding precision differences
            max_tokens: Some(128),
            response_format: None,
            extra: BTreeMap::new(),
        };
        assert_eq!(
            serde_json::to_value(&request).unwrap(),
            json!({
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
                "temperature": 0.5,
                "max_tokens": 128
            })
        );
    }

    fn test_provider() -> OpenAiProvider {
        OpenAiProvider::new("https://api.example.com", "sk-test", "m")
    }

    fn wire_json(options: ModelOptions) -> String {
        let request = ChatRequest {
            messages: vec![Message::user("hi")],
            tools: vec![],
            options,
        };
        serde_json::to_string(&test_provider().wire_request(&request, false)).unwrap()
    }

    #[test]
    fn passes_through_extra_options() {
        // Vendor-specific parameters pass through extra verbatim, no
        // framework update needed.
        let mut options = ModelOptions::default();
        options.extra.insert("top_p".into(), serde_json::json!(0.9));
        options.extra.insert(
            "response_format".into(),
            serde_json::json!({"type": "json_object"}),
        );

        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&wire_json(options)).unwrap(),
            json!({
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
                "top_p": 0.9,
                "response_format": {"type": "json_object"}
            })
        );
    }

    /// An explicitly written wire parameter wins over the typed field, and is
    /// sent **once**: the typed field is suppressed rather than merged, since
    /// serializing both would write the JSON key twice.
    #[test]
    fn explicit_extra_overrides_managed_parameters() {
        let mut options = ModelOptions {
            temperature: Some(0.5),
            max_tokens: Some(64),
            structured: Some(json!({"type": "object"})),
            ..Default::default()
        };
        options
            .extra
            .insert("temperature".into(), serde_json::json!(1.0));
        options
            .extra
            .insert("max_tokens".into(), serde_json::json!(256));
        options
            .extra
            .insert("response_format".into(), json!({"type": "json_object"}));

        let wire = wire_json(options);
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&wire).unwrap(),
            json!({
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
                "temperature": 1.0,
                "max_tokens": 256,
                "response_format": {"type": "json_object"}
            })
        );
        for key in ["temperature", "max_tokens", "response_format"] {
            assert_eq!(
                wire.matches(&format!("\"{key}\"")).count(),
                1,
                "{key} must appear exactly once: {wire}"
            );
        }
    }

    /// The request envelope is not a parameter: extra entries naming envelope
    /// fields are ignored, because they would replace the conversation the
    /// framework is driving instead of tuning it.
    #[test]
    fn extra_entries_naming_envelope_fields_are_ignored() {
        let mut options = ModelOptions::default();
        options
            .extra
            .insert("model".into(), serde_json::json!("other-model"));
        options
            .extra
            .insert("messages".into(), serde_json::json!([]));
        options
            .extra
            .insert("stream".into(), serde_json::json!(true));
        options.extra.insert("tools".into(), serde_json::json!([]));
        options
            .extra
            .insert("stream_options".into(), serde_json::json!({}));

        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&wire_json(options)).unwrap(),
            json!({
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}]
            })
        );
    }

    #[test]
    fn parses_chat_response() {
        let body = r#"{"id":"chatcmpl-1","object":"chat.completion","created":1,"model":"gpt-4o-mini","choices":[{"index":0,"message":{"role":"assistant","content":"hi!"},"finish_reason":"stop"}],"usage":{"prompt_tokens":5,"completion_tokens":3,"total_tokens":8}}"#;
        let response = parse_response(body).unwrap();
        assert_eq!(response.message, Message::assistant("hi!"));
        assert_eq!(response.finish_reason, FinishReason::Stop);
        assert_eq!(response.usage, Some(Usage::new(5, 3)));
    }

    #[test]
    fn parses_prompt_cache_breakdown() {
        // OpenAI / DeepSeek shape: usage.prompt_tokens_details.cached_tokens.
        let body = r#"{"choices":[{"message":{"role":"assistant","content":"hi!"},"finish_reason":"stop"}],"usage":{"prompt_tokens":5,"completion_tokens":3,"total_tokens":8,"prompt_tokens_details":{"cached_tokens":4}}}"#;
        let response = parse_response(body).unwrap();
        assert_eq!(response.usage, Some(Usage::new(5, 3).with_cached_tokens(4)));
    }

    #[test]
    fn parses_deepseek_flat_cache_hit_tokens() {
        // Endpoints that only send DeepSeek's flat pair: the hit count is
        // taken from the fallback field.
        let body = r#"{"choices":[{"message":{"role":"assistant","content":"hi!"},"finish_reason":"stop"}],"usage":{"prompt_tokens":5,"completion_tokens":3,"total_tokens":8,"prompt_cache_hit_tokens":4,"prompt_cache_miss_tokens":1}}"#;
        let response = parse_response(body).unwrap();
        assert_eq!(response.usage, Some(Usage::new(5, 3).with_cached_tokens(4)));
    }

    #[test]
    fn reported_cache_breakdown_takes_precedence_over_flat_fallback() {
        // DeepSeek sends both; they agree, but the nested breakdown is the
        // documented one and wins by construction.
        let body = r#"{"choices":[{"message":{"role":"assistant","content":"hi!"},"finish_reason":"stop"}],"usage":{"prompt_tokens":5,"completion_tokens":3,"total_tokens":8,"prompt_tokens_details":{"cached_tokens":4},"prompt_cache_hit_tokens":9}}"#;
        let response = parse_response(body).unwrap();
        assert_eq!(response.usage, Some(Usage::new(5, 3).with_cached_tokens(4)));
    }

    #[test]
    fn missing_cache_breakdown_stays_unreported() {
        // No cache fields at all: "not reported" (None), not a reported zero.
        let body = r#"{"choices":[{"message":{"role":"assistant","content":"hi!"},"finish_reason":"stop"}],"usage":{"prompt_tokens":5,"completion_tokens":3,"total_tokens":8}}"#;
        let response = parse_response(body).unwrap();
        assert_eq!(response.usage.unwrap().cached_tokens, None);

        // Reported zero is preserved as such.
        let body = r#"{"choices":[{"message":{"role":"assistant","content":"hi!"},"finish_reason":"stop"}],"usage":{"prompt_tokens":5,"completion_tokens":3,"total_tokens":8,"prompt_tokens_details":{"cached_tokens":0}}}"#;
        let response = parse_response(body).unwrap();
        assert_eq!(response.usage.unwrap().cached_tokens, Some(0));
    }

    #[test]
    fn stream_parses_cache_breakdown_in_usage_tail_chunk() {
        // The streamed usage-only trailing chunk uses the same wire shape:
        // the cache count reaches the Done event.
        let mut aggregator = ToolCallAggregator::default();
        let done_line = r#"data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}"#;
        let usage_line = r#"data: {"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":3,"total_tokens":8,"prompt_tokens_details":{"cached_tokens":4}}}"#;

        assert_eq!(
            parse_events(done_line, &mut aggregator),
            vec![StreamEvent::Delta("ok".to_string())]
        );
        assert!(parse_events(usage_line, &mut aggregator).is_empty());
        assert_eq!(
            aggregator.flush_done(),
            vec![Ok(StreamEvent::Done {
                reason: FinishReason::Stop,
                usage: Some(Usage::new(5, 3).with_cached_tokens(4)),
            })]
        );
    }

    #[test]
    fn parses_tool_call_response() {
        let body = r#"{"choices":[{"message":{"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"calculator","arguments":"{\"expression\": \"1+1\"}"}}]},"finish_reason":"tool_calls"}]}"#;
        let response = parse_response(body).unwrap();
        assert_eq!(
            response.message,
            Message::Assistant {
                content: String::new(),
                reasoning: None,
                tool_calls: vec![ToolCall {
                    id: "call_1".into(),
                    name: "calculator".into(),
                    arguments: r#"{"expression": "1+1"}"#.into(),
                }],
            }
        );
        assert_eq!(response.finish_reason, FinishReason::Stop);
    }

    #[test]
    fn parses_text_with_tool_calls() {
        // Text and tool requests in the same turn: merged into one Assistant
        // message, preserving the wire structure.
        let body = r#"{"choices":[{"message":{"role":"assistant","content":"let me compute","tool_calls":[{"id":"call_1","type":"function","function":{"name":"calculator","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}"#;
        let response = parse_response(body).unwrap();
        assert_eq!(
            response.message,
            Message::Assistant {
                content: "let me compute".into(),
                reasoning: None,
                tool_calls: vec![ToolCall {
                    id: "call_1".into(),
                    name: "calculator".into(),
                    arguments: "{}".into(),
                }],
            }
        );
    }

    #[test]
    fn parses_multiple_tool_calls_in_one_message() {
        // Multiple tool requests from the same turn must stay in one
        // Assistant message; they must not be split apart.
        let body = r#"{"choices":[{"message":{"role":"assistant","content":null,"tool_calls":[{"id":"a","type":"function","function":{"name":"calculator","arguments":"{}"}},{"id":"b","type":"function","function":{"name":"calculator","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}"#;
        let response = parse_response(body).unwrap();
        assert_eq!(
            response.message,
            Message::Assistant {
                content: String::new(),
                reasoning: None,
                tool_calls: vec![
                    ToolCall {
                        id: "a".into(),
                        name: "calculator".into(),
                        arguments: "{}".into(),
                    },
                    ToolCall {
                        id: "b".into(),
                        name: "calculator".into(),
                        arguments: "{}".into(),
                    },
                ],
            }
        );
    }

    #[test]
    fn maps_length_finish_reason() {
        let body = r#"{"choices":[{"message":{"role":"assistant","content":""},"finish_reason":"length"}]}"#;
        let response = parse_response(body).unwrap();
        assert_eq!(response.message, Message::assistant(""));
        assert_eq!(response.finish_reason, FinishReason::Length);
    }

    #[test]
    fn maps_content_filter_finish_reason() {
        let body = r#"{"choices":[{"message":{"role":"assistant","content":""},"finish_reason":"content_filter"}]}"#;
        let response = parse_response(body).unwrap();
        assert_eq!(response.finish_reason, FinishReason::ContentFilter);
    }

    #[test]
    fn maps_unknown_finish_reason_to_other() {
        // Vendor-specific reasons are surfaced as raw strings, never silently
        // dropped.
        let body = r#"{"choices":[{"message":{"role":"assistant","content":""},"finish_reason":"safety"}]}"#;
        let response = parse_response(body).unwrap();
        assert_eq!(response.finish_reason, FinishReason::Other("safety".into()));
    }

    #[test]
    fn rejects_empty_choices() {
        let body = r#"{"choices":[]}"#;
        assert!(parse_response(body).is_err());
    }

    #[test]
    fn missing_usage_is_none() {
        // Compatible endpoints that omit usage yield None — "not returned"
        // stays distinguishable from a reported zero (matching the streaming
        // Done semantics).
        let body = r#"{"choices":[{"message":{"role":"assistant","content":"hi"},"finish_reason":"stop"}]}"#;
        let response = parse_response(body).unwrap();
        assert_eq!(response.usage, None);
    }

    #[test]
    fn extracts_error_message() {
        let body = r#"{"error":{"message":"Incorrect API key","type":"invalid_request_error"}}"#;
        assert_eq!(extract_error_message(body), "Incorrect API key");
    }

    #[test]
    fn extract_error_message_sanitizes_html() {
        let body = "<html><body>Bad <b>gateway</b></body></html>";
        let message = extract_error_message(body);
        assert!(!message.contains('<'));
        assert!(message.contains("Bad gateway"));
    }

    #[test]
    fn falls_back_to_raw_body() {
        let body = "not json";
        assert_eq!(extract_error_message(body), "not json");
    }

    /// Test helper: unwraps all parse results so event sequences can be
    /// asserted directly.
    fn parse_events(line: &str, aggregator: &mut ToolCallAggregator) -> Vec<StreamEvent> {
        parse_sse_line(line, aggregator)
            .into_iter()
            .map(|event| event.expect("test input must not produce an error"))
            .collect()
    }

    #[test]
    fn stream_parses_delta() {
        let line = r#"data: {"choices":[{"delta":{"content":"hi"},"finish_reason":null}]}"#;
        assert_eq!(
            parse_events(line, &mut ToolCallAggregator::default()),
            vec![StreamEvent::Delta("hi".to_string())]
        );
    }

    #[test]
    fn stream_parses_finish_reason() {
        let line = r#"data: {"choices":[{"delta":{},"finish_reason":"stop"}]}"#;
        let mut aggregator = ToolCallAggregator::default();
        // The reason is stashed, not emitted immediately (it comes with usage
        // when the stream terminates; see the usage-only chunk test).
        assert!(parse_events(line, &mut aggregator).is_empty());
        assert_eq!(
            aggregator.flush_done(),
            vec![Ok(StreamEvent::Done {
                reason: FinishReason::Stop,
                usage: None,
            })]
        );
    }

    #[test]
    fn stream_maps_length_finish_reason() {
        let line = r#"data: {"choices":[{"delta":{},"finish_reason":"length"}]}"#;
        let mut aggregator = ToolCallAggregator::default();
        assert!(parse_events(line, &mut aggregator).is_empty());
        assert_eq!(
            aggregator.flush_done(),
            vec![Ok(StreamEvent::Done {
                reason: FinishReason::Length,
                usage: None,
            })]
        );
    }

    #[test]
    fn stream_maps_tool_calls_finish_reason() {
        let line = r#"data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}"#;
        let mut aggregator = ToolCallAggregator::default();
        assert!(parse_events(line, &mut aggregator).is_empty());
        assert_eq!(
            aggregator.flush_done(),
            vec![Ok(StreamEvent::Done {
                reason: FinishReason::Stop,
                usage: None,
            })]
        );
    }

    #[test]
    fn stream_parses_usage_only_tail_chunk() {
        // With include_usage on, the stream ends with a usage-only trailing
        // chunk (empty choices): usage is stashed and emitted with the Done
        // on flush.
        let mut aggregator = ToolCallAggregator::default();
        let done_line = r#"data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}"#;
        let usage_line = r#"data: {"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":3,"total_tokens":8}}"#;

        assert_eq!(
            parse_events(done_line, &mut aggregator),
            vec![StreamEvent::Delta("ok".to_string())]
        );
        assert!(parse_events(usage_line, &mut aggregator).is_empty());
        assert_eq!(
            aggregator.flush_done(),
            vec![Ok(StreamEvent::Done {
                reason: FinishReason::Stop,
                usage: Some(Usage::new(5, 3)),
            })]
        );
    }

    #[test]
    fn stream_parses_usage_in_finish_chunk() {
        // Compatible endpoints carry usage in the same chunk as finish_reason:
        // it is stashed the same way and emitted with the Done.
        let line = r#"data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":5,"completion_tokens":3,"total_tokens":8}}"#;
        let mut aggregator = ToolCallAggregator::default();
        assert!(parse_events(line, &mut aggregator).is_empty());
        assert_eq!(
            aggregator.flush_done(),
            vec![Ok(StreamEvent::Done {
                reason: FinishReason::Stop,
                usage: Some(Usage::new(5, 3)),
            })]
        );
    }

    #[test]
    fn stream_skips_irrelevant_lines() {
        let mut aggregator = ToolCallAggregator::default();
        assert!(parse_sse_line("", &mut aggregator).is_empty());
        assert!(parse_sse_line(": keep-alive", &mut aggregator).is_empty());
        assert!(parse_sse_line("event: message", &mut aggregator).is_empty());
        // [DONE] without finish_reason = truncation error (EOF strictness).
        let events = parse_sse_line("data: [DONE]", &mut aggregator);
        assert_eq!(events.len(), 1);
        assert!(matches!(events[0], Err(ProviderError::Protocol { .. })));
        assert!(parse_sse_line(r#"data: {"choices":[]}"#, &mut aggregator).is_empty());
        assert!(
            parse_sse_line(
                r#"data: {"choices":[{"delta":{"role":"assistant"},"finish_reason":null}]}"#,
                &mut aggregator
            )
            .is_empty()
        );
    }

    #[test]
    fn stream_rejects_invalid_json() {
        let line = "data: not-json";
        let events = parse_sse_line(line, &mut ToolCallAggregator::default());
        match events.as_slice() {
            [Err(ProviderError::Decode { message })] => {
                assert_eq!(message, "invalid stream event: not-json")
            }
            _ => panic!("expected single decode error, got {events:?}"),
        }
    }

    #[test]
    fn stream_extracts_provider_error() {
        let line = r#"data: {"error":{"code":"rate_limit_exceeded","type":"rate_limit_error","message":"rate limited"}}"#;
        let events = parse_sse_line(line, &mut ToolCallAggregator::default());
        let err = events.into_iter().next().unwrap().unwrap_err();
        match err {
            ProviderError::StreamError {
                code,
                error_type,
                message,
                message_truncated,
            } => {
                assert_eq!(code.as_deref(), Some("rate_limit_exceeded"));
                assert_eq!(error_type.as_deref(), Some("rate_limit_error"));
                assert_eq!(message, "rate limited");
                assert!(!message_truncated);
            }
            other => panic!("expected StreamError, got {other:?}"),
        }
    }

    #[test]
    fn stream_forwards_reasoning_chunks() {
        // Reasoning fragments are forwarded as they arrive (not deferred to
        // the end of the turn): each line's fragment is emitted immediately.
        let mut aggregator = ToolCallAggregator::default();
        let line1 =
            r#"data: {"choices":[{"delta":{"reasoning_content":"first"},"finish_reason":null}]}"#;
        let line2 = r#"data: {"choices":[{"delta":{"reasoning_content":" multiply"},"finish_reason":null}]}"#;
        let line3 = r#"data: {"choices":[{"delta":{"content":"answer"},"finish_reason":"stop"}]}"#;

        assert_eq!(
            parse_events(line1, &mut aggregator),
            vec![StreamEvent::Reasoning("first".to_string())]
        );
        assert_eq!(
            parse_events(line2, &mut aggregator),
            vec![StreamEvent::Reasoning(" multiply".to_string())]
        );
        assert_eq!(
            parse_events(line3, &mut aggregator),
            vec![StreamEvent::Delta("answer".to_string())]
        );
        assert_eq!(
            aggregator.flush_done(),
            vec![Ok(StreamEvent::Done {
                reason: FinishReason::Stop,
                usage: None,
            })]
        );
    }

    #[test]
    fn stream_reasoning_with_tool_call() {
        // Reasoning fragments arrive before the tool request and are forwarded
        // immediately; the tool call is still emitted whole at the end of the
        // turn, followed by Done.
        let mut aggregator = ToolCallAggregator::default();
        let line1 =
            r#"data: {"choices":[{"delta":{"reasoning_content":"all"},"finish_reason":null}]}"#;
        let line2 =
            r#"data: {"choices":[{"delta":{"reasoning_content":" set"},"finish_reason":null}]}"#;
        let line3 = r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"calculator","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}"#;

        assert_eq!(
            parse_events(line1, &mut aggregator),
            vec![StreamEvent::Reasoning("all".to_string())]
        );
        assert_eq!(
            parse_events(line2, &mut aggregator),
            vec![StreamEvent::Reasoning(" set".to_string())]
        );
        assert_eq!(
            parse_events(line3, &mut aggregator),
            vec![StreamEvent::ToolCall {
                id: "call_1".to_string(),
                name: "calculator".to_string(),
                arguments: "{}".to_string(),
            },]
        );
        assert_eq!(
            aggregator.flush_done(),
            vec![Ok(StreamEvent::Done {
                reason: FinishReason::Stop,
                usage: None,
            })]
        );
    }

    #[test]
    fn stream_aggregates_tool_call_chunks() {
        // The model requests calculator: fragments arrive across three lines;
        // arguments are fragments and id/name only come with the first.
        let mut aggregator = ToolCallAggregator::default();
        let line1 = r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"calculator","arguments":"{\"expression\": \""}}]},"finish_reason":null}]}"#;
        let line2 = r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"1+1"}}]},"finish_reason":null}]}"#;
        let line3 = r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"}"}}]},"finish_reason":"tool_calls"}]}"#;

        assert!(parse_events(line1, &mut aggregator).is_empty());
        assert!(parse_events(line2, &mut aggregator).is_empty());
        assert_eq!(
            parse_events(line3, &mut aggregator),
            vec![StreamEvent::ToolCall {
                id: "call_1".to_string(),
                name: "calculator".to_string(),
                arguments: "{\"expression\": \"1+1\"}".to_string(),
            },]
        );
        assert_eq!(
            aggregator.flush_done(),
            vec![Ok(StreamEvent::Done {
                reason: FinishReason::Stop,
                usage: None,
            })]
        );
    }

    #[test]
    fn stream_handles_multiple_interleaved_tool_calls() {
        // Two tool calls with interleaved fragments: each is concatenated by
        // index and emitted whole in order of first appearance.
        let mut aggregator = ToolCallAggregator::default();
        let line1 = r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"now","arguments":"{}"}},{"index":1,"id":"call_2","function":{"name":"calculator","arguments":"{\"exp"}}]},"finish_reason":null}]}"#;
        let line2 = r#"data: {"choices":[{"delta":{"tool_calls":[{"index":1,"function":{"arguments":"ression\":\"1\"}"}}]},"finish_reason":"tool_calls"}]}"#;

        assert!(parse_events(line1, &mut aggregator).is_empty());
        assert_eq!(
            parse_events(line2, &mut aggregator),
            vec![
                StreamEvent::ToolCall {
                    id: "call_1".to_string(),
                    name: "now".to_string(),
                    arguments: "{}".to_string(),
                },
                StreamEvent::ToolCall {
                    id: "call_2".to_string(),
                    name: "calculator".to_string(),
                    arguments: "{\"expression\":\"1\"}".to_string(),
                },
            ]
        );
        assert_eq!(
            aggregator.flush_done(),
            vec![Ok(StreamEvent::Done {
                reason: FinishReason::Stop,
                usage: None,
            })]
        );
    }

    #[test]
    fn stream_keeps_delta_and_tool_call_order() {
        // Text and tool requests in the same turn: Deltas are emitted as they
        // arrive, tool calls whole at the end of the turn.
        let mut aggregator = ToolCallAggregator::default();
        let line1 =
            r#"data: {"choices":[{"delta":{"content":"let me compute"},"finish_reason":null}]}"#;
        let line2 = r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"calculator","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}"#;

        assert_eq!(
            parse_events(line1, &mut aggregator),
            vec![StreamEvent::Delta("let me compute".to_string())]
        );
        assert_eq!(
            parse_events(line2, &mut aggregator),
            vec![StreamEvent::ToolCall {
                id: "call_1".to_string(),
                name: "calculator".to_string(),
                arguments: "{}".to_string(),
            },]
        );
        assert_eq!(
            aggregator.flush_done(),
            vec![Ok(StreamEvent::Done {
                reason: FinishReason::Stop,
                usage: None,
            })]
        );
    }

    // The idle timeout uses tokio::time::timeout, which needs a tokio runtime
    // (tokio::test).
    #[tokio::test]
    async fn sse_lines_joins_chunks_and_strips_terminators() {
        let stream = sse_lines(
            futures::stream::iter([
                Ok(b"data: a\r".to_vec()),
                Ok(b"\ndata: b\ndata: c".to_vec()),
            ]),
            Duration::from_secs(60),
            Duration::from_secs(60),
        );
        let lines: Vec<_> = stream.map(|line| line.unwrap()).collect().await;
        assert_eq!(
            lines,
            vec![
                "data: a".to_string(),
                "data: b".to_string(),
                "data: c".to_string()
            ]
        );
    }

    #[tokio::test]
    async fn sse_lines_emits_tail_without_newline() {
        let stream = sse_lines(
            futures::stream::iter([Ok(b"data: x".to_vec())]),
            Duration::from_secs(60),
            Duration::from_secs(60),
        );
        let lines: Vec<_> = stream.map(|line| line.unwrap()).collect().await;
        assert_eq!(lines, vec!["data: x".to_string()]);
    }

    #[tokio::test]
    async fn sse_lines_idle_timeout_emits_timeout() {
        // The endpoint stops producing data (pending): a Timeout is produced
        // after the idle duration and the stream terminates.
        // (sse_lines' Unfold is not Unpin, so StreamExt::next needs Box::pin)
        let mut stream = Box::pin(sse_lines(
            futures::stream::pending::<Result<Vec<u8>, reqwest::Error>>(),
            Duration::from_millis(10),
            Duration::from_secs(60),
        ));
        let first = stream.next().await.unwrap();
        assert!(matches!(first, Err(ProviderError::Timeout(_))));
        assert!(stream.next().await.is_none());
    }

    /// Total-duration budget: an active but never-ending stream (constantly
    /// sending keep-alive comment lines) is killed when the deadline hits.
    /// The idle timeout is reset by every chunk and never fires for such
    /// streams — the total deadline is the only fallback.
    /// Lines received before the deadline are produced normally (the deadline
    /// is only checked before network reads; no false kills).
    #[tokio::test]
    async fn sse_lines_total_deadline_kills_keepalive_stream() {
        // An infinite stream of comment lines: always active (idle never
        // fires), only the total deadline can terminate it.
        let mut stream = Box::pin(sse_lines(
            futures::stream::iter(std::iter::repeat_with(|| Ok(b": keep-alive\n".to_vec()))),
            Duration::from_secs(60),
            Duration::from_millis(50),
        ));
        // Before the deadline: lines are produced normally; at the deadline:
        // Err(Timeout) and termination.
        let mut lines = 0usize;
        loop {
            match stream.next().await {
                Some(Ok(_)) => lines += 1,
                Some(Err(ProviderError::Timeout(_))) => break,
                other => panic!("expected line or Timeout, got {other:?}"),
            }
        }
        assert!(lines > 0, "lines must be produced before the deadline");
        assert!(
            stream.next().await.is_none(),
            "stream must terminate after an error"
        );
    }

    /// The total deadline does not false-kill: with a lenient deadline, lines
    /// of an infinite keep-alive stream are produced normally (the deadline
    /// is only checked before network reads; buffered lines are unaffected).
    #[tokio::test]
    async fn sse_lines_keepalive_lines_delivered_within_deadline() {
        let mut stream = Box::pin(sse_lines(
            futures::stream::iter(std::iter::repeat_with(|| Ok(b": keep-alive\n".to_vec()))),
            Duration::from_secs(60),
            Duration::from_secs(60),
        ));
        let first = stream.next().await.unwrap().unwrap();
        assert_eq!(first, ": keep-alive");
    }

    /// Line-buffer over-limit: the stream terminates after
    /// Err(ResponseTooLarge) (nothing more is produced; the buffer is
    /// dropped).
    #[tokio::test]
    async fn sse_lines_over_limit_terminates_stream() {
        let mut stream = Box::pin(sse_lines(
            futures::stream::iter([Ok(vec![b'x'; MAX_SSE_LINE + 1])]),
            Duration::from_secs(60),
            Duration::from_secs(60),
        ));
        let first = stream.next().await.unwrap();
        assert!(matches!(
            first,
            Err(ProviderError::ResponseTooLarge {
                limit_bytes: MAX_SSE_LINE
            })
        ));
        assert!(
            stream.next().await.is_none(),
            "stream must terminate after exceeding the limit"
        );
    }

    /// A bad in-line JSON line: produces Err and drops the stashed Done —
    /// afterwards [DONE] no longer produces an Ok(Done).
    #[test]
    fn bad_line_discards_pending_done() {
        let mut aggregator = ToolCallAggregator::default();
        let finish = r#"data: {"choices":[{"delta":{},"finish_reason":"stop"}]}"#;
        assert!(parse_sse_line(finish, &mut aggregator).is_empty()); // stashes done_reason

        let bad = "data: not-json";
        let events = parse_sse_line(bad, &mut aggregator);
        assert_eq!(events.len(), 1);
        assert!(matches!(events[0], Err(ProviderError::Decode { .. })));

        // After the bad line, [DONE] no longer flushes a Done (the stash was
        // dropped).
        assert!(parse_sse_line("data: [DONE]", &mut aggregator).is_empty());
    }

    /// Tool-call count over-limit: the 65th **new** index errors and drops
    /// the stashed Done;
    /// continuations of existing indices are unaffected by the count limit.
    #[test]
    fn tool_call_count_limit_only_for_new_calls() {
        let mut aggregator = ToolCallAggregator::default();
        for i in 0..MAX_TOOL_CALLS {
            let line = format!(
                r#"data: {{"choices":[{{"delta":{{"tool_calls":[{{"index":{i},"id":"c{i}","function":{{"name":"f","arguments":"{{}}"}}}}]}},"finish_reason":null}}]}}"#
            );
            assert!(
                parse_sse_line(&line, &mut aggregator).is_empty(),
                "tool call {i} must be accepted"
            );
        }
        // The limit is already reached: the 65th new index errors.
        let over = r#"data: {"choices":[{"delta":{"tool_calls":[{"index":64,"id":"c64","function":{"name":"f","arguments":"{}"}}]},"finish_reason":null}]}"#;
        let events = parse_sse_line(over, &mut aggregator);
        assert_eq!(events.len(), 1);
        assert!(matches!(events[0], Err(ProviderError::Protocol { .. })));
        // Continuations of existing indices can still be appended (find comes
        // before the count check).
        let cont = r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"more\":true}"}}]},"finish_reason":null}]}"#;
        assert!(parse_sse_line(cont, &mut aggregator).is_empty());
    }

    /// Aggregated-text over-limit: an arguments first fragment over 1MiB
    /// errors (the first fragment of a new call is also checked against the
    /// limit).
    #[test]
    fn tool_arguments_size_limit() {
        let mut aggregator = ToolCallAggregator::default();
        let huge = "x".repeat(MAX_ACCUMULATED_TEXT + 1);
        let line = format!(
            r#"data: {{"choices":[{{"delta":{{"tool_calls":[{{"index":0,"id":"c0","function":{{"name":"f","arguments":"{huge}"}}}}]}},"finish_reason":null}}]}}"#
        );
        let events = parse_sse_line(&line, &mut aggregator);
        assert_eq!(events.len(), 1);
        assert!(matches!(
            events[0],
            Err(ProviderError::ResponseTooLarge {
                limit_bytes: MAX_ACCUMULATED_TEXT
            })
        ));
    }

    /// Debug-mask verification: api_key never appears in any Debug output
    /// (prevents derive from printing it in plain text).
    #[test]
    fn debug_masks_api_key() {
        let provider = OpenAiProvider::new("https://api.example.com", "sk-super-secret", "model");
        let debug = format!("{provider:?}");
        assert!(
            !debug.contains("sk-super-secret"),
            "Debug leaked api_key: {debug}"
        );
        assert!(
            debug.contains("\"***\""),
            "mask placeholder missing: {debug}"
        );
    }

    /// A continuation appended to an existing index exceeding the text limit
    /// → error (continuations are checked against the cumulative limit too).
    #[test]
    fn tool_arguments_continuation_size_limit() {
        let mut aggregator = ToolCallAggregator::default();
        // The first fragment is near the limit (MAX_ACCUMULATED_TEXT - 1);
        // the continuation overshoots by 2 bytes → over-limit.
        let first = "x".repeat(MAX_ACCUMULATED_TEXT - 1);
        let line1 = format!(
            r#"data: {{"choices":[{{"delta":{{"tool_calls":[{{"index":0,"id":"c0","function":{{"name":"f","arguments":"{first}"}}}}]}},"finish_reason":null}}]}}"#
        );
        assert!(parse_sse_line(&line1, &mut aggregator).is_empty());
        let cont = r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"yy"}}]},"finish_reason":null}]}"#;
        let events = parse_sse_line(cont, &mut aggregator);
        assert_eq!(events.len(), 1);
        assert!(matches!(
            events[0],
            Err(ProviderError::ResponseTooLarge {
                limit_bytes: MAX_ACCUMULATED_TEXT
            })
        ));
    }

    /// The errored latch: after an in-line error the endpoint resends
    /// finish_reason + [DONE] — no Ok(Done) is produced.
    #[test]
    fn errored_latch_blocks_resurrected_done() {
        let mut aggregator = ToolCallAggregator::default();
        // Bad line: set the latch.
        let events = parse_sse_line("data: not-json", &mut aggregator);
        assert_eq!(events.len(), 1);
        assert!(matches!(events[0], Err(ProviderError::Decode { .. })));
        // A malicious endpoint resends finish_reason: set_done_reason is a
        // no-op.
        let finish = r#"data: {"choices":[{"delta":{},"finish_reason":"stop"}]}"#;
        assert!(parse_sse_line(finish, &mut aggregator).is_empty());
        // [DONE]: flush_done finds nothing; no Done resurrection.
        assert!(parse_sse_line("data: [DONE]", &mut aggregator).is_empty());
    }

    /// EOF-fallback end-to-end: on EOF without [DONE], the stashed Done is
    /// produced (including usage).
    #[tokio::test]
    async fn sse_stream_eof_flushes_pending_done() {
        let aggregator = Arc::new(Mutex::new(ToolCallAggregator::default()));
        let chunks = futures::stream::iter([
            Ok(b"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n".to_vec()),
            Ok(b"data: {\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":2,\"total_tokens\":3}}\n".to_vec()),
        ]);
        let mut stream = Box::pin(sse_stream(
            chunks,
            Duration::from_secs(60),
            Duration::from_secs(60),
            aggregator,
        ));
        let events: Vec<_> = stream.by_ref().map(|e| e.unwrap()).collect().await;
        assert_eq!(
            events,
            vec![StreamEvent::Done {
                reason: FinishReason::Stop,
                usage: Some(Usage::new(1, 2)),
            }]
        );
    }

    /// The normal [DONE] path (sse_stream): finish_reason → [DONE] produces
    /// the Done and the stream ends.
    #[tokio::test]
    async fn sse_stream_done_marker_flushes() {
        let aggregator = Arc::new(Mutex::new(ToolCallAggregator::default()));
        let chunks = futures::stream::iter([
            Ok(b"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n".to_vec()),
            Ok(b"data: [DONE]\n".to_vec()),
        ]);
        let mut stream = Box::pin(sse_stream(
            chunks,
            Duration::from_secs(60),
            Duration::from_secs(60),
            aggregator,
        ));
        let events: Vec<_> = stream.by_ref().map(|e| e.unwrap()).collect().await;
        assert_eq!(
            events,
            vec![StreamEvent::Done {
                reason: FinishReason::Stop,
                usage: None
            }]
        );
    }

    /// No Done after an error, end-to-end: finish_reason → bad-line Err →
    /// [DONE]: only the Err is produced, no Done.
    #[tokio::test]
    async fn sse_stream_error_then_no_done() {
        let aggregator = Arc::new(Mutex::new(ToolCallAggregator::default()));
        let chunks = futures::stream::iter([
            Ok(b"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}".to_vec()),
            Ok(b"data: not-json".to_vec()),
            Ok(b"data: [DONE]".to_vec()),
        ]);
        let mut stream = Box::pin(sse_stream(
            chunks,
            Duration::from_secs(60),
            Duration::from_secs(60),
            aggregator,
        ));
        let events: Vec<Result<StreamEvent, ProviderError>> = stream.by_ref().collect().await;
        assert_eq!(events.len(), 1);
        assert!(matches!(events[0], Err(ProviderError::Decode { .. })));
    }

    /// Serves exactly one HTTP request on a local port and writes `response`
    /// back; the handle resolves to the raw request text (headers + body) once
    /// it has fully arrived — tests assert the wire shape from the outside
    /// instead of trusting the provider's own view of it.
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
                let request = String::from_utf8_lossy(&bytes).to_string();
                let content_length = request
                    .lines()
                    .find_map(|line| {
                        line.to_ascii_lowercase()
                            .strip_prefix("content-length:")
                            .and_then(|value| value.trim().parse::<usize>().ok())
                    })
                    .unwrap_or(0);
                if bytes.len() >= headers_end + content_length {
                    break;
                }
            }
            socket.write_all(response.as_bytes()).await.unwrap();
            String::from_utf8_lossy(&bytes).to_string()
        });
        (addr, server)
    }

    /// A one-turn SSE response: one content delta, the finish marker and the
    /// `[DONE]` terminator.
    fn sse_response(content: &str) -> String {
        let body = format!(
            "data: {{\"choices\":[{{\"delta\":{{\"content\":\"{content}\"}}}}]}}\n\n\
             data: {{\"choices\":[{{\"delta\":{{}},\"finish_reason\":\"stop\"}}]}}\n\n\
             data: [DONE]\n\n"
        );
        format!(
            "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\n\r\n{}",
            body.len(),
            body
        )
    }

    /// HTTP integration: a minimal local TcpListener server verifies the wire
    /// request (method / path / auth header / body) and response parsing.
    #[tokio::test]
    async fn chat_over_real_http_wire() {
        // With stream None, serialization omits it (non-streaming). Replay a
        // minimal OpenAI response.
        let body = r#"{"choices":[{"message":{"role":"assistant","content":"hi","reasoning_content":null,"tool_calls":null},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":2,"total_tokens":3}}"#;
        let response = format!(
            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        let (addr, server) = one_shot_server(response).await;

        let provider = OpenAiProvider::new(format!("http://{addr}"), "sk-test", "deepseek-chat");
        let resp = provider
            .chat(ChatRequest {
                messages: vec![crate::message::Message::user("hi")],
                tools: vec![],
                options: Default::default(),
            })
            .await
            .unwrap();
        assert_eq!(resp.message, crate::message::Message::assistant("hi"));
        assert_eq!(resp.usage, Some(Usage::new(1, 2)));

        // Assert the wire shape item by item.
        let req = server.await.unwrap();
        assert!(
            req.starts_with("POST /chat/completions HTTP/1.1"),
            "method/path: {req}"
        );
        assert!(
            req.to_lowercase().contains("authorization: bearer sk-test"),
            "auth header: {req}"
        );
        assert!(
            req.contains(r#""model":"deepseek-chat""#),
            "body model: {req}"
        );
    }

    /// Headers from [`ModelOptions::headers`] reach the wire — on the
    /// streaming path too: vendor headers alongside the framework's auth, an
    /// explicit `Authorization` replacing it (the api key must not be appended
    /// as a second one), and framework-owned framing headers ignored.
    #[tokio::test]
    async fn custom_headers_reach_the_wire() {
        let (addr, server) = one_shot_server(sse_response("hi")).await;

        let provider = OpenAiProvider::new(format!("http://{addr}"), "sk-test", "deepseek-chat");
        let mut options = ModelOptions::default();
        options
            .headers
            .insert("x-trace-id".into(), "abc-123".into());
        options.headers.insert("api-key".into(), "secret".into());
        options
            .headers
            .insert("Authorization".into(), "Token custom".into());
        options
            .headers
            .insert("Content-Length".into(), "9999".into());

        let mut stream = provider
            .stream_chat(ChatRequest {
                messages: vec![crate::message::Message::user("hi")],
                tools: vec![],
                options,
            })
            .await
            .unwrap();
        let mut text = String::new();
        while let Some(event) = stream.next().await {
            match event.unwrap() {
                StreamEvent::Delta(delta) => text.push_str(&delta),
                StreamEvent::Done { .. } => break,
                other => panic!("unexpected stream event: {other:?}"),
            }
        }
        assert_eq!(text, "hi");

        let req = server.await.unwrap();
        let lower = req.to_lowercase();
        assert!(
            lower.contains("x-trace-id: abc-123"),
            "vendor header: {req}"
        );
        assert!(
            lower.contains("api-key: secret"),
            "vendor auth header: {req}"
        );
        // The explicit Authorization wins over the api key, and it is the only
        // one on the request.
        assert!(
            lower.contains("authorization: token custom"),
            "caller auth: {req}"
        );
        assert!(
            !lower.contains("bearer sk-test"),
            "api key must not be appended: {req}"
        );
        assert_eq!(
            lower.matches("authorization:").count(),
            1,
            "exactly one Authorization: {req}"
        );
        // The framework-owned Content-Length in the options is ignored: the
        // header on the wire describes the body actually sent.
        let content_length = lower
            .lines()
            .find_map(|line| line.strip_prefix("content-length:"))
            .and_then(|value| value.trim().parse::<usize>().ok())
            .unwrap();
        let body = req.split("\r\n\r\n").nth(1).unwrap_or_default();
        assert_eq!(content_length, body.len(), "framing intact: {req}");
        assert!(body.contains(r#""stream":true"#), "streaming body: {req}");
    }

    /// An unusable header fails the request as a protocol error **before**
    /// anything is sent: the provider points at a closed port, so a request
    /// that got as far as connecting would be classified as Network instead.
    #[tokio::test]
    async fn invalid_header_fails_before_sending() {
        let provider = OpenAiProvider::new("http://127.0.0.1:1", "sk-test", "m");
        for (name, value) in [
            ("bad header", "value"),
            ("x-injected", "value\r\nx-evil: 1"),
        ] {
            let mut options = ModelOptions::default();
            options.headers.insert(name.into(), value.into());
            let err = provider
                .chat(ChatRequest {
                    messages: vec![crate::message::Message::user("hi")],
                    tools: vec![],
                    options,
                })
                .await
                .unwrap_err();

            assert!(
                matches!(&err, ProviderError::Protocol { message } if message.contains(name)),
                "expected a protocol error naming {name:?}, got: {err:?}"
            );
        }
    }

    /// Framework-owned framing headers are dropped from the options, while a
    /// caller `Content-Type` is kept (the JSON body is unaffected).
    #[test]
    fn wire_headers_filter_framing_and_keep_content_type() {
        let mut options = ModelOptions::default();
        for name in [
            "content-length",
            "Transfer-Encoding",
            "connection",
            "Host",
            "upgrade",
        ] {
            options.headers.insert(name.into(), "x".into());
        }
        options.headers.insert(
            "Content-Type".into(),
            "application/json; charset=utf-8".into(),
        );

        let headers = wire_headers(&options).unwrap();

        assert_eq!(headers.len(), 1);
        assert_eq!(
            headers.get(reqwest::header::CONTENT_TYPE).unwrap(),
            "application/json; charset=utf-8"
        );
    }

    /// Non-streaming request total timeout: the server accepts the connection
    /// but never responds; after request_timeout elapses, chat returns
    /// ProviderError::Timeout (instead of hanging forever).
    #[tokio::test]
    async fn chat_request_timeout_fires() {
        use tokio::io::AsyncReadExt;
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            // Accept the connection and stall silently, never writing a
            // response.
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 8192];
            let _ = socket.read(&mut buf).await;
            std::future::pending::<()>().await;
        });

        let provider = OpenAiProvider::new(format!("http://{addr}"), "sk-test", "m")
            .with_request_timeout(Duration::from_millis(100));
        let err = provider
            .chat(ChatRequest {
                messages: vec![crate::message::Message::user("hi")],
                tools: vec![],
                options: Default::default(),
            })
            .await
            .unwrap_err();
        assert!(matches!(err, ProviderError::Timeout(TimeoutStage::Request)));
        server.abort();
    }

    /// Connect timeout: connecting to a TEST-NET black-hole address
    /// (192.0.2.0/24, guaranteed unreachable by RFC 5737); after
    /// connect_timeout elapses, chat returns ProviderError::Timeout.
    #[tokio::test]
    async fn chat_connect_timeout_fires() {
        let provider = OpenAiProvider::new("http://192.0.2.1/mcp", "sk-test", "m")
            .with_connect_timeout(Duration::from_millis(200));
        let err = provider
            .chat(ChatRequest {
                messages: vec![crate::message::Message::user("hi")],
                tools: vec![],
                options: Default::default(),
            })
            .await
            .unwrap_err();
        // A black-hole address may fail fast with "unreachable" (Network) or
        // wait until the timeout (Timeout): both are correct classifications
        // of a connection failure, and the test pins down "connection fails".
        assert!(
            matches!(&err, ProviderError::Timeout(_) | ProviderError::Network(_)),
            "connection failure should classify as Timeout or Network, got: {err:?}"
        );
    }

    /// EOF strictness: an empty stream (0 events) → Err("stream ended without
    /// finish_reason"), never silently treated as success.
    #[tokio::test]
    async fn sse_stream_empty_stream_is_error() {
        let aggregator = Arc::new(Mutex::new(ToolCallAggregator::default()));
        let mut stream = Box::pin(sse_stream(
            futures::stream::iter([Ok(b"\n".to_vec())]),
            Duration::from_secs(60),
            Duration::from_secs(60),
            aggregator,
        ));
        let events: Vec<Result<StreamEvent, ProviderError>> = stream.by_ref().collect().await;
        assert_eq!(events.len(), 1);
        assert!(matches!(
            events[0],
            Err(ProviderError::Protocol { ref message }) if message.contains("without finish_reason")
        ));
    }

    /// Data after [DONE] is dead: Delta lines arriving after the marker are
    /// dropped, and Done stays the last success event on the stream.
    #[tokio::test]
    async fn sse_stream_drops_data_after_done_marker() {
        let aggregator = Arc::new(Mutex::new(ToolCallAggregator::default()));
        let chunks = futures::stream::iter([
            Ok(b"data: {\"choices\":[{\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n".to_vec()),
            Ok(b"data: [DONE]\n".to_vec()),
            // Malicious / abnormal data after [DONE]: must be dropped.
            Ok(b"data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\n".to_vec()),
        ]);
        let mut stream = Box::pin(sse_stream(
            chunks,
            Duration::from_secs(60),
            Duration::from_secs(60),
            aggregator,
        ));
        let events: Vec<_> = stream.by_ref().map(|e| e.unwrap()).collect().await;
        assert_eq!(
            events,
            vec![
                StreamEvent::Delta("ok".into()),
                StreamEvent::Done {
                    reason: FinishReason::Stop,
                    usage: None
                },
            ]
        );
    }

    /// After a network drop: the stream terminates after the Err item, and
    /// buffered leftovers are no longer produced as Ok.
    #[tokio::test]
    async fn network_error_terminates_and_drops_buffered_tail() {
        // reqwest::Error has no public constructor; get a real Builder error
        // by building with an invalid URL.
        let conn_err = reqwest::Client::new()
            .get("http://[::1")
            .build()
            .expect_err("invalid URL must fail to build");
        let mut stream = Box::pin(sse_lines(
            futures::stream::iter([Ok(b"data: partial".to_vec()), Err(conn_err)]),
            Duration::from_secs(60),
            Duration::from_secs(60),
        ));
        let first = stream.next().await.unwrap();
        assert!(matches!(first, Err(ProviderError::Network(_))));
        // Terminates after Err: the partial buffered line is not produced;
        // the stream ends.
        assert!(stream.next().await.is_none());
    }

    // —— custom named SSE events ——

    fn custom_names(names: &[&str]) -> Arc<BTreeSet<String>> {
        Arc::new(names.iter().map(|name| (*name).to_string()).collect())
    }

    fn fixed_chunks(bytes: &[u8], size: usize) -> Vec<Vec<u8>> {
        bytes.chunks(size).map(|chunk| chunk.to_vec()).collect()
    }

    fn one_byte_chunks(bytes: &[u8]) -> Vec<Vec<u8>> {
        bytes.iter().map(|byte| vec![*byte]).collect()
    }

    async fn custom_events_from_chunks(
        chunks: Vec<Vec<u8>>,
        names: &[&str],
    ) -> Vec<Result<StreamEvent, ProviderError>> {
        let aggregator = Arc::new(Mutex::new(ToolCallAggregator::default()));
        let stream = sse_stream_with_custom(
            futures::stream::iter(chunks.into_iter().map(Ok::<Vec<u8>, reqwest::Error>)),
            Duration::from_secs(60),
            Duration::from_secs(60),
            aggregator,
            custom_names(names),
        );
        Box::pin(stream).collect().await
    }

    async fn custom_events(input: &str, names: &[&str]) -> Vec<Result<StreamEvent, ProviderError>> {
        custom_events_from_chunks(vec![input.as_bytes().to_vec()], names).await
    }

    fn ok_events(events: Vec<Result<StreamEvent, ProviderError>>) -> Vec<StreamEvent> {
        events
            .into_iter()
            .map(|event| event.expect("test stream must not produce an error"))
            .collect()
    }

    fn waiting() -> StreamEvent {
        StreamEvent::Custom {
            event: "zephyr.queue".into(),
            data: json!({"status": "waiting", "position": 2}),
        }
    }

    fn running() -> StreamEvent {
        StreamEvent::Custom {
            event: "zephyr.queue".into(),
            data: json!({"status": "running"}),
        }
    }

    /// The full acceptance sample: duplicate progress is delivered twice,
    /// exactly one Done carries the trailing usage, and content is only `OK`.
    #[tokio::test]
    async fn custom_sse_acceptance_sample_is_delivered_in_order() {
        let input = concat!(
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

        let events = ok_events(custom_events(input, &["zephyr.queue"]).await);
        assert_eq!(
            events,
            vec![
                waiting(),
                waiting(),
                running(),
                StreamEvent::Delta("OK".into()),
                StreamEvent::Done {
                    reason: FinishReason::Stop,
                    usage: Some(Usage::new(10, 1)),
                },
            ]
        );
        let usage = match events.last().unwrap() {
            StreamEvent::Done { usage, .. } => usage.unwrap(),
            other => panic!("expected Done, got {other:?}"),
        };
        assert_eq!(usage.total_tokens, 11);
        let text: String = events
            .iter()
            .filter_map(|event| match event {
                StreamEvent::Delta(delta) => Some(delta.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(text, "OK");
        assert_eq!(
            events
                .iter()
                .filter(|event| matches!(event, StreamEvent::Done { .. }))
                .count(),
            1
        );
    }

    /// LF / CRLF / CR, a leading BOM, UTF-8 (Chinese) and every line
    /// terminator may be split arbitrarily across network chunks.
    #[tokio::test]
    async fn custom_sse_framing_survives_byte_by_byte_chunks() {
        let input = "\u{feff}event: zephyr.queue\r\n\
data: {\"status\":\"等待中\",\"position\":2}\r\n\
\r\n\
event: zephyr.queue\r\
data: {\"status\":\"running\"}\r\
\r\
data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"OK\"}}]}\n\
\n\
data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\
\n\
data: {\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":1,\"total_tokens\":11}}\n\
\n\
data: [DONE]\n\
\n";
        let bytes = input.as_bytes();
        let expected = vec![
            StreamEvent::Custom {
                event: "zephyr.queue".into(),
                data: json!({"status": "等待中", "position": 2}),
            },
            running(),
            StreamEvent::Delta("OK".into()),
            StreamEvent::Done {
                reason: FinishReason::Stop,
                usage: Some(Usage::new(10, 1)),
            },
        ];
        for chunks in [
            vec![bytes.to_vec()],
            one_byte_chunks(bytes),
            fixed_chunks(bytes, 3),
            fixed_chunks(bytes, 7),
        ] {
            assert_eq!(
                ok_events(custom_events_from_chunks(chunks, &["zephyr.queue"]).await),
                expected
            );
        }
    }

    /// Comments, `id`, `retry`, unknown fields and empty events are inert;
    /// field order is free and the last `event:` wins; multiple `data:` lines
    /// are joined with `\n` and parsed once; exactly one leading space is
    /// removed; the event name is reset after every blank line.
    #[tokio::test]
    async fn custom_sse_fields_comments_multiline_and_name_reset() {
        let input = concat!(
            ": keep-alive\n",
            "id: 7\n",
            "retry: 1000\n",
            "foo: bar\n",
            "event: old.name\n",
            "event: zephyr.queue\n",
            "data: {\"status\":\"waiting\",\n",
            ": a comment inside the event does not reset its data\n",
            "data: \"position\":2}\n",
            "\n",
            ": another comment\n",
            "\n",
            "event: zephyr.queue\n",
            "data:  \" x\"\n",
            "\n",
            "data: {\"reordered\":true}\n",
            "event: zephyr.queue\n",
            "\n",
            "event: empty.only\n",
            "\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"OK\"},\"finish_reason\":\"stop\"}]}\n",
            "\n",
            "data: [DONE]\n",
            "\n",
        );

        assert_eq!(
            ok_events(custom_events(input, &["zephyr.queue", "empty.only"]).await),
            vec![
                waiting(),
                StreamEvent::Custom {
                    event: "zephyr.queue".into(),
                    data: json!(" x"),
                },
                StreamEvent::Custom {
                    event: "zephyr.queue".into(),
                    data: json!({"reordered": true}),
                },
                StreamEvent::Delta("OK".into()),
                StreamEvent::Done {
                    reason: FinishReason::Stop,
                    usage: None,
                },
            ]
        );
    }

    /// The whitelist is exact and case-sensitive, accepts multiple names, and
    /// an empty list delivers no custom events (the sample's frames still go
    /// through ordinary parsing: the custom payloads have no choices and do
    /// not leak).
    #[tokio::test]
    async fn custom_sse_whitelist_is_exact_case_sensitive_and_multi_name() {
        let input = concat!(
            "event: zephyr.queue\n",
            "data: {\"status\":\"waiting\"}\n",
            "\n",
            "event: other.event\n",
            "data: {\"status\":\"other\"}\n",
            "\n",
            "event: Zephyr.Queue\n",
            "data: {\"status\":\"case\"}\n",
            "\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"OK\"},\"finish_reason\":\"stop\"}]}\n",
            "\n",
            "data: [DONE]\n",
            "\n",
        );

        let expected_tail = vec![
            StreamEvent::Delta("OK".into()),
            StreamEvent::Done {
                reason: FinishReason::Stop,
                usage: None,
            },
        ];
        let empty = ok_events(custom_events(input, &[]).await);
        assert_eq!(empty, expected_tail);

        let case_mismatch = ok_events(custom_events(input, &["ZEPHYR.QUEUE"]).await);
        assert_eq!(case_mismatch, expected_tail);

        let both = ok_events(custom_events(input, &["zephyr.queue", "other.event"]).await);
        assert_eq!(
            both,
            vec![
                StreamEvent::Custom {
                    event: "zephyr.queue".into(),
                    data: json!({"status": "waiting"}),
                },
                StreamEvent::Custom {
                    event: "other.event".into(),
                    data: json!({"status": "other"}),
                },
                StreamEvent::Delta("OK".into()),
                StreamEvent::Done {
                    reason: FinishReason::Stop,
                    usage: None,
                },
            ]
        );
    }

    /// Unlisted named events never reach the ordinary parser: fake content
    /// and `[DONE]` inside them are ignored as a whole, and the real frames
    /// after them still deliver normally.
    #[tokio::test]
    async fn custom_sse_unknown_event_does_not_leak_or_terminate() {
        let input = concat!(
            "event: unlisted\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"LEAK\"},\"finish_reason\":\"stop\"}]}\n",
            "\n",
            "event: unlisted\n",
            "data: [DONE]\n",
            "\n",
            "event: unlisted\n",
            "data: not-json and must never reach the OpenAI parser\n",
            "\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"OK\"}}]}\n",
            "\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n",
            "\n",
            "data: [DONE]\n",
            "\n",
        );

        assert_eq!(
            ok_events(custom_events(input, &["zephyr.queue"]).await),
            vec![
                StreamEvent::Delta("OK".into()),
                StreamEvent::Done {
                    reason: FinishReason::Stop,
                    usage: None,
                },
            ]
        );
    }

    /// A registered event's payload is delivered verbatim even when it has
    /// model-shaped fields; it contributes nothing to the aggregation,
    /// reasoning, usage or terminal state.
    #[tokio::test]
    async fn custom_sse_registered_payload_never_changes_model_aggregation() {
        let input = concat!(
            "event: zephyr.queue\n",
            "data: {\"status\":\"waiting\",\"choices\":[{\"delta\":{\"content\":\"SPOOF\"},\"finish_reason\":\"stop\"}],",
            "\"usage\":{\"prompt_tokens\":999,\"completion_tokens\":999,\"total_tokens\":1998},",
            "\"error\":{\"code\":\"bad\",\"message\":\"boom\"}}\n",
            "\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"OK\"}}]}\n",
            "\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n",
            "\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":1,\"total_tokens\":11}}\n",
            "\n",
            "data: [DONE]\n",
            "\n",
        );
        let events = ok_events(custom_events(input, &["zephyr.queue"]).await);
        assert_eq!(
            events,
            vec![
                StreamEvent::Custom {
                    event: "zephyr.queue".into(),
                    data: json!({
                        "status": "waiting",
                        "choices": [{"delta": {"content": "SPOOF"}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 999, "completion_tokens": 999, "total_tokens": 1998},
                        "error": {"code": "bad", "message": "boom"}
                    }),
                },
                StreamEvent::Delta("OK".into()),
                StreamEvent::Done {
                    reason: FinishReason::Stop,
                    usage: Some(Usage::new(10, 1)),
                },
            ]
        );
    }

    /// An invalid JSON payload in a listed event is a decode error, never a
    /// custom event; the error is generic (no raw payload echoed), the latch
    /// survives the trailing `[DONE]`, and no Done is produced.
    #[tokio::test]
    async fn custom_sse_invalid_json_is_decode_error_without_echo_or_done() {
        let marker = "SECRET_PAYLOAD_MARKER_123";
        let input = format!(
            concat!(
                "event: zephyr.queue\n",
                "data: {{\"status\":\"waiting\"}}\n",
                "\n",
                "event: zephyr.queue\n",
                "data: {marker}\n",
                "\n",
                "data: {{\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"stop\"}}]}}\n",
                "\n",
                "data: [DONE]\n",
                "\n",
            ),
            marker = marker
        );
        let events = custom_events(&input, &["zephyr.queue"]).await;
        assert_eq!(events.len(), 2, "unexpected events: {events:?}");
        assert!(matches!(
            &events[0],
            Ok(StreamEvent::Custom { event, data })
                if event == "zephyr.queue" && data == &json!({"status": "waiting"})
        ));
        match &events[1] {
            Err(ProviderError::Decode { message }) => {
                assert!(!message.contains(marker), "raw payload echoed: {message}");
                assert!(!message.contains("status"), "raw payload echoed: {message}");
            }
            other => panic!("expected Decode error, got {other:?}"),
        }
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, Ok(StreamEvent::Done { .. })))
        );
    }

    /// Progress followed by the ordinary streamed-error chunk keeps the
    /// structured StreamError and its vendor code; no success Done follows.
    #[tokio::test]
    async fn custom_sse_progress_then_ordinary_stream_error() {
        let input = concat!(
            "event: zephyr.queue\n",
            "data: {\"status\":\"waiting\"}\n",
            "\n",
            "data: {\"error\":{\"code\":\"rate_limit_exceeded\",\"type\":\"rate_limit_error\",\"message\":\"rate limited\"}}\n",
            "\n",
            "data: [DONE]\n",
            "\n",
        );
        let events = custom_events(input, &["zephyr.queue"]).await;
        assert_eq!(events.len(), 2, "unexpected events: {events:?}");
        assert!(matches!(&events[0], Ok(StreamEvent::Custom { .. })));
        match &events[1] {
            Err(ProviderError::StreamError {
                code,
                error_type,
                message,
                message_truncated,
            }) => {
                assert_eq!(code.as_deref(), Some("rate_limit_exceeded"));
                assert_eq!(error_type.as_deref(), Some("rate_limit_error"));
                assert_eq!(message, "rate limited");
                assert!(!message_truncated);
            }
            other => panic!("expected StreamError, got {other:?}"),
        }
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, Ok(StreamEvent::Done { .. })))
        );
    }

    /// `message` and `error` keep their protocol meaning even when listed in
    /// the whitelist: `message` is ordinary chat data, `error` is a stream
    /// error; neither is ever delivered as Custom.
    #[tokio::test]
    async fn custom_sse_reserved_names_are_never_custom() {
        let input = concat!(
            "event: message\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"OK\"},\"finish_reason\":\"stop\"}]}\n",
            "\n",
            "event: error\n",
            "data: {\"error\":{\"code\":\"vendor_code\",\"type\":\"vendor_type\",\"message\":\"vendor message\"}}\n",
            "\n",
            "data: [DONE]\n",
            "\n",
        );
        let events = custom_events(input, &["message", "error", "zephyr.queue"]).await;
        assert_eq!(events.len(), 2, "unexpected events: {events:?}");
        assert_eq!(events[0], Ok(StreamEvent::Delta("OK".into())));
        assert!(matches!(
            &events[1],
            Err(ProviderError::StreamError { code: Some(code), error_type: Some(error_type), .. })
                if code == "vendor_code" && error_type == "vendor_type"
        ));
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, Ok(StreamEvent::Custom { .. })))
        );
    }

    /// A named `error` event may also carry the common vendor-named-error
    /// envelope (top-level `message` / `code` / `type`); it becomes a
    /// sanitized StreamError.
    #[tokio::test]
    async fn custom_sse_named_error_event_top_level_shape() {
        let input = concat!(
            "event: error\n",
            "data: {\"code\":\"overloaded\",\"type\":\"server_error\",\"message\":\"<b>bad gateway</b>\"}\n",
            "\n",
            "data: [DONE]\n",
            "\n",
        );
        let events = custom_events(input, &["error"]).await;
        assert_eq!(events.len(), 1, "unexpected events: {events:?}");
        match &events[0] {
            Err(ProviderError::StreamError {
                code,
                error_type,
                message,
                ..
            }) => {
                assert_eq!(code.as_deref(), Some("overloaded"));
                assert_eq!(error_type.as_deref(), Some("server_error"));
                assert_eq!(message, "bad gateway");
            }
            other => panic!("expected StreamError, got {other:?}"),
        }
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, Ok(StreamEvent::Done { .. })))
        );
    }

    /// Only `[DONE]` in a default / `message` frame terminates. Named frames
    /// (whitelisted or reserved `error`) carrying `[DONE]` cannot fake a
    /// successful end; nor can an unlisted named event.
    #[tokio::test]
    async fn custom_sse_named_events_cannot_fake_done() {
        for event_name in ["zephyr.queue", "error"] {
            let input = format!(
                "event: {event_name}\ndata: [DONE]\n\ndata: {{\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"stop\"}}]}}\n\ndata: [DONE]\n\n"
            );
            let events = custom_events(&input, &["zephyr.queue"]).await;
            assert_eq!(
                events.len(),
                1,
                "{event_name}: unexpected events: {events:?}"
            );
            assert!(
                matches!(&events[0], Err(ProviderError::Decode { .. })),
                "{event_name}: expected Decode, got {:?}",
                events[0]
            );
        }

        // Unlisted named `[DONE]` is ignored completely; only progress-like
        // silence remains, so EOF is the usual missing-terminal error.
        let unlisted = "event: unlisted\ndata: [DONE]\n\n";
        let events = custom_events(unlisted, &["zephyr.queue"]).await;
        assert_eq!(events.len(), 1, "unexpected events: {events:?}");
        assert!(matches!(
            &events[0],
            Err(ProviderError::Protocol { message }) if message.contains("without finish_reason")
        ));
    }

    /// EOF before the terminating blank line discards the pending custom
    /// event(s); with only progress the stream fails with the ordinary
    /// missing-finish_reason protocol error.
    #[tokio::test]
    async fn custom_sse_half_frame_eof_is_not_dispatched() {
        let complete_then_half = concat!(
            "event: zephyr.queue\n",
            "data: {\"status\":\"waiting\"}\n",
            "\n",
            "event: zephyr.queue\n",
            "data: {\"status\":\"running\"}\n",
        );
        let events = custom_events(complete_then_half, &["zephyr.queue"]).await;
        assert_eq!(events.len(), 2, "unexpected events: {events:?}");
        assert!(
            matches!(&events[0], Ok(StreamEvent::Custom { data, .. }) if data == &json!({"status":"waiting"}))
        );
        assert!(matches!(
            &events[1],
            Err(ProviderError::Protocol { message }) if message.contains("without finish_reason")
        ));

        // Same with a complete trailing newline but still no blank line.
        let events = custom_events(complete_then_half, &["zephyr.queue"]).await;
        assert_eq!(events.len(), 2);
        assert!(!events.iter().any(|event| {
            matches!(event, Ok(StreamEvent::Custom { data, .. }) if data == &json!({"status":"running"}))
        }));

        // A complete ordinary finish_reason frame followed by an unterminated
        // custom frame: the custom frame is discarded and the ordinary EOF
        // Done fallback still applies.
        let finish_then_half = concat!(
            "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n",
            "\n",
            "event: zephyr.queue\n",
            "data: {\"status\":\"late\"}",
        );
        let events = ok_events(custom_events(finish_then_half, &["zephyr.queue"]).await);
        assert_eq!(
            events,
            vec![StreamEvent::Done {
                reason: FinishReason::Stop,
                usage: None,
            }]
        );
    }

    /// The cumulative event-data limit counts the `\n` joining multiple
    /// `data:` lines; exceeding it is the existing size error and terminates.
    #[tokio::test]
    async fn custom_sse_cumulative_event_limit_counts_joined_newline() {
        // The first line fits the per-line limit exactly; adding the second
        // data line (+ its joining newline) pushes the event over 1 MiB.
        let first = "a".repeat(MAX_SSE_LINE - "data: ".len());
        let input = format!("event: zephyr.queue\ndata: {first}\ndata: bbbbbb\n\n");
        let events = custom_events(&input, &["zephyr.queue"]).await;
        assert_eq!(events.len(), 1, "unexpected events: {events:?}");
        assert!(matches!(
            &events[0],
            Err(ProviderError::ResponseTooLarge { limit_bytes })
                if *limit_bytes == MAX_SSE_EVENT_DATA
        ));
    }

    /// The per-line 1 MiB limit is retained in the enabled framing path.
    #[tokio::test]
    async fn custom_sse_single_line_limit_is_retained() {
        let input = format!("data: {}\n\n", "x".repeat(MAX_SSE_LINE));
        let events = custom_events(&input, &["zephyr.queue"]).await;
        assert_eq!(events.len(), 1, "unexpected events: {events:?}");
        assert!(matches!(
            &events[0],
            Err(ProviderError::ResponseTooLarge { limit_bytes })
                if *limit_bytes == MAX_SSE_LINE
        ));
    }

    /// Reasoning, text, streamed tool-call aggregation, finish_reason,
    /// trailing usage and the prompt-cache breakdown keep their legacy
    /// behavior when the WHATWG framing path is enabled.
    #[tokio::test]
    async fn custom_sse_enabled_path_preserves_reasoning_tools_and_cache_usage() {
        let input = concat!(
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"think\"}}]}\n",
            "\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"let me \"}}]}\n",
            "\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c1\",\"function\":{\"name\":\"f\",\"arguments\":\"{\\\"a\\\":\"}}]}}]}\n",
            "\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"1}\"}}]}}]}\n",
            "\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n",
            "\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":5,\"total_tokens\":15,\"prompt_tokens_details\":{\"cached_tokens\":3}}}\n",
            "\n",
            "data: [DONE]\n",
            "\n",
        );
        let events = ok_events(custom_events(input, &["zephyr.queue"]).await);
        assert_eq!(
            events,
            vec![
                StreamEvent::Reasoning("think".into()),
                StreamEvent::Delta("let me ".into()),
                StreamEvent::ToolCall {
                    id: "c1".into(),
                    name: "f".into(),
                    arguments: "{\"a\":1}".into(),
                },
                StreamEvent::Done {
                    reason: FinishReason::Stop,
                    usage: Some(Usage::new(10, 5).with_cached_tokens(3)),
                },
            ]
        );
    }

    /// The whitelist is receive-side only: the serialized request body is
    /// identical with and without it.
    #[test]
    fn custom_sse_whitelist_does_not_change_request_wire() {
        let request = ChatRequest {
            messages: vec![Message::user("hi")],
            ..Default::default()
        };
        let plain = OpenAiProvider::new("http://127.0.0.1:1", "sk-test", "model");
        let with_events = OpenAiProvider::new("http://127.0.0.1:1", "sk-test", "model")
            .with_custom_sse_events(["zephyr.queue"]);
        assert_eq!(
            serde_json::to_value(plain.wire_request(&request, true)).unwrap(),
            serde_json::to_value(with_events.wire_request(&request, true)).unwrap()
        );
        assert_eq!(
            serde_json::to_value(plain.wire_request(&request, false)).unwrap(),
            serde_json::to_value(with_events.wire_request(&request, false)).unwrap()
        );
        assert!(plain.custom_sse_events.is_empty());
        assert!(
            OpenAiProvider::new("http://127.0.0.1:1", "sk-test", "model")
                .with_custom_sse_events(Vec::<String>::new())
                .custom_sse_events
                .is_empty()
        );
        assert!(with_events.custom_sse_events.contains("zephyr.queue"));
        let owned = OpenAiProvider::new("http://127.0.0.1:1", "sk-test", "model")
            .with_custom_sse_events(vec!["alpha".to_string(), "beta".to_string()]);
        assert!(owned.custom_sse_events.contains("alpha"));
        assert!(owned.custom_sse_events.contains("beta"));
    }

    async fn read_http_request(socket: &mut tokio::net::TcpStream) -> String {
        use tokio::io::AsyncReadExt;

        let mut bytes = Vec::new();
        let mut buf = [0u8; 4096];
        let mut header_end: Option<usize> = None;
        loop {
            let n = socket.read(&mut buf).await.expect("read request");
            assert!(n > 0, "connection closed before a full request arrived");
            bytes.extend_from_slice(&buf[..n]);
            if header_end.is_none() {
                header_end = bytes
                    .windows(4)
                    .position(|window| window == b"\r\n\r\n")
                    .map(|index| index + 4);
            }
            if let Some(end) = header_end {
                let head = String::from_utf8_lossy(&bytes[..end]).to_ascii_lowercase();
                let content_length = head
                    .lines()
                    .find_map(|line| line.strip_prefix("content-length:"))
                    .and_then(|value| value.trim().parse::<usize>().ok())
                    .unwrap_or(0);
                if bytes.len() >= end + content_length {
                    break;
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    fn chunked(part: &str) -> Vec<u8> {
        format!("{:x}\r\n{}\r\n", part.len(), part).into_bytes()
    }

    async fn collect_provider_events(provider: &OpenAiProvider) -> Vec<StreamEvent> {
        let mut stream = provider
            .stream_chat(ChatRequest {
                messages: vec![Message::user("hi")],
                ..Default::default()
            })
            .await
            .unwrap();
        let mut events = Vec::new();
        while let Some(event) = stream.next().await {
            events.push(event.expect("provider stream must succeed"));
        }
        events
    }

    /// The first progress event is readable while the local server still
    /// holds the connection open and has sent no model body at all. The
    /// server waits for that confirmation before sending the rest; the
    /// provider issues exactly one POST.
    #[tokio::test]
    async fn custom_sse_first_progress_arrives_before_rest_with_single_post() {
        use tokio::io::AsyncWriteExt;
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (first_seen_tx, first_seen_rx) = tokio::sync::oneshot::channel::<()>();

        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let request = read_http_request(&mut socket).await;

            socket
                .write_all(
                    b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\nconnection: close\r\n\r\n",
                )
                .await
                .unwrap();
            let first = "event: zephyr.queue\ndata: {\"status\":\"waiting\",\"position\":2}\n\n";
            socket.write_all(&chunked(first)).await.unwrap();
            socket.flush().await.unwrap();

            // No model body, no next frame and no EOF have been sent yet.
            tokio::time::timeout(Duration::from_secs(5), first_seen_rx)
                .await
                .expect("first progress was not delivered before the rest of the body")
                .expect("first-progress signal was dropped");

            let rest = [
                "event: zephyr.queue\ndata: {\"status\":\"waiting\",\"position\":2}\n\n",
                "event: zephyr.queue\ndata: {\"status\":\"running\"}\n\n",
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"OK\"},\"finish_reason\":null}]}\n\n",
                "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
                "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":1,\"total_tokens\":11}}\n\n",
                "data: [DONE]\n\n",
            ];
            for part in rest {
                socket.write_all(&chunked(part)).await.unwrap();
            }
            socket.write_all(b"0\r\n\r\n").await.unwrap();
            socket.shutdown().await.unwrap();

            let extra = tokio::time::timeout(Duration::from_millis(200), listener.accept()).await;
            assert!(extra.is_err(), "a retry / second POST must not be made");
            request
        });

        let provider = OpenAiProvider::new(format!("http://{addr}"), "sk-test", "model")
            .with_custom_sse_events(["zephyr.queue"])
            .with_idle_timeout(Duration::from_secs(2))
            .with_stream_timeout(Duration::from_secs(10));
        let run = RunContext::generated();
        let context = ProviderRequestContext::from_run_context("custom-sse", &run);
        let mut stream = provider
            .stream_chat_with_context(
                ChatRequest {
                    messages: vec![Message::user("hi")],
                    ..Default::default()
                },
                &context,
            )
            .await
            .unwrap();

        let first = tokio::time::timeout(Duration::from_secs(3), stream.next())
            .await
            .expect("first progress must not wait for model body or EOF")
            .expect("stream ended before first progress")
            .expect("first progress errored");
        assert_eq!(first, waiting());
        first_seen_tx.send(()).unwrap();

        let rest = tokio::time::timeout(Duration::from_secs(5), async {
            let mut events = Vec::new();
            while let Some(event) = stream.next().await {
                events.push(event.expect("rest of stream must succeed"));
            }
            events
        })
        .await
        .expect("rest of stream timed out");
        assert_eq!(
            rest,
            vec![
                waiting(),
                running(),
                StreamEvent::Delta("OK".into()),
                StreamEvent::Done {
                    reason: FinishReason::Stop,
                    usage: Some(Usage::new(10, 1)),
                },
            ]
        );

        let request = server.await.unwrap();
        assert!(
            request.starts_with("POST /chat/completions HTTP/1.1"),
            "request: {request}"
        );
        assert!(
            request.contains("\"stream\":true"),
            "stream flag: {request}"
        );
        assert!(
            !request.contains("zephyr.queue"),
            "the receive-side whitelist leaked into the request: {request}"
        );
        assert_eq!(request.matches("POST /chat/completions").count(), 1);
    }

    /// The whitelist is per provider instance: two providers, the same
    /// response, different accepted names.
    #[tokio::test]
    async fn custom_sse_whitelist_is_per_provider_instance() {
        let body = concat!(
            "event: alpha\ndata: {\"n\":1}\n\n",
            "event: beta\ndata: {\"n\":2}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
            "data: [DONE]\n\n",
        );
        let response = format!(
            "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        let done = StreamEvent::Done {
            reason: FinishReason::Stop,
            usage: None,
        };

        let (addr, server) = one_shot_server(response.clone()).await;
        let alpha = OpenAiProvider::new(format!("http://{addr}"), "sk-test", "model")
            .with_custom_sse_events(["alpha"]);
        assert_eq!(
            collect_provider_events(&alpha).await,
            vec![
                StreamEvent::Custom {
                    event: "alpha".into(),
                    data: json!({"n": 1}),
                },
                done.clone(),
            ]
        );
        server.await.unwrap();

        let (addr, server) = one_shot_server(response).await;
        let beta = OpenAiProvider::new(format!("http://{addr}"), "sk-test", "model")
            .with_custom_sse_events(["beta"]);
        assert_eq!(
            collect_provider_events(&beta).await,
            vec![
                StreamEvent::Custom {
                    event: "beta".into(),
                    data: json!({"n": 2}),
                },
                done,
            ]
        );
        server.await.unwrap();
    }

    /// With no whitelist (the default) the legacy line-based rules still
    /// apply: `data:` lines need no blank-line framing and the last line may
    /// omit its trailing newline.
    #[tokio::test]
    async fn custom_sse_disabled_keeps_legacy_line_framing() {
        let body = concat!(
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"OK\"}}]}\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":1,\"total_tokens\":11}}\n",
            "data: [DONE]",
        );
        let response = format!(
            "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        let (addr, server) = one_shot_server(response).await;
        let provider = OpenAiProvider::new(format!("http://{addr}"), "sk-test", "model")
            .with_custom_sse_events(Vec::<String>::new());
        let events = collect_provider_events(&provider).await;
        assert_eq!(
            events,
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

    /// Continuous valid progress resets the idle timer (each gap is shorter
    /// than the idle timeout) and still completes normally.
    #[tokio::test]
    async fn custom_sse_progress_crosses_multiple_idle_periods() {
        let chunks = async_stream::stream! {
            for i in 0..10u32 {
                tokio::time::sleep(Duration::from_millis(20)).await;
                yield Ok::<Vec<u8>, reqwest::Error>(
                    format!("event: zephyr.queue\ndata: {{\"n\":{i}}}\n\n").into_bytes(),
                );
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
            yield Ok::<Vec<u8>, reqwest::Error>(
                b"data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n".to_vec(),
            );
        };
        let aggregator = Arc::new(Mutex::new(ToolCallAggregator::default()));
        let stream = sse_stream_with_custom(
            Box::pin(chunks),
            Duration::from_millis(200),
            Duration::from_secs(5),
            aggregator,
            custom_names(&["zephyr.queue"]),
        );
        let started = Instant::now();
        let events = tokio::time::timeout(Duration::from_secs(3), stream.collect::<Vec<_>>())
            .await
            .expect("the progress stream should finish");
        assert!(started.elapsed() >= Duration::from_millis(150));
        assert_eq!(events.len(), 11, "unexpected events: {events:?}");
        for (i, event) in events[..10].iter().enumerate() {
            assert_eq!(
                event,
                &Ok(StreamEvent::Custom {
                    event: "zephyr.queue".into(),
                    data: json!({"n": i}),
                })
            );
        }
        assert_eq!(
            events[10],
            Ok(StreamEvent::Done {
                reason: FinishReason::Stop,
                usage: None,
            })
        );
    }

    /// After progress, silence still triggers the idle timeout and ends the
    /// stream (no Done).
    #[tokio::test]
    async fn custom_sse_silence_after_progress_still_times_out_on_idle() {
        let chunks = async_stream::stream! {
            yield Ok::<Vec<u8>, reqwest::Error>(
                b"event: zephyr.queue\ndata: {\"status\":\"waiting\"}\n\n".to_vec(),
            );
            std::future::pending::<()>().await;
        };
        let aggregator = Arc::new(Mutex::new(ToolCallAggregator::default()));
        let stream = sse_stream_with_custom(
            Box::pin(chunks),
            Duration::from_millis(60),
            Duration::from_secs(5),
            aggregator,
            custom_names(&["zephyr.queue"]),
        );
        let mut stream = Box::pin(stream);
        let first = stream.next().await.unwrap().unwrap();
        assert!(matches!(first, StreamEvent::Custom { .. }));
        let started = Instant::now();
        let next = tokio::time::timeout(Duration::from_secs(1), stream.next())
            .await
            .expect("idle timeout must fire");
        assert!(matches!(
            next,
            Some(Err(ProviderError::Timeout(TimeoutStage::Idle)))
        ));
        assert!(started.elapsed() >= Duration::from_millis(40));
        assert!(stream.next().await.is_none());
    }

    /// Continuous progress cannot extend the fixed total stream deadline.
    #[tokio::test]
    async fn custom_sse_continuous_progress_does_not_extend_total_deadline() {
        let chunks = async_stream::stream! {
            let mut i = 0u32;
            loop {
                tokio::time::sleep(Duration::from_millis(15)).await;
                i += 1;
                yield Ok::<Vec<u8>, reqwest::Error>(
                    format!("event: zephyr.queue\ndata: {{\"n\":{i}}}\n\n").into_bytes(),
                );
            }
        };
        let aggregator = Arc::new(Mutex::new(ToolCallAggregator::default()));
        let stream = sse_stream_with_custom(
            Box::pin(chunks),
            Duration::from_secs(1),
            Duration::from_millis(120),
            aggregator,
            custom_names(&["zephyr.queue"]),
        );
        let started = Instant::now();
        let events = tokio::time::timeout(Duration::from_secs(1), stream.collect::<Vec<_>>())
            .await
            .expect("the total deadline must stop continuous progress");
        assert!(started.elapsed() < Duration::from_millis(800));
        assert!(
            events
                .iter()
                .any(|event| matches!(event, Ok(StreamEvent::Custom { .. })))
        );
        assert!(matches!(
            events.last(),
            Some(Err(ProviderError::Timeout(TimeoutStage::StreamTotal)))
        ));
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, Ok(StreamEvent::Done { .. })))
        );
    }

    /// The context deadline is absolute: continuous progress does not extend
    /// it, and the stream ends with a timeout error.
    #[tokio::test]
    async fn custom_sse_progress_does_not_extend_context_deadline() {
        let chunks = async_stream::stream! {
            loop {
                tokio::time::sleep(Duration::from_millis(15)).await;
                yield Ok::<Vec<u8>, reqwest::Error>(
                    b"event: zephyr.queue\ndata: {\"status\":\"waiting\"}\n\n".to_vec(),
                );
            }
        };
        let aggregator = Arc::new(Mutex::new(ToolCallAggregator::default()));
        let inner: BoxStream<'static, Result<StreamEvent, ProviderError>> =
            Box::pin(sse_stream_with_custom(
                Box::pin(chunks),
                Duration::from_secs(1),
                Duration::from_secs(5),
                aggregator,
                custom_names(&["zephyr.queue"]),
            ));
        let run = RunContext::generated().with_timeout(Duration::from_millis(120));
        let context = ProviderRequestContext::from_run_context("deadline", &run);
        let mut stream = Box::pin(stream_with_context(inner, context));
        let started = Instant::now();
        let events = tokio::time::timeout(Duration::from_secs(1), async {
            let mut events = Vec::new();
            while let Some(event) = stream.next().await {
                events.push(event);
            }
            events
        })
        .await
        .expect("the context deadline must stop continuous progress");
        assert!(started.elapsed() < Duration::from_millis(800));
        assert!(
            events
                .iter()
                .any(|event| matches!(event, Ok(StreamEvent::Custom { .. })))
        );
        assert!(matches!(
            events.last(),
            Some(Err(ProviderError::Timeout(_)))
        ));
    }

    /// Cancellation during a silent wait after progress wakes the pending
    /// read immediately instead of waiting for the (30s) idle timeout, via the
    /// public `stream_chat_with_context` path.
    #[tokio::test]
    async fn custom_sse_cancel_wakes_pending_progress_read() {
        use tokio::io::AsyncWriteExt;
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let _request = read_http_request(&mut socket).await;
            socket
                .write_all(
                    b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\n\r\n",
                )
                .await
                .unwrap();
            let first = "event: zephyr.queue\ndata: {\"status\":\"waiting\",\"position\":2}\n\n";
            socket.write_all(&chunked(first)).await.unwrap();
            socket.flush().await.unwrap();
            // Hold the connection open silently: only cancellation ends this.
            std::future::pending::<()>().await;
        });

        let run = RunContext::generated();
        let cancellation = run.cancellation.clone();
        let context = ProviderRequestContext::from_run_context("cancel", &run);
        let provider = OpenAiProvider::new(format!("http://{addr}"), "sk-test", "model")
            .with_custom_sse_events(["zephyr.queue"])
            .with_idle_timeout(Duration::from_secs(30))
            .with_stream_timeout(Duration::from_secs(60));
        let mut stream = provider
            .stream_chat_with_context(
                ChatRequest {
                    messages: vec![Message::user("hi")],
                    ..Default::default()
                },
                &context,
            )
            .await
            .unwrap();
        let first = tokio::time::timeout(Duration::from_secs(3), stream.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(first, waiting());

        cancellation.cancel();
        let started = Instant::now();
        let cancelled = tokio::time::timeout(Duration::from_millis(500), stream.next())
            .await
            .expect("cancellation must wake the waiting read, not wait for idle");
        assert!(matches!(cancelled, Some(Err(ProviderError::Cancelled))));
        assert!(started.elapsed() < Duration::from_millis(500));
        assert!(stream.next().await.is_none());
        server.abort();
    }

    /// Comment-only SSE traffic never produces a Custom event and ends in the
    /// ordinary missing-finish_reason error.
    #[tokio::test]
    async fn custom_sse_comments_only_produce_no_custom_event() {
        let events =
            custom_events(": keep-alive\n\n: another comment\n\n", &["zephyr.queue"]).await;
        assert_eq!(events.len(), 1, "unexpected events: {events:?}");
        assert!(matches!(
            &events[0],
            Err(ProviderError::Protocol { message }) if message.contains("without finish_reason")
        ));
    }

    /// Complete frames sharing a chunk with a later framing error are still
    /// delivered before the error.
    #[tokio::test]
    async fn custom_sse_completed_frame_before_same_chunk_error_is_delivered() {
        let mut input = b"event: zephyr.queue\ndata: {\"status\":\"waiting\"}\n\n".to_vec();
        input.extend_from_slice(format!("data: {}\n\n", "x".repeat(MAX_SSE_LINE)).as_bytes());
        let events = custom_events_from_chunks(vec![input], &["zephyr.queue"]).await;
        assert_eq!(events.len(), 2, "unexpected events: {events:?}");
        assert!(matches!(&events[0], Ok(StreamEvent::Custom { .. })));
        assert!(matches!(
            &events[1],
            Err(ProviderError::ResponseTooLarge { limit_bytes })
                if *limit_bytes == MAX_SSE_LINE
        ));
    }

    /// `event: error` is error-only: an ordinary-chunk-shaped payload can
    /// never become Delta / tool calls / a finish reason and therefore can
    /// never produce a Done, even when it contains `choices` and
    /// `finish_reason`.
    #[tokio::test]
    async fn custom_sse_error_event_payload_never_becomes_model_output() {
        for payload in [
            r#"{"choices":[{"index":0,"delta":{"content":"INJECTED"},"finish_reason":"stop"}]}"#,
            r#"{"choices":[{"index":0,"delta":{"content":"INJECTED"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}"#,
            r#"{"tool_calls":[{"index":0,"id":"c0","function":{"name":"f","arguments":"{}"}}]}"#,
        ] {
            let input = format!("event: error\ndata: {payload}\n\ndata: [DONE]\n\n");
            let events = custom_events(&input, &["zephyr.queue"]).await;
            assert_eq!(events.len(), 1, "unexpected events: {events:?}");
            assert!(
                matches!(&events[0], Err(ProviderError::StreamError { .. })),
                "expected generic StreamError, got {:?}",
                events[0]
            );
            assert!(
                !events
                    .iter()
                    .any(|event| matches!(event, Ok(StreamEvent::Done { .. })))
            );
        }
    }

    /// A null `error` member with top-level vendor detail is still a stream
    /// error (not an empty ordinary chunk), and the string-form vendor error
    /// keeps its message as a StreamError.
    #[tokio::test]
    async fn custom_sse_error_event_handles_null_member_and_string_error() {
        let input = concat!(
            "event: error\n",
            "data: {\"error\":null,\"code\":\"overloaded\",\"type\":\"server_error\",\"message\":\"boom\"}\n",
            "\n",
            "data: [DONE]\n",
            "\n",
        );
        let events = custom_events(input, &["error"]).await;
        assert_eq!(events.len(), 1, "unexpected events: {events:?}");
        assert!(matches!(
            &events[0],
            Err(ProviderError::StreamError {
                code: Some(code),
                error_type: Some(error_type),
                message,
                ..
            }) if code == "overloaded"
                && error_type == "server_error"
                && message == "boom"
        ));

        let input = "event: error\ndata: {\"error\":\"upstream down\"}\n\n";
        let events = custom_events(input, &["error"]).await;
        assert_eq!(events.len(), 1, "unexpected events: {events:?}");
        assert!(matches!(
            &events[0],
            Err(ProviderError::StreamError { message, .. }) if message == "upstream down"
        ));
    }

    /// When the total budget is shorter than the idle timeout, the pending
    /// read is capped at the remaining total budget and reports StreamTotal.
    #[tokio::test]
    async fn custom_sse_total_deadline_caps_idle_wait() {
        let chunks = async_stream::stream! {
            yield Ok::<Vec<u8>, reqwest::Error>(
                b"event: zephyr.queue\ndata: {\"status\":\"waiting\"}\n\n".to_vec(),
            );
            std::future::pending::<()>().await;
        };
        let aggregator = Arc::new(Mutex::new(ToolCallAggregator::default()));
        let stream = sse_stream_with_custom(
            Box::pin(chunks),
            Duration::from_secs(2),
            Duration::from_millis(100),
            aggregator,
            custom_names(&["zephyr.queue"]),
        );
        let mut stream = Box::pin(stream);
        let first = stream.next().await.unwrap().unwrap();
        assert!(matches!(first, StreamEvent::Custom { .. }));
        let started = Instant::now();
        let next = tokio::time::timeout(Duration::from_millis(800), stream.next())
            .await
            .expect("the total deadline must cap the idle wait");
        assert!(matches!(
            next,
            Some(Err(ProviderError::Timeout(TimeoutStage::StreamTotal)))
        ));
        assert!(started.elapsed() < Duration::from_millis(800));
    }

    /// The same cap applies to the legacy line-based path when a caller sets
    /// total shorter than idle.
    #[tokio::test]
    async fn sse_lines_total_deadline_caps_idle_wait() {
        let mut stream = Box::pin(sse_lines(
            futures::stream::pending::<Result<Vec<u8>, reqwest::Error>>(),
            Duration::from_secs(2),
            Duration::from_millis(100),
        ));
        let next = tokio::time::timeout(Duration::from_millis(800), stream.next())
            .await
            .expect("the total deadline must cap the idle wait");
        assert!(matches!(
            next,
            Some(Err(ProviderError::Timeout(TimeoutStage::StreamTotal)))
        ));
        assert!(stream.next().await.is_none());
    }

    /// Configuring the receive-side whitelist does not affect non-streaming
    /// `chat`: the response is the usual ChatResponse.
    #[tokio::test]
    async fn custom_sse_whitelist_does_not_affect_chat() {
        let body = r#"{"choices":[{"message":{"role":"assistant","content":"hi"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":2,"total_tokens":3}}"#;
        let response = format!(
            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        let (addr, server) = one_shot_server(response).await;
        let provider = OpenAiProvider::new(format!("http://{addr}"), "sk-test", "model")
            .with_custom_sse_events(["zephyr.queue"]);
        let reply = provider
            .chat(ChatRequest {
                messages: vec![Message::user("hi")],
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(reply.message, Message::assistant("hi"));
        assert_eq!(reply.usage, Some(Usage::new(1, 2)));
        server.await.unwrap();
    }
}
