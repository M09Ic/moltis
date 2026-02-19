use std::{pin::Pin, sync::Arc};

use {
    anyhow::{Result, anyhow, bail},
    async_trait::async_trait,
    serde::{Deserialize, Serialize},
    tokio::{
        io::{AsyncReadExt, AsyncWriteExt},
        net::TcpStream,
    },
    tokio_stream::{Stream, iter},
};

use super::openai_compat::to_openai_tools;
use crate::model::{ChatMessage, CompletionResponse, LlmProvider, StreamEvent, ToolCall, Usage};

const MAX_PACKET_BYTES: usize = 8 * 1024 * 1024;
const PACKET_SCHEME: &str = "packet://";
const STREAMING_NOT_IMPLEMENTED: &str = "bridge streaming is not implemented";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BridgeRequest {
    pub model: String,
    pub messages: Vec<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<BridgeRequestTool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BridgeRequestTool {
    #[serde(rename = "type")]
    pub tool_type: String,
    pub function: BridgeRequestFunction,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BridgeRequestFunction {
    pub name: String,
    #[serde(default)]
    pub description: String,
    pub parameters: serde_json::Value,
    #[serde(default)]
    pub strict: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BridgeResponse {
    pub payload: BridgeResponsePayload,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum BridgeResponsePayload {
    Error(BridgeErrorPayload),
    Completion(BridgeCompletionPayload),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BridgeErrorPayload {
    pub error: BridgeErrorBody,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum BridgeErrorBody {
    Message { message: String },
    Text(String),
    Json(serde_json::Value),
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct BridgeCompletionPayload {
    #[serde(default)]
    pub choices: Vec<BridgeChoice>,
    #[serde(default)]
    pub usage: BridgeUsage,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BridgeChoice {
    pub message: BridgeAssistantMessage,
    #[serde(default)]
    pub finish_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct BridgeAssistantMessage {
    #[serde(default)]
    pub content: Option<String>,
    #[serde(default)]
    pub tool_calls: Vec<BridgeToolCall>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BridgeToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub call_type: String,
    pub function: BridgeToolCallFunction,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BridgeToolCallFunction {
    pub name: String,
    #[serde(default)]
    pub arguments: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct BridgeUsage {
    #[serde(default)]
    pub prompt_tokens: u32,
    #[serde(default)]
    pub completion_tokens: u32,
}

#[async_trait]
pub trait BridgeTransport: Send + Sync {
    async fn request(&self, endpoint: &str, payload: &BridgeRequest) -> Result<BridgeResponse>;
}

#[derive(Debug, Default, Clone, Copy)]
pub struct TcpBridgeTransport;

#[async_trait]
impl BridgeTransport for TcpBridgeTransport {
    async fn request(&self, endpoint: &str, payload: &BridgeRequest) -> Result<BridgeResponse> {
        let socket_addr = normalize_socket_addr(endpoint)?;
        let mut stream = TcpStream::connect(&socket_addr)
            .await
            .map_err(|err| anyhow!("failed to connect bridge endpoint {socket_addr}: {err}"))?;

        let encoded = serde_json::to_vec(payload)?;
        if encoded.is_empty() || encoded.len() > MAX_PACKET_BYTES {
            bail!(
                "bridge request payload size out of range: {} bytes",
                encoded.len()
            );
        }

        let len = u32::try_from(encoded.len()).map_err(|_| anyhow!("payload too large"))?;
        stream.write_all(&len.to_be_bytes()).await?;
        stream.write_all(&encoded).await?;

        let mut len_buf = [0u8; 4];
        stream.read_exact(&mut len_buf).await?;
        let response_len = u32::from_be_bytes(len_buf) as usize;
        if response_len == 0 || response_len > MAX_PACKET_BYTES {
            bail!("bridge response payload size out of range: {response_len} bytes");
        }

        let mut response = vec![0u8; response_len];
        stream.read_exact(&mut response).await?;
        Ok(serde_json::from_slice(&response)?)
    }
}

#[derive(Clone)]
pub struct BridgeProvider {
    endpoint: String,
    model_id: String,
    provider_name: String,
    transport: Arc<dyn BridgeTransport>,
}

impl BridgeProvider {
    #[must_use]
    pub fn new_with_name(endpoint: String, model_id: String, provider_name: String) -> Self {
        Self::new_with_transport(
            endpoint,
            model_id,
            provider_name,
            Arc::new(TcpBridgeTransport),
        )
    }

    #[must_use]
    pub fn new_with_transport(
        endpoint: String,
        model_id: String,
        provider_name: String,
        transport: Arc<dyn BridgeTransport>,
    ) -> Self {
        Self {
            endpoint,
            model_id,
            provider_name,
            transport,
        }
    }

    fn request_payload(
        &self,
        messages: &[ChatMessage],
        tools: &[serde_json::Value],
    ) -> BridgeRequest {
        BridgeRequest {
            model: self.model_id.clone(),
            messages: messages.iter().map(ChatMessage::to_openai_value).collect(),
            tools: bridge_request_tools(tools),
        }
    }
}

fn bridge_request_tools(tools: &[serde_json::Value]) -> Vec<BridgeRequestTool> {
    to_openai_tools(tools)
        .into_iter()
        .filter_map(|tool| serde_json::from_value(tool).ok())
        .collect()
}

fn normalize_socket_addr(endpoint: &str) -> Result<String> {
    let trimmed = endpoint.trim();
    if trimmed.is_empty() {
        bail!("bridge endpoint cannot be empty");
    }

    let host_port = trimmed
        .strip_prefix(PACKET_SCHEME)
        .unwrap_or(trimmed)
        .trim();
    if host_port.is_empty() {
        bail!("invalid bridge endpoint: {endpoint}");
    }
    Ok(host_port.to_string())
}

fn error_message_from_payload(payload: &BridgeErrorBody) -> Option<String> {
    match payload {
        BridgeErrorBody::Message { message } => {
            let message = message.trim();
            if message.is_empty() {
                None
            } else {
                Some(message.to_string())
            }
        },
        BridgeErrorBody::Text(message) => {
            let message = message.trim();
            if message.is_empty() {
                None
            } else {
                Some(message.to_string())
            }
        },
        BridgeErrorBody::Json(value) => {
            if let Some(message) = value
                .get("message")
                .and_then(serde_json::Value::as_str)
                .map(str::trim)
                .filter(|message| !message.is_empty())
            {
                return Some(message.to_string());
            }

            if value.is_object() || value.is_array() {
                return Some(value.to_string());
            }
            None
        },
    }
}

fn parse_tool_calls(message: &BridgeAssistantMessage) -> Vec<ToolCall> {
    message
        .tool_calls
        .iter()
        .filter_map(|tool_call| {
            let name = tool_call.function.name.trim();
            if name.is_empty() {
                return None;
            }

            let arguments = serde_json::from_str(&tool_call.function.arguments)
                .unwrap_or_else(|_| serde_json::json!({}));
            Some(ToolCall {
                id: tool_call.id.clone(),
                name: name.to_string(),
                arguments,
            })
        })
        .collect()
}

fn completion_response_from_payload(
    payload: BridgeCompletionPayload,
) -> Result<CompletionResponse> {
    let message = payload
        .choices
        .first()
        .map(|choice| &choice.message)
        .ok_or_else(|| anyhow!("bridge provider response missing choices[0].message"))?;

    let text = message.content.clone();
    let tool_calls = parse_tool_calls(message);
    let usage = Usage {
        input_tokens: payload.usage.prompt_tokens,
        output_tokens: payload.usage.completion_tokens,
        ..Usage::default()
    };

    Ok(CompletionResponse {
        text,
        tool_calls,
        usage,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::sync::{Arc, Mutex};

    use async_trait::async_trait;
    use tokio::{
        io::{AsyncReadExt, AsyncWriteExt},
        net::TcpListener,
    };
    use tokio_stream::StreamExt;

    use super::{
        BridgeAssistantMessage, BridgeChoice, BridgeCompletionPayload, BridgeErrorBody,
        BridgeErrorPayload, BridgeProvider, BridgeRequest, BridgeResponse, BridgeResponsePayload,
        BridgeToolCall, BridgeToolCallFunction, BridgeTransport, BridgeUsage,
        error_message_from_payload, normalize_socket_addr,
    };
    use crate::model::{ChatMessage, LlmProvider, StreamEvent, UserContent};

    #[derive(Clone)]
    struct StaticTransport {
        response: BridgeResponse,
        seen_payloads: Arc<Mutex<Vec<BridgeRequest>>>,
    }

    #[async_trait]
    impl BridgeTransport for StaticTransport {
        async fn request(
            &self,
            _endpoint: &str,
            payload: &BridgeRequest,
        ) -> anyhow::Result<BridgeResponse> {
            self.seen_payloads.lock().unwrap().push(payload.clone());
            Ok(self.response.clone())
        }
    }

    async fn serve_once(
        response: BridgeResponse,
    ) -> (String, tokio::sync::oneshot::Receiver<BridgeRequest>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let endpoint = format!("packet://{addr}");
        let (tx, rx) = tokio::sync::oneshot::channel();

        tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut len_buf = [0u8; 4];
            socket.read_exact(&mut len_buf).await.unwrap();
            let req_len = u32::from_be_bytes(len_buf) as usize;
            let mut req = vec![0u8; req_len];
            socket.read_exact(&mut req).await.unwrap();
            tx.send(serde_json::from_slice(&req).unwrap()).unwrap();

            let encoded = serde_json::to_vec(&response).unwrap();
            socket
                .write_all(&(encoded.len() as u32).to_be_bytes())
                .await
                .unwrap();
            socket.write_all(&encoded).await.unwrap();
        });

        (endpoint, rx)
    }

    fn completion_response(content: &str, tool_calls: Vec<BridgeToolCall>) -> BridgeResponse {
        BridgeResponse {
            payload: BridgeResponsePayload::Completion(BridgeCompletionPayload {
                choices: vec![BridgeChoice {
                    message: BridgeAssistantMessage {
                        content: Some(content.to_string()),
                        tool_calls,
                    },
                    finish_reason: None,
                }],
                usage: BridgeUsage {
                    prompt_tokens: 12,
                    completion_tokens: 3,
                },
            }),
        }
    }

    #[test]
    fn normalize_socket_addr_supports_scheme_and_trim() {
        assert_eq!(
            normalize_socket_addr(" packet://127.0.0.1:7333 ").unwrap(),
            "127.0.0.1:7333"
        );
        assert_eq!(
            normalize_socket_addr("127.0.0.1:7333").unwrap(),
            "127.0.0.1:7333"
        );
    }

    #[test]
    fn normalize_socket_addr_rejects_empty() {
        let err = normalize_socket_addr("   ").unwrap_err();
        assert!(err.to_string().contains("cannot be empty"));
    }

    #[test]
    fn error_message_from_payload_extracts_common_shapes() {
        assert_eq!(
            error_message_from_payload(&BridgeErrorBody::Message {
                message: "bad request".to_string(),
            })
            .as_deref(),
            Some("bad request")
        );
        assert_eq!(
            error_message_from_payload(&BridgeErrorBody::Text("plain error".to_string()))
                .as_deref(),
            Some("plain error")
        );
        assert!(
            error_message_from_payload(&BridgeErrorBody::Json(serde_json::json!({"code":"x"})))
                .unwrap()
                .contains("\"code\"")
        );
        assert!(
            error_message_from_payload(&BridgeErrorBody::Json(serde_json::json!(true))).is_none()
        );
    }

    #[tokio::test]
    async fn complete_sends_openai_payload_and_parses_response() {
        let response = completion_response(
            "done",
            vec![BridgeToolCall {
                id: "call_1".to_string(),
                call_type: "function".to_string(),
                function: BridgeToolCallFunction {
                    name: "echo".to_string(),
                    arguments: "{\"text\":\"hi\"}".to_string(),
                },
            }],
        );

        let (endpoint, rx) = serve_once(response).await;
        let provider =
            BridgeProvider::new_with_name(endpoint, "gpt-5.2".to_string(), "bridge".to_string());
        let messages = vec![ChatMessage::User {
            content: UserContent::text("hello"),
        }];
        let tools = vec![serde_json::json!({
            "name": "echo",
            "description": "Echo input text",
            "parameters": {"type":"object","properties":{"text":{"type":"string"}}}
        })];

        let completion = provider.complete(&messages, &tools).await.unwrap();
        assert_eq!(completion.text.as_deref(), Some("done"));
        assert_eq!(completion.usage.input_tokens, 12);
        assert_eq!(completion.usage.output_tokens, 3);
        assert_eq!(completion.tool_calls.len(), 1);
        assert_eq!(completion.tool_calls[0].name, "echo");

        let sent = rx.await.unwrap();
        assert_eq!(sent.model, "gpt-5.2");
        assert_eq!(sent.messages[0]["role"], "user");
        assert_eq!(sent.tools[0].tool_type, "function");
        assert_eq!(sent.tools[0].function.name, "echo");
    }

    #[tokio::test]
    async fn complete_reports_bridge_error_payload() {
        let response = BridgeResponse {
            payload: BridgeResponsePayload::Error(BridgeErrorPayload {
                error: BridgeErrorBody::Message {
                    message: "upstream unavailable".to_string(),
                },
            }),
        };

        let (endpoint, _rx) = serve_once(response).await;
        let provider =
            BridgeProvider::new_with_name(endpoint, "gpt-5.2".to_string(), "bridge".to_string());
        let messages = vec![ChatMessage::user("hello")];
        let err = provider.complete(&messages, &[]).await.unwrap_err();
        assert!(
            err.to_string()
                .contains("bridge provider error: upstream unavailable"),
            "unexpected error: {err}"
        );
    }

    #[tokio::test]
    async fn stream_and_stream_with_tools_emit_not_implemented_error() {
        let provider = BridgeProvider::new_with_name(
            "packet://127.0.0.1:7333".to_string(),
            "gpt-5.2".to_string(),
            "bridge".to_string(),
        );

        let stream_event = provider
            .stream(vec![ChatMessage::user("hello")])
            .next()
            .await
            .unwrap();
        assert!(matches!(
            stream_event,
            StreamEvent::Error(msg) if msg.contains("not implemented")
        ));

        let stream_event = provider
            .stream_with_tools(vec![ChatMessage::user("hello")], vec![])
            .next()
            .await
            .unwrap();
        assert!(matches!(
            stream_event,
            StreamEvent::Error(msg) if msg.contains("not implemented")
        ));
    }

    #[tokio::test]
    async fn complete_supports_custom_transport() {
        let seen_payloads = Arc::new(Mutex::new(Vec::new()));
        let transport = Arc::new(StaticTransport {
            response: completion_response("transport-ok", Vec::new()),
            seen_payloads: Arc::clone(&seen_payloads),
        });

        let provider = BridgeProvider::new_with_transport(
            "custom://channel".to_string(),
            "gpt-5.2".to_string(),
            "bridge".to_string(),
            transport,
        );
        let messages = vec![ChatMessage::user("hello")];
        let completion = provider.complete(&messages, &[]).await.unwrap();

        assert_eq!(completion.text.as_deref(), Some("transport-ok"));
        assert_eq!(completion.usage.input_tokens, 12);
        assert_eq!(completion.usage.output_tokens, 3);

        let seen = seen_payloads.lock().unwrap();
        assert_eq!(seen.len(), 1);
        assert_eq!(seen[0].model, "gpt-5.2");
    }
}

#[async_trait]
impl LlmProvider for BridgeProvider {
    fn name(&self) -> &str {
        &self.provider_name
    }

    fn id(&self) -> &str {
        &self.model_id
    }

    async fn complete(
        &self,
        messages: &[ChatMessage],
        tools: &[serde_json::Value],
    ) -> Result<CompletionResponse> {
        let body = self.request_payload(messages, tools);
        let response = self.transport.request(&self.endpoint, &body).await?;

        match response.payload {
            BridgeResponsePayload::Error(payload) => {
                let message = error_message_from_payload(&payload.error)
                    .unwrap_or_else(|| "unknown bridge error".to_string());
                bail!("bridge provider error: {message}");
            },
            BridgeResponsePayload::Completion(payload) => completion_response_from_payload(payload),
        }
    }

    fn supports_tools(&self) -> bool {
        true
    }

    fn stream(
        &self,
        _messages: Vec<ChatMessage>,
    ) -> Pin<Box<dyn Stream<Item = StreamEvent> + Send + '_>> {
        Box::pin(iter(vec![StreamEvent::Error(
            STREAMING_NOT_IMPLEMENTED.to_string(),
        )]))
    }

    fn stream_with_tools(
        &self,
        _messages: Vec<ChatMessage>,
        _tools: Vec<serde_json::Value>,
    ) -> Pin<Box<dyn Stream<Item = StreamEvent> + Send + '_>> {
        Box::pin(iter(vec![StreamEvent::Error(
            STREAMING_NOT_IMPLEMENTED.to_string(),
        )]))
    }
}
