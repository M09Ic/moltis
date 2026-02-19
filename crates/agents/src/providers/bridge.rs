use std::{pin::Pin, sync::Arc};

use {
    anyhow::{Result, anyhow, bail},
    async_trait::async_trait,
    tokio::{
        io::{AsyncReadExt, AsyncWriteExt},
        net::TcpStream,
    },
    tokio_stream::{Stream, iter},
};

use super::openai_compat::{
    parse_openai_compat_usage_from_payload, parse_tool_calls, to_openai_tools,
};
use crate::model::{ChatMessage, CompletionResponse, LlmProvider, StreamEvent};

const MAX_PACKET_BYTES: usize = 8 * 1024 * 1024;
const PACKET_SCHEME: &str = "packet://";
const STREAMING_NOT_IMPLEMENTED: &str = "bridge streaming is not implemented";

#[async_trait]
pub trait BridgeTransport: Send + Sync {
    async fn request(
        &self,
        endpoint: &str,
        payload: &serde_json::Value,
    ) -> Result<serde_json::Value>;
}

#[derive(Debug, Default, Clone, Copy)]
pub struct TcpBridgeTransport;

#[async_trait]
impl BridgeTransport for TcpBridgeTransport {
    async fn request(
        &self,
        endpoint: &str,
        payload: &serde_json::Value,
    ) -> Result<serde_json::Value> {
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
    ) -> serde_json::Value {
        let mut body = serde_json::json!({
            "model": self.model_id,
            "messages": messages
                .iter()
                .map(ChatMessage::to_openai_value)
                .collect::<Vec<_>>(),
        });

        if !tools.is_empty() {
            body["tools"] = serde_json::Value::Array(to_openai_tools(tools));
        }

        body
    }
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

fn error_message_from_payload(payload: &serde_json::Value) -> Option<String> {
    if let Some(message) = payload
        .get("message")
        .and_then(serde_json::Value::as_str)
        .filter(|value| !value.trim().is_empty())
    {
        return Some(message.to_string());
    }
    if let Some(message) = payload.as_str().filter(|value| !value.trim().is_empty()) {
        return Some(message.to_string());
    }
    if payload.is_object() || payload.is_array() {
        return Some(payload.to_string());
    }
    None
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
        BridgeProvider, BridgeTransport, error_message_from_payload, normalize_socket_addr,
    };
    use crate::model::{ChatMessage, LlmProvider, StreamEvent, UserContent};

    #[derive(Clone)]
    struct StaticTransport {
        response: serde_json::Value,
        seen_payloads: Arc<Mutex<Vec<serde_json::Value>>>,
    }

    #[async_trait]
    impl BridgeTransport for StaticTransport {
        async fn request(
            &self,
            _endpoint: &str,
            payload: &serde_json::Value,
        ) -> anyhow::Result<serde_json::Value> {
            self.seen_payloads.lock().unwrap().push(payload.clone());
            Ok(self.response.clone())
        }
    }

    async fn serve_once(
        response: serde_json::Value,
    ) -> (String, tokio::sync::oneshot::Receiver<serde_json::Value>) {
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
            error_message_from_payload(&serde_json::json!({"message":"bad request"})).as_deref(),
            Some("bad request")
        );
        assert_eq!(
            error_message_from_payload(&serde_json::json!("plain error")).as_deref(),
            Some("plain error")
        );
        assert!(
            error_message_from_payload(&serde_json::json!({"code":"x"}))
                .unwrap()
                .contains("\"code\"")
        );
        assert!(error_message_from_payload(&serde_json::json!(true)).is_none());
    }

    #[tokio::test]
    async fn complete_sends_openai_payload_and_parses_response() {
        let response = serde_json::json!({
            "payload": {
                "choices": [{
                    "message": {
                        "content": "done",
                        "tool_calls": [{
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "echo",
                                "arguments": "{\"text\":\"hi\"}"
                            }
                        }]
                    },
                    "finish_reason": "tool_calls"
                }],
                "usage": {
                    "prompt_tokens": 12,
                    "completion_tokens": 3
                }
            }
        });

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
        assert_eq!(sent["model"], "gpt-5.2");
        assert_eq!(sent["messages"][0]["role"], "user");
        assert_eq!(sent["tools"][0]["type"], "function");
        assert_eq!(sent["tools"][0]["function"]["name"], "echo");
    }

    #[tokio::test]
    async fn complete_reports_bridge_error_payload() {
        let response = serde_json::json!({
            "payload": {
                "error": {
                    "message": "upstream unavailable"
                }
            }
        });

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
            response: serde_json::json!({
                "payload": {
                    "choices": [{
                        "message": { "content": "transport-ok" },
                        "finish_reason": "stop"
                    }],
                    "usage": {
                        "prompt_tokens": 2,
                        "completion_tokens": 1
                    }
                }
            }),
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
        assert_eq!(completion.usage.input_tokens, 2);
        assert_eq!(completion.usage.output_tokens, 1);

        let seen = seen_payloads.lock().unwrap();
        assert_eq!(seen.len(), 1);
        assert_eq!(seen[0]["model"], "gpt-5.2");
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
        let raw = self.transport.request(&self.endpoint, &body).await?;
        let payload = raw
            .get("payload")
            .cloned()
            .ok_or_else(|| anyhow!("bridge provider response missing payload"))?;

        if let Some(error_payload) = payload.get("error")
            && let Some(message) = error_message_from_payload(error_payload)
        {
            bail!("bridge provider error: {message}");
        }

        let message = payload
            .get("choices")
            .and_then(serde_json::Value::as_array)
            .and_then(|choices| choices.first())
            .and_then(|choice| choice.get("message"))
            .ok_or_else(|| anyhow!("bridge provider response missing choices[0].message"))?;

        let text = message
            .get("content")
            .and_then(serde_json::Value::as_str)
            .map(ToString::to_string);
        let tool_calls = parse_tool_calls(message);
        let usage = parse_openai_compat_usage_from_payload(&payload).unwrap_or_default();

        Ok(CompletionResponse {
            text,
            tool_calls,
            usage,
        })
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
