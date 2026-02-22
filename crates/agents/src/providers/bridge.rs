use std::{pin::Pin, sync::Arc};

use {
    anyhow::{Result, anyhow, bail},
    async_trait::async_trait,
    futures::{Stream, stream::iter},
    serde::{Deserialize, Serialize},
    tokio::{
        io::{AsyncReadExt, AsyncWriteExt},
        net::TcpStream,
    },
};

use super::openai_compat::to_openai_tools;
use crate::model::{ChatMessage, CompletionResponse, LlmProvider, StreamEvent, ToolCall, Usage};

const MAX_PACKET_BYTES: usize = 8 * 1024 * 1024;
const PACKET_JSON_SCHEME: &str = "packet+json://";
const PACKET_PROTOBUF_SCHEME: &str = "packet+protobuf://";
const PACKET_PROTO_SCHEME: &str = "packet+proto://";
const PACKET_SCHEME: &str = "packet://";
const STREAMING_NOT_IMPLEMENTED: &str = "bridge streaming is not implemented";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BridgeWireCodec {
    Json,
    #[cfg(feature = "provider-bridge-protobuf")]
    Protobuf,
}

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
        let (codec, socket_addr) = parse_endpoint(endpoint)?;
        let mut stream = TcpStream::connect(&socket_addr)
            .await
            .map_err(|err| anyhow!("failed to connect bridge endpoint {socket_addr}: {err}"))?;

        let encoded = encode_bridge_request(payload, codec)?;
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
        decode_bridge_response(codec, &response)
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

fn parse_endpoint(endpoint: &str) -> Result<(BridgeWireCodec, String)> {
    if endpoint.is_empty() {
        bail!("bridge endpoint cannot be empty");
    }

    let (codec, host_port) = if let Some(value) = endpoint.strip_prefix(PACKET_JSON_SCHEME) {
        (BridgeWireCodec::Json, value)
    } else if let Some(value) = endpoint.strip_prefix(PACKET_PROTOBUF_SCHEME) {
        #[cfg(feature = "provider-bridge-protobuf")]
        {
            (BridgeWireCodec::Protobuf, value)
        }
        #[cfg(not(feature = "provider-bridge-protobuf"))]
        {
            let _ = value;
            bail!(
                "protobuf bridge codec is not enabled; rebuild with `moltis-agents/provider-bridge-protobuf`"
            );
        }
    } else if let Some(value) = endpoint.strip_prefix(PACKET_PROTO_SCHEME) {
        #[cfg(feature = "provider-bridge-protobuf")]
        {
            (BridgeWireCodec::Protobuf, value)
        }
        #[cfg(not(feature = "provider-bridge-protobuf"))]
        {
            let _ = value;
            bail!(
                "protobuf bridge codec is not enabled; rebuild with `moltis-agents/provider-bridge-protobuf`"
            );
        }
    } else if let Some(value) = endpoint.strip_prefix(PACKET_SCHEME) {
        (BridgeWireCodec::Json, value)
    } else {
        bail!("unsupported bridge endpoint scheme: {endpoint}")
    };

    if host_port.is_empty() {
        bail!("invalid bridge endpoint: {endpoint}");
    }
    Ok((codec, host_port.to_string()))
}

fn encode_bridge_request(payload: &BridgeRequest, codec: BridgeWireCodec) -> Result<Vec<u8>> {
    match codec {
        BridgeWireCodec::Json => Ok(serde_json::to_vec(payload)?),
        #[cfg(feature = "provider-bridge-protobuf")]
        BridgeWireCodec::Protobuf => protobuf::encode_request(payload),
    }
}

fn decode_bridge_response(codec: BridgeWireCodec, raw: &[u8]) -> Result<BridgeResponse> {
    match codec {
        BridgeWireCodec::Json => Ok(serde_json::from_slice(raw)?),
        #[cfg(feature = "provider-bridge-protobuf")]
        BridgeWireCodec::Protobuf => protobuf::decode_response(raw),
    }
}

fn error_message_from_payload(payload: &BridgeErrorBody) -> Option<String> {
    match payload {
        BridgeErrorBody::Message { message } => (!message.is_empty()).then(|| message.clone()),
        BridgeErrorBody::Text(message) => (!message.is_empty()).then(|| message.clone()),
        BridgeErrorBody::Json(value) => {
            if let Some(message) = value
                .get("message")
                .and_then(serde_json::Value::as_str)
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
            if tool_call.function.name.is_empty() {
                return None;
            }

            let arguments = serde_json::from_str(&tool_call.function.arguments)
                .unwrap_or_else(|_| serde_json::json!({}));
            Some(ToolCall {
                id: tool_call.id.clone(),
                name: tool_call.function.name.clone(),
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

#[cfg(feature = "provider-bridge-protobuf")]
mod protobuf {
    use anyhow::{Context, Result, anyhow};
    use prost::Message;

    use super::*;

    #[derive(Clone, PartialEq, Message)]
    struct BridgeRequestPb {
        #[prost(string, tag = "1")]
        model: String,
        #[prost(string, repeated, tag = "2")]
        messages_json: Vec<String>,
        #[prost(message, repeated, tag = "3")]
        tools: Vec<BridgeRequestToolPb>,
    }

    #[derive(Clone, PartialEq, Message)]
    struct BridgeRequestToolPb {
        #[prost(string, tag = "1")]
        tool_type: String,
        #[prost(message, optional, tag = "2")]
        function: Option<BridgeRequestFunctionPb>,
    }

    #[derive(Clone, PartialEq, Message)]
    struct BridgeRequestFunctionPb {
        #[prost(string, tag = "1")]
        name: String,
        #[prost(string, tag = "2")]
        description: String,
        #[prost(string, tag = "3")]
        parameters_json: String,
        #[prost(bool, tag = "4")]
        strict: bool,
    }

    #[derive(Clone, PartialEq, Message)]
    struct BridgeResponsePb {
        #[prost(oneof = "bridge_response_pb::Payload", tags = "1, 2")]
        payload: Option<bridge_response_pb::Payload>,
    }

    mod bridge_response_pb {
        use prost::Oneof;

        #[derive(Clone, PartialEq, Oneof)]
        pub enum Payload {
            #[prost(message, tag = "1")]
            Error(super::BridgeErrorPayloadPb),
            #[prost(message, tag = "2")]
            Completion(super::BridgeCompletionPayloadPb),
        }
    }

    #[derive(Clone, PartialEq, Message)]
    struct BridgeErrorPayloadPb {
        #[prost(string, tag = "1")]
        message: String,
    }

    #[derive(Clone, PartialEq, Message)]
    struct BridgeCompletionPayloadPb {
        #[prost(message, repeated, tag = "1")]
        choices: Vec<BridgeChoicePb>,
        #[prost(message, optional, tag = "2")]
        usage: Option<BridgeUsagePb>,
    }

    #[derive(Clone, PartialEq, Message)]
    struct BridgeChoicePb {
        #[prost(message, optional, tag = "1")]
        message: Option<BridgeAssistantMessagePb>,
        #[prost(string, optional, tag = "2")]
        finish_reason: Option<String>,
    }

    #[derive(Clone, PartialEq, Message)]
    struct BridgeAssistantMessagePb {
        #[prost(string, optional, tag = "1")]
        content: Option<String>,
        #[prost(message, repeated, tag = "2")]
        tool_calls: Vec<BridgeToolCallPb>,
    }

    #[derive(Clone, PartialEq, Message)]
    struct BridgeToolCallPb {
        #[prost(string, tag = "1")]
        id: String,
        #[prost(string, tag = "2")]
        call_type: String,
        #[prost(message, optional, tag = "3")]
        function: Option<BridgeToolFunctionPb>,
    }

    #[derive(Clone, PartialEq, Message)]
    struct BridgeToolFunctionPb {
        #[prost(string, tag = "1")]
        name: String,
        #[prost(string, tag = "2")]
        arguments: String,
    }

    #[derive(Clone, PartialEq, Message)]
    struct BridgeUsagePb {
        #[prost(uint32, tag = "1")]
        prompt_tokens: u32,
        #[prost(uint32, tag = "2")]
        completion_tokens: u32,
    }

    pub fn encode_request(request: &BridgeRequest) -> Result<Vec<u8>> {
        let pb = BridgeRequestPb {
            model: request.model.clone(),
            messages_json: request
                .messages
                .iter()
                .map(serde_json::to_string)
                .collect::<Result<Vec<String>, serde_json::Error>>()?,
            tools: request
                .tools
                .iter()
                .map(|tool| BridgeRequestToolPb {
                    tool_type: tool.tool_type.clone(),
                    function: Some(BridgeRequestFunctionPb {
                        name: tool.function.name.clone(),
                        description: tool.function.description.clone(),
                        parameters_json: tool.function.parameters.to_string(),
                        strict: tool.function.strict,
                    }),
                })
                .collect(),
        };
        Ok(pb.encode_to_vec())
    }

    pub fn decode_response(raw: &[u8]) -> Result<BridgeResponse> {
        let pb = BridgeResponsePb::decode(raw).context("invalid response protobuf")?;
        let payload = pb
            .payload
            .ok_or_else(|| anyhow!("bridge protobuf response missing payload"))?;

        let payload = match payload {
            bridge_response_pb::Payload::Error(err) => {
                BridgeResponsePayload::Error(BridgeErrorPayload {
                    error: BridgeErrorBody::Message {
                        message: err.message,
                    },
                })
            },
            bridge_response_pb::Payload::Completion(done) => {
                let choices = done
                    .choices
                    .into_iter()
                    .map(|choice| {
                        let message = choice
                            .message
                            .ok_or_else(|| anyhow!("protobuf completion missing message"))?;
                        let tool_calls = message
                            .tool_calls
                            .into_iter()
                            .map(|tool| {
                                let function = tool.function.ok_or_else(|| {
                                    anyhow!("protobuf tool call missing function")
                                })?;
                                Ok(BridgeToolCall {
                                    id: tool.id,
                                    call_type: tool.call_type,
                                    function: BridgeToolCallFunction {
                                        name: function.name,
                                        arguments: function.arguments,
                                    },
                                })
                            })
                            .collect::<Result<Vec<BridgeToolCall>>>()?;

                        Ok(BridgeChoice {
                            message: BridgeAssistantMessage {
                                content: message.content,
                                tool_calls,
                            },
                            finish_reason: choice.finish_reason,
                        })
                    })
                    .collect::<Result<Vec<BridgeChoice>>>()?;

                let usage = done.usage.unwrap_or(BridgeUsagePb {
                    prompt_tokens: 0,
                    completion_tokens: 0,
                });

                BridgeResponsePayload::Completion(BridgeCompletionPayload {
                    choices,
                    usage: BridgeUsage {
                        prompt_tokens: usage.prompt_tokens,
                        completion_tokens: usage.completion_tokens,
                    },
                })
            },
        };

        Ok(BridgeResponse { payload })
    }

    #[test]
    fn protobuf_encode_decode_smoke() {
        let request = BridgeRequest {
            model: "gpt-5.2".to_string(),
            messages: vec![serde_json::json!({"role":"user","content":"hello"})],
            tools: vec![BridgeRequestTool {
                tool_type: "function".to_string(),
                function: BridgeRequestFunction {
                    name: "echo".to_string(),
                    description: "Echo input".to_string(),
                    parameters: serde_json::json!({"type":"object"}),
                    strict: false,
                },
            }],
        };
        let encoded = encode_request(&request).expect("request should encode");
        assert!(!encoded.is_empty());

        let response_pb = BridgeResponsePb {
            payload: Some(bridge_response_pb::Payload::Error(BridgeErrorPayloadPb {
                message: "upstream unavailable".to_string(),
            })),
        };
        let decoded =
            decode_response(&response_pb.encode_to_vec()).expect("response should decode");
        match decoded.payload {
            BridgeResponsePayload::Error(err) => match err.error {
                BridgeErrorBody::Message { message } => {
                    assert_eq!(message, "upstream unavailable");
                },
                _ => panic!("expected message error body"),
            },
            BridgeResponsePayload::Completion(_) => panic!("expected error response"),
        }
    }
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
        BridgeToolCall, BridgeToolCallFunction, BridgeTransport, BridgeUsage, BridgeWireCodec,
        error_message_from_payload, parse_endpoint,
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
    fn parse_endpoint_supports_supported_schemes() {
        assert_eq!(
            parse_endpoint("packet://127.0.0.1:7333").unwrap(),
            (BridgeWireCodec::Json, "127.0.0.1:7333".to_string())
        );
        assert_eq!(
            parse_endpoint("packet+json://127.0.0.1:7333").unwrap(),
            (BridgeWireCodec::Json, "127.0.0.1:7333".to_string())
        );
    }

    #[test]
    fn parse_endpoint_rejects_empty() {
        let err = parse_endpoint("").unwrap_err();
        assert!(err.to_string().contains("cannot be empty"));
    }

    #[test]
    fn parse_endpoint_rejects_non_packet_scheme() {
        let err = parse_endpoint("127.0.0.1:7333").unwrap_err();
        assert!(
            err.to_string()
                .contains("unsupported bridge endpoint scheme")
        );
    }

    #[cfg(feature = "provider-bridge-protobuf")]
    #[test]
    fn parse_endpoint_supports_protobuf_scheme() {
        assert_eq!(
            parse_endpoint("packet+protobuf://127.0.0.1:7333").unwrap(),
            (BridgeWireCodec::Protobuf, "127.0.0.1:7333".to_string())
        );
        assert_eq!(
            parse_endpoint("packet+proto://127.0.0.1:7333").unwrap(),
            (BridgeWireCodec::Protobuf, "127.0.0.1:7333".to_string())
        );
    }

    #[cfg(not(feature = "provider-bridge-protobuf"))]
    #[test]
    fn parse_endpoint_rejects_protobuf_scheme_when_disabled() {
        let err = parse_endpoint("packet+protobuf://127.0.0.1:7333").unwrap_err();
        assert!(
            err.to_string()
                .contains("protobuf bridge codec is not enabled")
        );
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
