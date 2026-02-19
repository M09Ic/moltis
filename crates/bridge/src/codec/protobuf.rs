use anyhow::{Context, Result};
use prost::Message;
use serde_json::Value;

use crate::{
    codec::BridgeCodec,
    protocol::{
        PacketPayload, PacketRequest, PacketRequestFunction, PacketRequestTool, PacketResponse,
    },
};

pub struct ProtobufBridgeCodec;

#[derive(Clone, PartialEq, Message)]
struct PacketRequestPb {
    #[prost(string, optional, tag = "1")]
    provider: Option<String>,
    #[prost(string, tag = "2")]
    model: String,
    #[prost(string, repeated, tag = "3")]
    messages_json: Vec<String>,
    #[prost(message, repeated, tag = "4")]
    tools: Vec<PacketRequestToolPb>,
}

#[derive(Clone, PartialEq, Message)]
struct PacketRequestToolPb {
    #[prost(string, tag = "1")]
    tool_type: String,
    #[prost(message, optional, tag = "2")]
    function: Option<PacketRequestFunctionPb>,
}

#[derive(Clone, PartialEq, Message)]
struct PacketRequestFunctionPb {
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
struct PacketResponsePb {
    #[prost(oneof = "packet_response_pb::Payload", tags = "1, 2")]
    payload: Option<packet_response_pb::Payload>,
}

mod packet_response_pb {
    use prost::Oneof;

    #[derive(Clone, PartialEq, Oneof)]
    pub enum Payload {
        #[prost(message, tag = "1")]
        Error(super::PacketErrorPayloadPb),
        #[prost(message, tag = "2")]
        Completion(super::PacketCompletionPayloadPb),
    }
}

#[derive(Clone, PartialEq, Message)]
struct PacketErrorPayloadPb {
    #[prost(string, tag = "1")]
    message: String,
}

#[derive(Clone, PartialEq, Message)]
struct PacketCompletionPayloadPb {
    #[prost(message, repeated, tag = "1")]
    choices: Vec<PacketChoicePb>,
    #[prost(message, optional, tag = "2")]
    usage: Option<PacketUsagePb>,
}

#[derive(Clone, PartialEq, Message)]
struct PacketChoicePb {
    #[prost(message, optional, tag = "1")]
    message: Option<PacketAssistantMessagePb>,
    #[prost(string, tag = "2")]
    finish_reason: String,
}

#[derive(Clone, PartialEq, Message)]
struct PacketAssistantMessagePb {
    #[prost(string, tag = "1")]
    content: String,
    #[prost(message, repeated, tag = "2")]
    tool_calls: Vec<PacketToolCallPb>,
}

#[derive(Clone, PartialEq, Message)]
struct PacketToolCallPb {
    #[prost(string, tag = "1")]
    id: String,
    #[prost(string, tag = "2")]
    call_type: String,
    #[prost(message, optional, tag = "3")]
    function: Option<PacketToolFunctionPb>,
}

#[derive(Clone, PartialEq, Message)]
struct PacketToolFunctionPb {
    #[prost(string, tag = "1")]
    name: String,
    #[prost(string, tag = "2")]
    arguments: String,
}

#[derive(Clone, PartialEq, Message)]
struct PacketUsagePb {
    #[prost(uint32, tag = "1")]
    prompt_tokens: u32,
    #[prost(uint32, tag = "2")]
    completion_tokens: u32,
}

impl BridgeCodec for ProtobufBridgeCodec {
    fn name(&self) -> &'static str {
        "protobuf"
    }

    fn decode_request(&self, raw: &[u8]) -> Result<PacketRequest> {
        let pb = PacketRequestPb::decode(raw).context("invalid request protobuf")?;
        request_from_pb(pb)
    }

    fn encode_response(&self, response: &PacketResponse) -> Result<Vec<u8>> {
        let pb = response_to_pb(response);
        Ok(pb.encode_to_vec())
    }
}

fn request_from_pb(pb: PacketRequestPb) -> Result<PacketRequest> {
    let messages = pb
        .messages_json
        .into_iter()
        .map(|raw| {
            serde_json::from_str(&raw)
                .with_context(|| format!("invalid protobuf request message JSON: {raw}"))
        })
        .collect::<Result<Vec<Value>>>()?;

    let tools = pb
        .tools
        .into_iter()
        .map(|tool| -> Result<PacketRequestTool> {
            let function = tool
                .function
                .ok_or_else(|| anyhow::anyhow!("protobuf request tool missing function"))?;
            let parameters = parse_json(&function.parameters_json)?;
            Ok(PacketRequestTool {
                tool_type: tool.tool_type,
                function: PacketRequestFunction {
                    name: function.name,
                    description: function.description,
                    parameters,
                    strict: function.strict,
                },
            })
        })
        .collect::<Result<Vec<PacketRequestTool>>>()?;

    Ok(PacketRequest {
        provider: pb.provider,
        model: pb.model,
        messages,
        tools,
    })
}

fn response_to_pb(response: &PacketResponse) -> PacketResponsePb {
    let payload = match &response.payload {
        PacketPayload::Error(err) => packet_response_pb::Payload::Error(PacketErrorPayloadPb {
            message: err.error.message.clone(),
        }),
        PacketPayload::Completion(done) => {
            packet_response_pb::Payload::Completion(PacketCompletionPayloadPb {
                choices: done
                    .choices
                    .iter()
                    .map(|choice| PacketChoicePb {
                        message: Some(PacketAssistantMessagePb {
                            content: choice.message.content.clone(),
                            tool_calls: choice
                                .message
                                .tool_calls
                                .iter()
                                .map(|tool_call| PacketToolCallPb {
                                    id: tool_call.id.clone(),
                                    call_type: tool_call.call_type.clone(),
                                    function: Some(PacketToolFunctionPb {
                                        name: tool_call.function.name.clone(),
                                        arguments: tool_call.function.arguments.clone(),
                                    }),
                                })
                                .collect(),
                        }),
                        finish_reason: choice.finish_reason.clone(),
                    })
                    .collect(),
                usage: Some(PacketUsagePb {
                    prompt_tokens: done.usage.prompt_tokens,
                    completion_tokens: done.usage.completion_tokens,
                }),
            })
        },
    };

    PacketResponsePb {
        payload: Some(payload),
    }
}

fn parse_json(raw: &str) -> Result<Value> {
    serde_json::from_str(raw).with_context(|| format!("invalid protobuf JSON payload: {raw}"))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use crate::protocol::{PacketError, PacketErrorPayload};

    #[test]
    fn protobuf_roundtrip_request_and_response() {
        let request = PacketRequest {
            provider: Some("openai".to_string()),
            model: "gpt-5.2".to_string(),
            messages: vec![serde_json::json!({"role":"user","content":"hello"})],
            tools: vec![PacketRequestTool {
                tool_type: "function".to_string(),
                function: PacketRequestFunction {
                    name: "echo".to_string(),
                    description: "Echo input".to_string(),
                    parameters: serde_json::json!({"type":"object"}),
                    strict: false,
                },
            }],
        };

        let request_pb = PacketRequestPb {
            provider: request.provider.clone(),
            model: request.model.clone(),
            messages_json: request
                .messages
                .iter()
                .map(|value| serde_json::to_string(value).expect("message should serialize"))
                .collect(),
            tools: request
                .tools
                .iter()
                .map(|tool| PacketRequestToolPb {
                    tool_type: tool.tool_type.clone(),
                    function: Some(PacketRequestFunctionPb {
                        name: tool.function.name.clone(),
                        description: tool.function.description.clone(),
                        parameters_json: tool.function.parameters.to_string(),
                        strict: tool.function.strict,
                    }),
                })
                .collect(),
        };
        let encoded = request_pb.encode_to_vec();
        let decoded =
            request_from_pb(PacketRequestPb::decode(encoded.as_slice()).unwrap()).unwrap();
        assert_eq!(decoded.model, request.model);
        assert_eq!(decoded.provider, request.provider);
        assert_eq!(decoded.messages, request.messages);

        let response = PacketResponse {
            payload: PacketPayload::Error(PacketErrorPayload {
                error: PacketError {
                    message: "upstream unavailable".to_string(),
                },
            }),
        };
        let encoded_response = response_to_pb(&response).encode_to_vec();
        let decoded_response = PacketResponsePb::decode(encoded_response.as_slice())
            .expect("response protobuf should decode");
        let payload = decoded_response.payload.expect("payload should exist");
        match payload {
            packet_response_pb::Payload::Error(err) => {
                assert_eq!(err.message, "upstream unavailable");
            },
            packet_response_pb::Payload::Completion(_) => {
                panic!("expected error payload");
            },
        }
    }
}
