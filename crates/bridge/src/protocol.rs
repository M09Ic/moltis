use std::sync::Arc;

use anyhow::{Context, Result, anyhow, bail};
use moltis_agents::{
    model::{CompletionResponse, LlmProvider, values_to_chat_messages},
    providers::{ProviderRegistry, namespaced_model_id, raw_model_id},
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tracing::debug;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PacketRequest {
    #[serde(default)]
    pub provider: Option<String>,
    pub model: String,
    #[serde(default)]
    pub messages: Vec<Value>,
    #[serde(default)]
    pub tools: Vec<PacketRequestTool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PacketRequestTool {
    #[serde(default)]
    pub function: Option<PacketRequestFunction>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub parameters: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PacketRequestFunction {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub parameters: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PacketResponse {
    pub payload: PacketPayload,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum PacketPayload {
    Error(PacketErrorPayload),
    Completion(PacketCompletionPayload),
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PacketErrorPayload {
    pub error: PacketError,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PacketError {
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PacketCompletionPayload {
    pub choices: Vec<PacketChoice>,
    pub usage: PacketUsage,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PacketChoice {
    pub message: PacketAssistantMessage,
    pub finish_reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PacketAssistantMessage {
    pub content: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<PacketToolCall>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PacketToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub call_type: String,
    pub function: PacketToolFunction,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PacketToolFunction {
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
pub struct PacketUsage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
}

pub async fn process_packet(raw: &[u8], registry: &ProviderRegistry) -> Result<PacketResponse> {
    let request: PacketRequest = serde_json::from_slice(raw).context("invalid request JSON")?;
    if request.messages.is_empty() {
        bail!("request missing messages");
    }

    let (provider_hint, model) =
        resolve_provider_and_model(request.provider.as_deref(), &request.model)?;

    debug!(
        provider = provider_hint.as_deref().unwrap_or("<auto>"),
        model = %model,
        "dispatching packet request to agents provider"
    );

    let upstream = resolve_registry_provider(registry, provider_hint.as_deref(), &model)?;
    let messages = values_to_chat_messages(&request.messages);
    let tools = normalize_request_tools(&request.tools);
    let completion = upstream
        .complete(&messages, &tools)
        .await
        .context("upstream provider completion failed")?;

    Ok(completion_to_response(completion))
}

pub fn error_response(message: String) -> PacketResponse {
    PacketResponse {
        payload: PacketPayload::Error(PacketErrorPayload {
            error: PacketError { message },
        }),
    }
}

fn resolve_provider_and_model(
    explicit_provider: Option<&str>,
    model: &str,
) -> Result<(Option<String>, String)> {
    let raw_model = model.trim();
    if raw_model.is_empty() {
        bail!("request missing model");
    }

    if let Some(provider_name) = explicit_provider {
        let provider = normalize_provider_name(provider_name);
        if provider.is_empty() {
            bail!("provider cannot be empty");
        }
        return Ok((Some(provider), raw_model.to_string()));
    }

    if let Some((prefix, model_id)) = raw_model.split_once("::") {
        let provider = normalize_provider_name(prefix);
        let model_id = model_id.trim();
        if provider.is_empty() || model_id.is_empty() {
            bail!("invalid provider routing model: {model}");
        }
        return Ok((Some(provider), model_id.to_string()));
    }

    Ok((None, raw_model.to_string()))
}

fn normalize_provider_name(value: &str) -> String {
    value.trim().to_ascii_lowercase()
}

fn resolve_registry_provider(
    registry: &ProviderRegistry,
    provider_hint: Option<&str>,
    model: &str,
) -> Result<Arc<dyn LlmProvider>> {
    let raw = raw_model_id(model).trim();
    if raw.is_empty() {
        bail!("request missing model");
    }

    let requested = provider_hint
        .map(|provider| namespaced_model_id(provider, raw))
        .unwrap_or_else(|| raw.to_string());

    registry.get(&requested).ok_or_else(|| {
        if let Some(provider) = provider_hint {
            anyhow!("provider/model not configured: {provider}::{raw}")
        } else {
            anyhow!("model is not configured: {raw}")
        }
    })
}

fn normalize_request_tools(tools: &[PacketRequestTool]) -> Vec<Value> {
    tools
        .iter()
        .filter_map(|tool| {
            let function = tool.function.as_ref();
            let name = function
                .and_then(|f| f.name.as_deref())
                .or(tool.name.as_deref())
                .map(str::trim)
                .filter(|name| !name.is_empty())?;

            let description = function
                .and_then(|f| f.description.as_deref())
                .or(tool.description.as_deref())
                .unwrap_or("");

            let parameters = function
                .and_then(|f| f.parameters.clone())
                .or_else(|| tool.parameters.clone())
                .unwrap_or_else(|| serde_json::json!({ "type": "object", "properties": {} }));

            Some(serde_json::json!({
                "name": name,
                "description": description,
                "parameters": parameters,
            }))
        })
        .collect()
}

fn completion_to_response(completion: CompletionResponse) -> PacketResponse {
    let tool_calls: Vec<PacketToolCall> = completion
        .tool_calls
        .iter()
        .map(|tool_call| PacketToolCall {
            id: tool_call.id.clone(),
            call_type: "function".to_string(),
            function: PacketToolFunction {
                name: tool_call.name.clone(),
                arguments: tool_call.arguments.to_string(),
            },
        })
        .collect();

    let finish_reason = if tool_calls.is_empty() {
        "stop".to_string()
    } else {
        "tool_calls".to_string()
    };

    PacketResponse {
        payload: PacketPayload::Completion(PacketCompletionPayload {
            choices: vec![PacketChoice {
                message: PacketAssistantMessage {
                    content: completion.text.unwrap_or_default(),
                    tool_calls,
                },
                finish_reason,
            }],
            usage: PacketUsage {
                prompt_tokens: completion.usage.input_tokens,
                completion_tokens: completion.usage.output_tokens,
            },
        }),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::sync::{Arc, Mutex};

    use async_trait::async_trait;
    use moltis_agents::{
        model::{ChatMessage, CompletionResponse, LlmProvider, StreamEvent, ToolCall, Usage},
        providers::{ModelInfo, ProviderRegistry},
    };
    use tokio_stream::iter;

    use super::{
        PacketPayload, PacketRequestTool, PacketResponse, normalize_request_tools, process_packet,
        resolve_provider_and_model,
    };

    struct TestProvider {
        name: String,
        id: String,
        text: Option<String>,
        tool_calls: Vec<ToolCall>,
        usage: Usage,
        seen_tools: Arc<Mutex<Vec<serde_json::Value>>>,
    }

    #[async_trait]
    impl LlmProvider for TestProvider {
        fn name(&self) -> &str {
            &self.name
        }

        fn id(&self) -> &str {
            &self.id
        }

        async fn complete(
            &self,
            _messages: &[ChatMessage],
            tools: &[serde_json::Value],
        ) -> anyhow::Result<CompletionResponse> {
            *self.seen_tools.lock().unwrap() = tools.to_vec();
            Ok(CompletionResponse {
                text: self.text.clone(),
                tool_calls: self.tool_calls.clone(),
                usage: self.usage.clone(),
            })
        }

        fn stream(
            &self,
            _messages: Vec<ChatMessage>,
        ) -> std::pin::Pin<Box<dyn tokio_stream::Stream<Item = StreamEvent> + Send + '_>> {
            Box::pin(iter(vec![StreamEvent::Error(
                "not implemented".to_string(),
            )]))
        }
    }

    fn registry_with_provider(
        provider_name: &str,
        model_id: &str,
        provider: Arc<dyn LlmProvider>,
    ) -> ProviderRegistry {
        let mut registry = ProviderRegistry::empty();
        registry.register(
            ModelInfo {
                id: model_id.to_string(),
                provider: provider_name.to_string(),
                display_name: model_id.to_string(),
                created_at: None,
            },
            provider,
        );
        registry
    }

    #[test]
    fn resolve_provider_and_model_parses_namespaced_model() {
        let resolved = resolve_provider_and_model(None, "openai::gpt-5.2").unwrap();
        assert_eq!(resolved.0.as_deref(), Some("openai"));
        assert_eq!(resolved.1, "gpt-5.2");
    }

    #[test]
    fn resolve_provider_and_model_prefers_explicit_provider() {
        let resolved = resolve_provider_and_model(Some(" OpenAI "), "gpt-5.2").unwrap();
        assert_eq!(resolved.0.as_deref(), Some("openai"));
        assert_eq!(resolved.1, "gpt-5.2");
    }

    #[test]
    fn resolve_provider_and_model_rejects_empty_model() {
        let err = resolve_provider_and_model(None, "   ").unwrap_err();
        assert!(err.to_string().contains("request missing model"));
    }

    #[test]
    fn normalize_request_tools_accepts_function_and_flat_shape() {
        let tools: Vec<PacketRequestTool> = serde_json::from_value(serde_json::json!([
            {
                "type": "function",
                "function": {
                    "name": "echo",
                    "description": "Echo input",
                    "parameters": {"type": "object", "properties": {"text": {"type": "string"}}}
                }
            },
            {
                "name": "noop",
                "parameters": {"type": "object", "properties": {}}
            },
            {
                "type": "function",
                "function": {
                    "parameters": {"type": "object"}
                }
            }
        ]))
        .unwrap();

        let normalized = normalize_request_tools(&tools);
        assert_eq!(normalized.len(), 2);
        assert_eq!(normalized[0]["name"], "echo");
        assert_eq!(normalized[1]["name"], "noop");
    }

    #[test]
    fn packet_payload_deserializes_error_variant() {
        let response: PacketResponse = serde_json::from_value(serde_json::json!({
            "payload": {
                "error": {
                    "message": "upstream unavailable"
                }
            }
        }))
        .unwrap();

        assert!(matches!(response.payload, PacketPayload::Error(_)));
    }

    #[tokio::test]
    async fn process_packet_roundtrip_with_namespaced_model_and_tools() {
        let seen_tools = Arc::new(Mutex::new(Vec::new()));
        let provider = Arc::new(TestProvider {
            name: "openai".to_string(),
            id: "gpt-5.2".to_string(),
            text: Some("ok".to_string()),
            tool_calls: vec![ToolCall {
                id: "call_1".to_string(),
                name: "echo".to_string(),
                arguments: serde_json::json!({"text":"hello"}),
            }],
            usage: Usage {
                input_tokens: 11,
                output_tokens: 7,
                ..Usage::default()
            },
            seen_tools: Arc::clone(&seen_tools),
        });
        let registry = registry_with_provider("openai", "gpt-5.2", provider);

        let request = serde_json::json!({
            "model": "openai::gpt-5.2",
            "messages": [{"role":"user","content":"hello"}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "echo",
                        "parameters": {"type":"object","properties":{"text":{"type":"string"}}}
                    }
                }
            ]
        });

        let response = process_packet(&serde_json::to_vec(&request).unwrap(), &registry)
            .await
            .unwrap();

        let completion = match response.payload {
            PacketPayload::Completion(payload) => payload,
            PacketPayload::Error(payload) => panic!("unexpected error payload: {payload:?}"),
        };
        assert_eq!(completion.choices[0].finish_reason, "tool_calls");
        assert_eq!(completion.usage.prompt_tokens, 11);
        assert_eq!(completion.usage.completion_tokens, 7);

        let seen = seen_tools.lock().unwrap();
        assert_eq!(seen.len(), 1);
        assert_eq!(seen[0]["name"], "echo");
    }

    #[tokio::test]
    async fn process_packet_requires_messages() {
        let registry = ProviderRegistry::empty();
        let request = serde_json::json!({
            "model": "gpt-5.2",
            "messages": []
        });

        let err = process_packet(&serde_json::to_vec(&request).unwrap(), &registry)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("request missing messages"));
    }

    #[tokio::test]
    async fn process_packet_reports_unconfigured_model() {
        let registry = ProviderRegistry::empty();
        let request = serde_json::json!({
            "model": "openai::gpt-5.2",
            "messages": [{"role":"user","content":"hello"}]
        });

        let err = process_packet(&serde_json::to_vec(&request).unwrap(), &registry)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("provider/model not configured"));
    }
}
