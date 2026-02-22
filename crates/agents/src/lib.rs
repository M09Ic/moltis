//! LLM agent runtime: model selection, prompt building, tool execution, streaming.

// FFI wrappers for llama-cpp-2 require unsafe Send/Sync impls when local-llm feature is enabled.
#![cfg_attr(feature = "local-llm", allow(unsafe_code))]
// Edition 2021 needs the feature gate for `if let ... && ...` chains used throughout.
#![feature(let_chains)]

#[cfg(feature = "full")]
pub mod auth_profiles;
#[cfg(feature = "full")]
pub mod memory_writer;
pub mod model;
#[cfg(feature = "full")]
pub mod multimodal;
#[cfg(feature = "config")]
pub mod prompt;

// Full providers module (provider registry + all provider submodules)
#[cfg(feature = "full")]
pub mod providers;

// Minimal providers module: only bridge + openai_compat when full is not enabled
#[cfg(not(feature = "full"))]
pub mod providers {
    #[cfg(feature = "provider-bridge")]
    pub mod bridge;
    pub mod openai_compat;
}

pub mod runner;
pub use {
    model::{ChatMessage, ContentPart, UserContent},
    runner::AgentRunError,
};
#[cfg(feature = "full")]
pub mod provider_chain;
#[cfg(feature = "full")]
pub mod silent_turn;
#[cfg(feature = "skills")]
pub mod skills;
pub mod tool_registry;
