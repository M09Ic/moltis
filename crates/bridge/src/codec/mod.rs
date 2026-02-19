use std::sync::Arc;

use anyhow::{Result, bail};

use crate::protocol::{PacketRequest, PacketResponse};

pub const BRIDGE_CODEC_ENV: &str = "MOLTIS_BRIDGE_CODEC";

pub trait BridgeCodec: Send + Sync {
    fn name(&self) -> &'static str;
    fn decode_request(&self, raw: &[u8]) -> Result<PacketRequest>;
    fn encode_response(&self, response: &PacketResponse) -> Result<Vec<u8>>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BridgeCodecKind {
    #[cfg(feature = "codec-json")]
    Json,
    #[cfg(feature = "codec-protobuf")]
    Protobuf,
}

impl Default for BridgeCodecKind {
    fn default() -> Self {
        #[cfg(feature = "codec-json")]
        {
            return Self::Json;
        }
        #[cfg(all(not(feature = "codec-json"), feature = "codec-protobuf"))]
        {
            return Self::Protobuf;
        }
        #[cfg(all(not(feature = "codec-json"), not(feature = "codec-protobuf")))]
        {
            compile_error!("at least one bridge codec feature must be enabled");
        }
    }
}

impl BridgeCodecKind {
    pub fn parse(value: &str) -> Result<Self> {
        match value {
            #[cfg(feature = "codec-json")]
            "json" => Ok(Self::Json),
            #[cfg(feature = "codec-protobuf")]
            "protobuf" | "proto" => Ok(Self::Protobuf),
            _ => bail!("unsupported bridge codec: {value}"),
        }
    }

    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            #[cfg(feature = "codec-json")]
            Self::Json => "json",
            #[cfg(feature = "codec-protobuf")]
            Self::Protobuf => "protobuf",
        }
    }

    pub fn boxed(self) -> Arc<dyn BridgeCodec> {
        match self {
            #[cfg(feature = "codec-json")]
            Self::Json => Arc::new(json::JsonBridgeCodec),
            #[cfg(feature = "codec-protobuf")]
            Self::Protobuf => Arc::new(protobuf::ProtobufBridgeCodec),
        }
    }

    pub fn resolve(value: Option<&str>) -> Result<Self> {
        match value {
            Some(raw) => Self::parse(raw),
            None => Ok(Self::default()),
        }
    }
}

#[cfg(feature = "codec-json")]
mod json;
#[cfg(feature = "codec-protobuf")]
mod protobuf;
