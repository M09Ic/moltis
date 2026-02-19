use anyhow::{Context, Result};

use crate::{
    codec::BridgeCodec,
    protocol::{PacketRequest, PacketResponse},
};

pub struct JsonBridgeCodec;

impl BridgeCodec for JsonBridgeCodec {
    fn name(&self) -> &'static str {
        "json"
    }

    fn decode_request(&self, raw: &[u8]) -> Result<PacketRequest> {
        serde_json::from_slice(raw).context("invalid request JSON")
    }

    fn encode_response(&self, response: &PacketResponse) -> Result<Vec<u8>> {
        serde_json::to_vec(response).context("failed to serialize response JSON")
    }
}
