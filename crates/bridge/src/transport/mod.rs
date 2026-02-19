use std::fmt;

use anyhow::Result;
use async_trait::async_trait;
use tokio::io::{AsyncRead, AsyncWrite};

pub trait BridgeChannel: AsyncRead + AsyncWrite + Send + Unpin {}

impl<T> BridgeChannel for T where T: AsyncRead + AsyncWrite + Send + Unpin {}

pub type BoxBridgeChannel = Box<dyn BridgeChannel>;

#[derive(Debug, Clone)]
pub struct PeerLabel(String);

impl PeerLabel {
    #[must_use]
    pub fn new(value: impl Into<String>) -> Self {
        Self(value.into())
    }
}

impl fmt::Display for PeerLabel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

#[async_trait]
pub trait BridgeAcceptor: Send {
    async fn accept(&mut self) -> Result<(BoxBridgeChannel, PeerLabel)>;
}

#[cfg(feature = "transport-in-memory")]
mod in_memory;
#[cfg(feature = "transport-tcp")]
mod tcp;

#[cfg(feature = "transport-in-memory")]
pub use in_memory::{InMemoryBridgeAcceptor, InMemoryBridgeConnector};
#[cfg(feature = "transport-tcp")]
pub use tcp::TcpBridgeAcceptor;
