mod codec;
mod config;
mod packet_io;
mod protocol;
mod server;
mod transport;

pub use codec::{BRIDGE_CODEC_ENV, BridgeCodec, BridgeCodecKind};
pub use config::{BridgeConfig, DEFAULT_BIND_HOST, DEFAULT_BIND_PORT};
pub use server::{run, run_with_acceptor, run_with_acceptor_with_codec};
#[cfg(feature = "transport-tcp")]
pub use transport::TcpBridgeAcceptor;
pub use transport::{BoxBridgeChannel, BridgeAcceptor, BridgeChannel, PeerLabel};
#[cfg(feature = "transport-in-memory")]
pub use transport::{InMemoryBridgeAcceptor, InMemoryBridgeConnector};
