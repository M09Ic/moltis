use std::net::SocketAddr;

use anyhow::{Context, Result};
use async_trait::async_trait;
use tokio::net::TcpListener;

use super::{BoxBridgeChannel, BridgeAcceptor, PeerLabel};

pub struct TcpBridgeAcceptor {
    listener: TcpListener,
}

impl TcpBridgeAcceptor {
    pub async fn bind(bind_addr: &str) -> Result<Self> {
        let listener = TcpListener::bind(bind_addr)
            .await
            .with_context(|| format!("failed to bind bridge listener on {bind_addr}"))?;
        Ok(Self { listener })
    }

    pub fn local_addr(&self) -> Result<SocketAddr> {
        Ok(self.listener.local_addr()?)
    }
}

#[async_trait]
impl BridgeAcceptor for TcpBridgeAcceptor {
    async fn accept(&mut self) -> Result<(BoxBridgeChannel, PeerLabel)> {
        let (stream, peer_addr) = self.listener.accept().await?;
        Ok((Box::new(stream), PeerLabel::new(peer_addr.to_string())))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use tokio::{
        io::{AsyncReadExt, AsyncWriteExt},
        net::TcpStream,
    };

    use super::TcpBridgeAcceptor;
    use crate::transport::BridgeAcceptor;

    #[tokio::test]
    async fn tcp_acceptor_accepts_connection() {
        let mut acceptor = TcpBridgeAcceptor::bind("127.0.0.1:0").await.unwrap();
        let addr = acceptor.local_addr().unwrap();

        let client = tokio::spawn(async move {
            let mut stream = TcpStream::connect(addr).await.unwrap();
            stream.write_all(b"ping").await.unwrap();
        });

        let (mut channel, peer) = acceptor.accept().await.unwrap();
        let mut payload = [0u8; 4];
        channel.read_exact(&mut payload).await.unwrap();

        assert_eq!(&payload, b"ping");
        assert!(!peer.to_string().is_empty());
        client.await.unwrap();
    }
}
