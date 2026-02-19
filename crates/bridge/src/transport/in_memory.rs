use anyhow::{Result, anyhow};
use async_trait::async_trait;
use tokio::{io::duplex, sync::mpsc};

use super::{BoxBridgeChannel, BridgeAcceptor, BridgeChannel, PeerLabel};

type InMemoryItem = (BoxBridgeChannel, PeerLabel);

#[derive(Clone)]
pub struct InMemoryBridgeConnector {
    tx: mpsc::Sender<InMemoryItem>,
}

impl InMemoryBridgeConnector {
    pub async fn attach_channel<T>(&self, channel: T, peer: PeerLabel) -> Result<()>
    where
        T: BridgeChannel + 'static,
    {
        self.attach_boxed(Box::new(channel), peer).await
    }

    pub async fn attach_boxed(&self, channel: BoxBridgeChannel, peer: PeerLabel) -> Result<()> {
        self.tx
            .send((channel, peer))
            .await
            .map_err(|_| anyhow!("failed to attach in-memory bridge channel"))
    }

    pub async fn open_duplex(
        &self,
        peer: PeerLabel,
        buffer_size: usize,
    ) -> Result<BoxBridgeChannel> {
        let (client, server) = duplex(buffer_size);
        self.attach_channel(server, peer).await?;
        Ok(Box::new(client))
    }
}

pub struct InMemoryBridgeAcceptor {
    rx: mpsc::Receiver<InMemoryItem>,
}

impl InMemoryBridgeAcceptor {
    #[must_use]
    pub fn bounded(capacity: usize) -> (InMemoryBridgeConnector, Self) {
        let (tx, rx) = mpsc::channel(capacity);
        (InMemoryBridgeConnector { tx }, Self { rx })
    }
}

#[async_trait]
impl BridgeAcceptor for InMemoryBridgeAcceptor {
    async fn accept(&mut self) -> Result<(BoxBridgeChannel, PeerLabel)> {
        self.rx
            .recv()
            .await
            .ok_or_else(|| anyhow!("in-memory bridge channel closed"))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    use super::InMemoryBridgeAcceptor;
    use crate::transport::{BridgeAcceptor, PeerLabel};

    #[tokio::test]
    async fn in_memory_acceptor_accepts_duplex_channel() {
        let (connector, mut acceptor) = InMemoryBridgeAcceptor::bounded(2);
        let mut client = connector
            .open_duplex(PeerLabel::new("in-memory-test"), 1024)
            .await
            .unwrap();

        let server = tokio::spawn(async move {
            let (mut channel, peer) = acceptor.accept().await.unwrap();
            let mut payload = [0u8; 4];
            channel.read_exact(&mut payload).await.unwrap();
            assert_eq!(&payload, b"ping");
            assert_eq!(peer.to_string(), "in-memory-test");
        });

        client.write_all(b"ping").await.unwrap();
        server.await.unwrap();
    }
}
