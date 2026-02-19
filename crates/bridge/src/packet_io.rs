use anyhow::{Context, Result, anyhow, bail};
use serde::{Serialize, de::DeserializeOwned};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

const MAX_PACKET_BYTES: usize = 8 * 1024 * 1024;

pub async fn read_packet_bytes(stream: &mut (impl AsyncRead + Unpin)) -> Result<Vec<u8>> {
    let mut len_buf = [0u8; 4];
    stream
        .read_exact(&mut len_buf)
        .await
        .context("failed to read frame header")?;

    let packet_len = u32::from_be_bytes(len_buf) as usize;
    if packet_len == 0 || packet_len > MAX_PACKET_BYTES {
        bail!("invalid frame size: {packet_len}");
    }

    let mut payload = vec![0u8; packet_len];
    stream
        .read_exact(&mut payload)
        .await
        .context("failed to read frame payload")?;
    Ok(payload)
}

pub async fn read_packet<T>(stream: &mut (impl AsyncRead + Unpin)) -> Result<T>
where
    T: DeserializeOwned,
{
    let raw = read_packet_bytes(stream).await?;
    serde_json::from_slice(&raw).context("failed to deserialize packet payload")
}

pub async fn write_packet<T>(stream: &mut (impl AsyncWrite + Unpin), payload: &T) -> Result<()>
where
    T: Serialize,
{
    let encoded = serde_json::to_vec(payload)?;
    write_packet_bytes(stream, &encoded).await
}

pub async fn write_packet_bytes(
    stream: &mut (impl AsyncWrite + Unpin),
    payload: &[u8],
) -> Result<()> {
    let encoded_len = payload.len();
    if encoded_len == 0 || encoded_len > MAX_PACKET_BYTES {
        bail!("response payload size out of range: {encoded_len}");
    }

    let len = u32::try_from(encoded_len).map_err(|_| anyhow!("payload too large"))?;
    stream.write_all(&len.to_be_bytes()).await?;
    stream.write_all(payload).await?;
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use serde::{Deserialize, Serialize};
    use tokio::{
        io::AsyncWriteExt,
        net::{TcpListener, TcpStream},
    };

    use super::{MAX_PACKET_BYTES, read_packet, read_packet_bytes, write_packet};

    #[derive(Debug, Serialize, Deserialize, PartialEq, Eq)]
    struct TestPacket {
        ok: bool,
    }

    async fn tcp_pair() -> (TcpStream, TcpStream) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let client_task = tokio::spawn(async move { TcpStream::connect(addr).await.unwrap() });
        let (server, _) = listener.accept().await.unwrap();
        let client = client_task.await.unwrap();
        (client, server)
    }

    #[tokio::test]
    async fn packet_read_write_roundtrip() {
        let (mut client, mut server) = tcp_pair().await;
        let payload = TestPacket { ok: true };

        let writer = tokio::spawn(async move {
            write_packet(&mut client, &payload).await.unwrap();
        });

        let decoded: TestPacket = read_packet(&mut server).await.unwrap();
        writer.await.unwrap();
        assert_eq!(decoded, TestPacket { ok: true });
    }

    #[tokio::test]
    async fn read_packet_rejects_zero_size() {
        let (mut client, mut server) = tcp_pair().await;
        client.write_all(&0u32.to_be_bytes()).await.unwrap();

        let err = read_packet_bytes(&mut server).await.unwrap_err();
        assert!(err.to_string().contains("invalid frame size"));
    }

    #[tokio::test]
    async fn read_packet_rejects_oversized_frame() {
        let (mut client, mut server) = tcp_pair().await;
        let oversized = (MAX_PACKET_BYTES + 1) as u32;
        client.write_all(&oversized.to_be_bytes()).await.unwrap();

        let err = read_packet_bytes(&mut server).await.unwrap_err();
        assert!(err.to_string().contains("invalid frame size"));
    }
}
