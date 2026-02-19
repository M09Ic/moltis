use std::{path::PathBuf, sync::Arc};

use anyhow::Result;
#[cfg(not(feature = "transport-tcp"))]
use anyhow::bail;
use moltis_agents::providers::ProviderRegistry;
use tracing::{error, info, warn};

use crate::{
    BRIDGE_CODEC_ENV, BridgeCodec, BridgeCodecKind, BridgeConfig,
    packet_io::{read_packet_bytes, write_packet_bytes},
    protocol::{error_response, process_request},
    transport::{BoxBridgeChannel, BridgeAcceptor},
};

const CONFIG_DIR_ENV: &str = "MOLTIS_CONFIG_DIR";

struct AppState {
    registry: ProviderRegistry,
    codec: Arc<dyn BridgeCodec>,
}

pub async fn run(args: BridgeConfig) -> Result<()> {
    let bind_addr = format!("{}:{}", args.host, args.port);

    apply_config_dir_override_from_env();
    let config = moltis_config::discover_and_load();
    let registry = ProviderRegistry::from_env_with_config(&config.providers);
    let codec = resolve_codec_from_env(args.codec)?;

    #[cfg(feature = "transport-tcp")]
    {
        let acceptor = crate::transport::TcpBridgeAcceptor::bind(&bind_addr).await?;
        info!(address = %bind_addr, codec = codec.as_str(), "bridge listening");
        return run_with_acceptor_with_codec(acceptor, registry, codec).await;
    }

    #[cfg(not(feature = "transport-tcp"))]
    {
        let _ = (bind_addr, registry, codec);
        bail!("bridge tcp transport is not enabled; rebuild with `moltis-bridge/transport-tcp`");
    }
}

pub async fn run_with_acceptor<A>(acceptor: A, registry: ProviderRegistry) -> Result<()>
where
    A: BridgeAcceptor + 'static,
{
    run_with_acceptor_with_codec(acceptor, registry, BridgeCodecKind::default()).await
}

pub async fn run_with_acceptor_with_codec<A>(
    mut acceptor: A,
    registry: ProviderRegistry,
    codec: BridgeCodecKind,
) -> Result<()>
where
    A: BridgeAcceptor + 'static,
{
    let state = Arc::new(AppState {
        registry,
        codec: codec.boxed(),
    });
    loop {
        let (stream, peer) = acceptor.accept().await?;
        let state = Arc::clone(&state);
        tokio::spawn(async move {
            if let Err(err) = handle_connection(stream, state).await {
                warn!(peer = %peer, error = %err, "bridge connection failed");
            }
        });
    }
}

fn apply_config_dir_override_from_env() {
    let Ok(config_dir) = std::env::var(CONFIG_DIR_ENV) else {
        return;
    };
    if config_dir.is_empty() {
        return;
    }
    moltis_config::set_config_dir(PathBuf::from(config_dir));
}

fn resolve_codec_from_env(default_codec: BridgeCodecKind) -> Result<BridgeCodecKind> {
    let value = std::env::var(BRIDGE_CODEC_ENV)
        .ok()
        .filter(|value| !value.is_empty());

    match value {
        Some(raw) => BridgeCodecKind::parse(&raw),
        None => Ok(default_codec),
    }
}

async fn handle_connection(mut stream: BoxBridgeChannel, state: Arc<AppState>) -> Result<()> {
    let request_bytes = read_packet_bytes(&mut stream).await?;
    let response_payload = match state.codec.decode_request(request_bytes.as_slice()) {
        Ok(request) => match process_request(request, &state.registry).await {
            Ok(payload) => payload,
            Err(err) => {
                error!(error = %err, "packet request processing failed");
                error_response(format!("{err:#}"))
            },
        },
        Err(err) => {
            error!(error = %err, "packet request decoding failed");
            error_response(format!("{err:#}"))
        },
    };
    let encoded_response = state.codec.encode_response(&response_payload)?;
    write_packet_bytes(&mut stream, &encoded_response).await?;
    Ok(())
}
