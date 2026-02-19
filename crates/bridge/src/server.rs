use std::{path::PathBuf, sync::Arc};

use anyhow::Result;
use moltis_agents::providers::ProviderRegistry;
use tracing::{error, info, warn};

use crate::{
    BridgeConfig,
    channel::{BoxBridgeChannel, BridgeAcceptor, TcpBridgeAcceptor},
    packet_io::{read_packet_bytes, write_packet},
    protocol::{error_response, process_packet},
};

const CONFIG_DIR_ENV: &str = "MOLTIS_CONFIG_DIR";

struct AppState {
    registry: ProviderRegistry,
}

pub async fn run(args: BridgeConfig) -> Result<()> {
    let bind_addr = format!("{}:{}", args.host, args.port);

    apply_config_dir_override_from_env();
    let config = moltis_config::discover_and_load();
    let registry = ProviderRegistry::from_env_with_config(&config.providers);
    let acceptor = TcpBridgeAcceptor::bind(&bind_addr).await?;
    info!(address = %bind_addr, "bridge listening");
    run_with_acceptor(acceptor, registry).await
}

pub async fn run_with_acceptor<A>(mut acceptor: A, registry: ProviderRegistry) -> Result<()>
where
    A: BridgeAcceptor + 'static,
{
    let state = Arc::new(AppState { registry });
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
    let config_dir = config_dir.trim();
    if config_dir.is_empty() {
        return;
    }
    moltis_config::set_config_dir(PathBuf::from(config_dir));
}

async fn handle_connection(mut stream: BoxBridgeChannel, state: Arc<AppState>) -> Result<()> {
    let request_bytes = read_packet_bytes(&mut stream).await?;
    let response_payload = match process_packet(&request_bytes, &state.registry).await {
        Ok(payload) => payload,
        Err(err) => {
            error!(error = %err, "packet request processing failed");
            error_response(format!("{err:#}"))
        },
    };
    write_packet(&mut stream, &response_payload).await?;
    Ok(())
}
