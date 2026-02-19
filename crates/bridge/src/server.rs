use std::{path::PathBuf, sync::Arc};

use anyhow::{Context, Result};
use moltis_agents::providers::ProviderRegistry;
use tokio::net::{TcpListener, TcpStream};
use tracing::{error, info, warn};

use crate::{
    BridgeConfig,
    packet_io::{read_packet, write_packet_json},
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
    let state = Arc::new(AppState { registry });

    let listener = TcpListener::bind(&bind_addr)
        .await
        .with_context(|| format!("failed to bind bridge listener on {bind_addr}"))?;

    info!(address = %bind_addr, "bridge listening");

    loop {
        let (stream, peer_addr) = listener.accept().await?;
        let state = Arc::clone(&state);
        tokio::spawn(async move {
            if let Err(err) = handle_connection(stream, state).await {
                warn!(peer = %peer_addr, error = %err, "bridge connection failed");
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

async fn handle_connection(mut stream: TcpStream, state: Arc<AppState>) -> Result<()> {
    let request_bytes = read_packet(&mut stream).await?;
    let response_payload = match process_packet(&request_bytes, &state.registry).await {
        Ok(payload) => payload,
        Err(err) => {
            error!(error = %err, "packet request processing failed");
            error_response(format!("{err:#}"))
        },
    };
    write_packet_json(&mut stream, &response_payload).await?;
    Ok(())
}
