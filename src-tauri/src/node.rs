//! Installs Node.js for connectors that run through `npx` (Filesystem, Playwright…).
//! Like the inference engine, it's the official build, downloaded into a folder AlienLink owns:
//! no admin rights, no Homebrew, and it doesn't touch a Node the user installed themselves.

use std::sync::Arc;

use anyhow::{Context, anyhow, bail};
use serde::Deserialize;
use tauri::AppHandle;

use crate::state::AppState;

#[derive(Deserialize)]
struct Release {
    version: String,
    /// `false`, or the LTS codename.
    lts: serde_json::Value,
}

fn platform() -> anyhow::Result<(&'static str, &'static str, &'static str)> {
    let os = if cfg!(target_os = "macos") {
        "darwin"
    } else if cfg!(windows) {
        "win"
    } else {
        "linux"
    };
    let arch = if cfg!(target_arch = "aarch64") {
        "arm64"
    } else if cfg!(target_arch = "x86_64") {
        "x64"
    } else {
        bail!("Node.js has no official build for this CPU ({})", std::env::consts::ARCH);
    };
    let ext = if cfg!(windows) { "zip" } else { "tar.gz" };
    Ok((os, arch, ext))
}

/// Downloads the current LTS release into `~/.alienlink/node`, then reconnects MCP servers so
/// the ones that failed for lack of `npx` start.
pub async fn install(state: Arc<AppState>, app: AppHandle) -> anyhow::Result<String> {
    let node_dir = crate::util::node_dir().context("couldn't find your home folder")?;
    let (os, arch, ext) = platform()?;

    let releases: Vec<Release> = state
        .http
        .get("https://nodejs.org/dist/index.json")
        .send()
        .await?
        .error_for_status()
        .context("couldn't list Node.js releases on nodejs.org")?
        .json()
        .await?;
    let version = releases
        .iter()
        .find(|r| r.lts.is_string())
        .map(|r| r.version.clone())
        .ok_or_else(|| anyhow!("no Node.js LTS release found on nodejs.org"))?;

    let name = format!("node-{version}-{os}-{arch}");
    let url = format!("https://nodejs.org/dist/{version}/{name}.{ext}");
    let total = state.http.head(&url).send().await.ok().and_then(|r| r.content_length());
    let id = format!("node-{version}");
    let cancel = state.downloads.begin(&app, &id, "node", &format!("Node.js {version} (LTS)"), total);

    let result: anyhow::Result<()> = async {
        let tmp = state.tmp_dir();
        let archive = tmp.join(format!("{name}.{ext}"));
        crate::download::fetch_to_file(&state.http, &url, &archive, None, None, &cancel, |n, speed| {
            state.downloads.progress(&app, &id, n, speed)
        })
        .await?;
        state.downloads.update(&app, &id, |p| p.status = "extracting".into());

        let unpacked = tmp.join(&name);
        if unpacked.exists() {
            tokio::fs::remove_dir_all(&unpacked).await?;
        }
        crate::engine::extract(&archive, &tmp).await?;
        let _ = tokio::fs::remove_file(&archive).await;

        if node_dir.exists() {
            tokio::fs::remove_dir_all(&node_dir)
                .await
                .context("couldn't remove the old Node.js (close any connectors using it and try again)")?;
        }
        if let Some(parent) = node_dir.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }
        tokio::fs::rename(&unpacked, &node_dir).await.context("couldn't move Node.js into place")?;

        let exe = if cfg!(windows) { node_dir.join("node.exe") } else { node_dir.join("bin").join("node") };
        if !exe.exists() {
            bail!("node wasn't found in the downloaded build");
        }
        Ok(())
    }
    .await;

    let unit = result.as_ref().map(|_| ()).map_err(|e| anyhow!("{e:#}"));
    state.downloads.finish(&app, &id, &unit);
    result?;

    let cfg = state.settings.read().await.mcp_servers.clone();
    state.mcp.reload(&state.http, cfg).await;
    Ok(format!("Installed Node.js {version}."))
}
