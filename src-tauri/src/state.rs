use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Mutex;

use tokio::sync::{RwLock, oneshot};
use tokio_util::sync::CancellationToken;

use crate::download::Downloads;
use crate::engine::Engine;
use crate::mcp::McpManager;
use crate::settings::{self, Settings};

pub struct AppState {
    pub root: PathBuf,
    pub http: reqwest::Client,
    pub settings: RwLock<Settings>,
    pub engine: Engine,
    pub downloads: Downloads,
    pub mcp: McpManager,
    /// Tool calls waiting for the user's approve/deny (and an optional reason for a deny),
    /// keyed by tool call id.
    pub approvals: Mutex<HashMap<String, oneshot::Sender<(bool, Option<String>)>>>,
    /// Agent runs in progress and how recent ones ended.
    pub runs: crate::runs::Runs,
    /// Round loops of repeating tasks.
    pub loops: crate::schedule::Loops,
    /// Running agent turns, keyed by conversation id.
    pub turns: Mutex<HashMap<String, CancellationToken>>,
    /// Messages the user sent while a turn was running; injected before the next model call.
    pub inbox: Mutex<HashMap<String, Vec<crate::agent::UserInput>>>,
    /// A chat's model request in progress, keyed by conversation id: cancelled when the chat is
    /// switched to another service, so the request goes there at once instead of after it.
    pub switches: Mutex<HashMap<String, CancellationToken>>,
    /// Long-running commands agents started in the background.
    pub tasks: crate::tasks::Tasks,
    /// Local image generation (stable-diffusion.cpp).
    pub images: crate::images::Images,
}

impl AppState {
    pub fn new(root: PathBuf) -> anyhow::Result<Self> {
        for dir in ["models", "engine", "conversations", "tmp"] {
            std::fs::create_dir_all(root.join(dir))?;
        }
        let mut settings = settings::load(&root.join("settings.json"));
        // An API key saved in a Model box by mistake (before that was caught): removed from the file.
        if crate::cloud::clear_keys_from_models(&mut settings) {
            let _ = settings::save(&root.join("settings.json"), &settings);
        }
        let http = reqwest::Client::builder()
            .user_agent(concat!("AlienLink/", env!("CARGO_PKG_VERSION")))
            .connect_timeout(std::time::Duration::from_secs(20))
            .build()?;
        let engine = Engine::new(root.join("engine"));
        engine.set_external(crate::engine::External::from_settings(&settings));
        Ok(Self {
            engine,
            images: crate::images::Images::new(root.clone()),
            root,
            http,
            settings: RwLock::new(settings),
            downloads: Downloads::default(),
            mcp: McpManager::default(),
            approvals: Mutex::new(HashMap::new()),
            runs: crate::runs::Runs::default(),
            loops: crate::schedule::Loops::default(),
            turns: Mutex::new(HashMap::new()),
            inbox: Mutex::new(HashMap::new()),
            switches: Mutex::new(HashMap::new()),
            tasks: crate::tasks::Tasks::default(),
        })
    }

    pub fn settings_file(&self) -> PathBuf {
        self.root.join("settings.json")
    }
    pub fn conversations_dir(&self) -> PathBuf {
        self.root.join("conversations")
    }
    pub fn agents_file(&self) -> PathBuf {
        self.root.join("agents.json")
    }
    pub fn tmp_dir(&self) -> PathBuf {
        self.root.join("tmp")
    }
    pub async fn models_dir(&self) -> PathBuf {
        match self.settings.read().await.models_dir.as_deref() {
            Some(d) if !d.trim().is_empty() => PathBuf::from(d),
            _ => self.root.join("models"),
        }
    }
}
