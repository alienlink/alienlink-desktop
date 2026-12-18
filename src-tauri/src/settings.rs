use std::collections::HashMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(default, rename_all = "camelCase")]
pub struct Settings {
    /// "auto" | "cuda" | "vulkan" | "cpu"
    pub engine_backend: String,
    /// Layers to offload to the GPU; -1 means auto: as many as fit, the rest in RAM.
    pub gpu_layers: i32,
    /// Context window in tokens; 0 = Auto, the largest that fits next to the model (see `fit`).
    pub ctx_size: u32,
    pub threads: Option<u32>,
    /// Extra command-line arguments appended to llama-server.
    pub extra_args: String,
    /// Overrides where GGUF models are stored.
    pub models_dir: Option<String>,
    pub hf_token: Option<String>,
    /// Model loaded automatically when a chat needs one and none is running.
    pub default_model: Option<String>,
    /// Load `default_model` as soon as the app starts, so the first message doesn't wait.
    pub auto_load_model: bool,
    /// Store the context (KV cache) as 8-bit q8_0 instead of 16-bit: half the memory, so about
    /// twice the context fits, with very little quality loss. On by default on Macs.
    pub kv_cache_q8: bool,
    /// Use a model's built-in multi-token prediction (MTP) layers, when it has them, to write
    /// several tokens per pass (`--spec-type draft-mtp`). On by default; a drafter downloaded with
    /// the model is used instead when there is one.
    pub mtp: bool,
    /// Flash attention: "auto" (llama.cpp decides), "on" or "off" (`-fa`).
    pub flash_attn: String,
    /// Tokens of a prompt read per GPU pass (`-ub`); 0 = llama.cpp's default (512). Bigger reads
    /// long prompts faster on a GPU, using more memory.
    pub prompt_batch: u32,
    /// How replies are sampled: temperature, top-p and the rest, sent with every request.
    pub sampling: Sampling,
    pub max_agent_steps: u32,
    /// What agents' web_search uses: "duckduckgo" (no key) | "serper" (Google results) | "brave" |
    /// "tavily" | "searxng".
    pub search_provider: String,
    /// API key for Serper, Brave Search or Tavily.
    pub search_api_key: Option<String>,
    /// Address of a SearXNG instance (its JSON output must be enabled).
    pub searxng_url: Option<String>,
    /// Where the user is, as they typed it (e.g. "Chisinau, Moldova"). Empty (the default): agents
    /// find it themselves with get_location, from the internet connection, with no setup.
    pub location: String,
    pub mcp_servers: Vec<McpServerConfig>,
    /// One-time upgrades applied to saved agents (see `store::upgrade_agents`).
    pub agents_version: u32,
    /// Agent new chats start with; the first agent when unset or deleted.
    pub default_agent: Option<String>,
    /// Another local engine chats go to instead of AlienLink's own llama.cpp (Strata, LM Studio,
    /// Ollama or any server with an OpenAI-style `/v1/chat/completions`).
    pub external_engine: ExternalEngineSettings,
    /// Image model (bundle id) agents use when they don't pick one; None: automatic.
    pub agent_image_model: Option<String>,
}

#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq)]
#[serde(default, rename_all = "camelCase")]
pub struct ExternalEngineSettings {
    pub enabled: bool,
    /// Its address, e.g. "http://127.0.0.1:8080" (a trailing "/v1" is fine).
    pub url: String,
    /// Sent as `Authorization: Bearer …`; most local servers need none.
    pub api_key: Option<String>,
    /// The model name requests carry ("strata", an LM Studio or Ollama model id); empty: the
    /// first model the server lists.
    pub model: String,
    /// Context window in tokens; 0 = ask the server, else 32768.
    pub ctx_size: u32,
    /// A cloud AI service (`cloud::PROVIDERS` id: "openai", "anthropic", "gemini", …) instead of
    /// a program on this computer; empty: `url`. Its API key is in the credential store, not here.
    pub provider: String,
    /// Cloud services tried in this order when the one above runs out of quota, rate-limits or is
    /// overloaded (each with its own key in the credential store).
    pub backups: Vec<CloudBackup>,
    /// When every cloud service is out of quota or busy, answer with AlienLink's own model on
    /// this computer (the one loaded last, else the default): no key, no quota.
    pub local_backup: bool,
    /// With a cloud service as the engine, agents' pictures are drawn by a cloud service that can
    /// draw (ChatGPT, Gemini, xAI). This turns that off: pictures are drawn on this computer.
    pub local_images: bool,
    /// When no cloud service can draw (out of quota), say so instead of drawing on this
    /// computer. Off (the default): this computer draws it.
    pub cloud_images_only: bool,
}

/// A backup: a cloud service, or a program on this computer, and the model to use there.
#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq)]
#[serde(default, rename_all = "camelCase")]
pub struct CloudBackup {
    /// `cloud::PROVIDERS` id, or a program on this computer: "ollama", "lmstudio" or "local"
    /// (`cloud::LOCAL_PROGRAMS`).
    pub provider: String,
    /// Empty: the service's default model (Claude: claude-opus-5-5), or the first one a program lists.
    pub model: String,
    /// A program's address; empty: its usual one (Ollama :11434, LM Studio :1234).
    pub url: String,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            engine_backend: "auto".into(),
            gpu_layers: -1,
            ctx_size: 0,
            threads: None,
            extra_args: String::new(),
            models_dir: None,
            hf_token: None,
            default_model: None,
            auto_load_model: true,
            kv_cache_q8: cfg!(target_os = "macos"),
            mtp: true,
            flash_attn: "auto".into(),
            prompt_batch: 0,
            sampling: Sampling::default(),
            max_agent_steps: 25,
            search_provider: "duckduckgo".into(),
            search_api_key: None,
            searxng_url: None,
            location: String::new(),
            mcp_servers: Vec::new(),
            agents_version: 0,
            default_agent: None,
            external_engine: ExternalEngineSettings::default(),
            agent_image_model: None,
        }
    }
}

/// Reply style: which sampling values go with each request.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(default, rename_all = "camelCase")]
pub struct Sampling {
    /// "agent": each agent's temperature (Agents page), the rest as the model recommends.
    /// "model": everything as the model's maker recommends (from the model file).
    /// "precise" | "balanced" | "creative": fixed sets (see `agent::preset_values`).
    /// "custom": the values below.
    pub preset: String,
    pub temperature: f32,
    pub top_p: f32,
    /// 0 = off.
    pub top_k: u32,
    pub min_p: f32,
    /// 1.0 = off.
    pub repeat_penalty: f32,
    /// 0.0 = off.
    pub presence_penalty: f32,
}

impl Default for Sampling {
    fn default() -> Self {
        // Custom starts from llama.cpp's own defaults.
        Self {
            preset: "agent".into(),
            temperature: 0.8,
            top_p: 0.95,
            top_k: 40,
            min_p: 0.05,
            repeat_penalty: 1.0,
            presence_penalty: 0.0,
        }
    }
}

#[derive(Serialize, Deserialize, Clone, Debug, Default)]
#[serde(default, rename_all = "camelCase")]
pub struct McpServerConfig {
    pub name: String,
    pub enabled: bool,
    /// "stdio" | "http"
    pub transport: String,
    pub command: String,
    pub args: Vec<String>,
    pub env: HashMap<String, String>,
    pub url: String,
    pub headers: HashMap<String, String>,
}

pub fn load(path: &Path) -> Settings {
    std::fs::read_to_string(path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

pub fn save(path: &Path, settings: &Settings) -> anyhow::Result<()> {
    crate::util::write_json_atomic(path, settings)
}
