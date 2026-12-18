//! Manages the llama.cpp `llama-server` sidecar: installing a build from GitHub releases,
//! starting it with a model, health-checking it, and stopping it.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, anyhow, bail};
use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Emitter};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::Child;

use crate::settings::Settings;
use crate::state::AppState;

const MAX_LOG_LINES: usize = 400;

#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct InstallInfo {
    pub version: String,
    pub backend: String,
    pub assets: Vec<String>,
}

#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct EngineStatus {
    pub installed: Option<InstallInfo>,
    /// "stopped" | "starting" | "ready" | "error"
    pub status: String,
    pub model_id: Option<String>,
    pub port: Option<u16>,
    pub error: Option<String>,
    /// Context window of the loaded model, in tokens.
    pub n_ctx: Option<u32>,
    /// Whether the loaded model accepts images.
    pub vision: Option<bool>,
    /// The external engine's address when one is used instead of llama-server.
    pub external: Option<String>,
    /// With a cloud service as the engine: the model loaded on this computer too (for chats set
    /// to "This computer"), and its state ("starting" | "ready").
    #[serde(skip_serializing_if = "Option::is_none")]
    pub local_model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub local_status: Option<String>,
}

/// Another local engine that chats go to instead of AlienLink's own llama-server (Settings ›
/// Engine › External engine): Strata, LM Studio, Ollama or any server with an OpenAI-style
/// `/v1/chat/completions`. AlienLink doesn't start or stop it; it only checks that it answers.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct External {
    /// Base address without "/v1", e.g. "http://127.0.0.1:8080"; a cloud service's API base.
    pub url: String,
    pub api_key: String,
    /// The model name requests carry; empty: the first one the server lists (a cloud service's
    /// default, or the user picks one).
    pub model: String,
    /// Context window in tokens; 0 = what the server says (`/props`), else 32768.
    pub ctx: u32,
    /// A cloud AI service (`cloud::PROVIDERS` id) instead of a program on this computer.
    pub provider: Option<&'static crate::cloud::Provider>,
    /// Cloud services that take over, in order, when the one before runs out of quota.
    pub backups: Vec<Backup>,
    /// After them, AlienLink's own model on this computer (cloud services only).
    pub local_backup: bool,
}

/// A backup: a cloud service with its key, or a program on this computer (Ollama, LM Studio)
/// that needs none.
#[derive(Clone, Debug, PartialEq)]
pub struct Backup {
    /// A cloud service; None: the program at `url`.
    pub provider: Option<&'static crate::cloud::Provider>,
    /// A program's address (without "/v1").
    pub url: String,
    /// What the chat calls it ("Google Gemini", "Ollama").
    pub name: String,
    /// Empty: picked when it's needed (a service's default or newest model, a program's first).
    pub model: String,
    pub api_key: String,
}

impl Backup {
    /// The id it's known by ("gemini", "ollama"), also for waiting after running out of quota.
    pub fn id(&self) -> String {
        self.provider.map_or_else(|| format!("local:{}", self.url), |p| p.id.to_string())
    }
}

impl External {
    /// The external engine the settings turn on, if any (and its address is usable). A cloud
    /// service's key comes from the credential store.
    pub fn from_settings(s: &Settings) -> Option<Self> {
        let e = &s.external_engine;
        if !e.enabled {
            return None;
        }
        if let Some(p) = crate::cloud::provider(e.provider.trim()) {
            // Backups: cloud services other than the main one, once each, with a saved key; and
            // programs on this computer at a usable address, once each.
            let mut seen = vec![p.id.to_string()];
            let backups = e
                .backups
                .iter()
                .filter_map(|b| {
                    let id = b.provider.trim();
                    let backup = if let Some(bp) = crate::cloud::provider(id) {
                        Backup {
                            provider: Some(bp),
                            url: String::new(),
                            name: bp.name.to_string(),
                            model: b.model.trim().to_string(),
                            api_key: crate::cloud::load_key(bp.id)?,
                        }
                    } else {
                        let (_, name, usual) = crate::cloud::LOCAL_PROGRAMS.iter().find(|(pid, _, _)| *pid == id)?;
                        let url = normalize_engine_url(if b.url.trim().is_empty() { usual } else { b.url.trim() })?;
                        Backup { provider: None, url, name: name.to_string(), model: b.model.trim().to_string(), api_key: String::new() }
                    };
                    if seen.contains(&backup.id()) {
                        return None;
                    }
                    seen.push(backup.id());
                    Some(backup)
                })
                .collect();
            let api_key = crate::cloud::load_key(p.id).unwrap_or_default();
            return Some(Self {
                url: crate::cloud::endpoint(p, &api_key).0,
                api_key,
                model: e.model.trim().to_string(),
                ctx: e.ctx_size,
                provider: Some(p),
                backups,
                local_backup: e.local_backup,
            });
        }
        Some(Self {
            url: normalize_engine_url(&e.url)?,
            api_key: e.api_key.as_deref().unwrap_or("").trim().to_string(),
            model: e.model.trim().to_string(),
            ctx: e.ctx_size,
            provider: None,
            backups: Vec::new(),
            local_backup: false,
        })
    }

    /// Where its OpenAI-style API lives: a cloud service's base, or the server's `/v1`.
    pub fn api_base(&self) -> String {
        match self.provider {
            Some(p) => crate::cloud::endpoint(p, &self.api_key).0,
            None => format!("{}/v1", self.url),
        }
    }

    /// The name chats show for it: the service's, or its address.
    pub fn label(&self) -> String {
        self.provider.map_or_else(|| self.url.clone(), |p| p.name.to_string())
    }
}

/// Which API chat requests speak.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ChatApi {
    /// llama-server or a program on this computer: every field AlienLink builds.
    Local,
    /// An OpenAI-style cloud service: only the fields those take (`cloud::openai_body`).
    OpenAiCloud,
    /// Claude: Anthropic's Messages API (`cloud::anthropic_body`).
    Anthropic,
}

/// Where and how a chat request is sent.
#[derive(Clone, Debug)]
pub struct ChatTarget {
    /// The full endpoint: `…/chat/completions`, or Anthropic's `…/messages`.
    pub url: String,
    pub api_key: String,
    pub api: ChatApi,
    pub provider: Option<&'static crate::cloud::Provider>,
    /// The model requests to it carry, when it isn't the one the request was built with (a
    /// backup's). None on a backup: picked when it's used (`agent::backup_model`).
    pub model: Option<String>,
    /// What the chat calls it ("Google Gemini", "Ollama").
    pub name: String,
    /// A backup, rather than the engine or service the request was built for: it carries its
    /// own model, and a program that isn't running is skipped.
    pub backup: bool,
    /// Its context window when smaller than the chain's (a program on this computer): the
    /// conversation is fitted to it before sending.
    pub ctx: Option<u32>,
    /// A program's address (without "/v1"), to list its models.
    pub program: Option<String>,
}

impl ChatTarget {
    /// Where a cloud service's requests go.
    fn cloud(p: &'static crate::cloud::Provider, api_key: String, model: Option<String>) -> Self {
        // The address and token from the saved key (Cloudflare's carries the account ID).
        let (base, api_key) = crate::cloud::endpoint(p, &api_key);
        let (url, api) = if p.anthropic {
            (format!("{base}/messages"), ChatApi::Anthropic)
        } else {
            (format!("{base}/chat/completions"), ChatApi::OpenAiCloud)
        };
        Self { url, api_key, api, provider: Some(p), model, name: p.name.to_string(), backup: false, ctx: None, program: None }
    }

    /// The id it waits under after running out of quota or not answering: a cloud service's id,
    /// or "local:" and a program's address (the same as [`Backup::id`]).
    pub fn id(&self) -> String {
        match (self.provider, &self.program) {
            (Some(p), _) => p.id.to_string(),
            (None, Some(url)) => format!("local:{url}"),
            (None, None) => "local".to_string(),
        }
    }

    /// Where a program on this computer listens (llama-server, Ollama, LM Studio …).
    pub fn local(base_v1: String, api_key: String, name: String) -> Self {
        Self {
            url: format!("{base_v1}/chat/completions"),
            api_key,
            api: ChatApi::Local,
            provider: None,
            model: None,
            name,
            backup: false,
            ctx: None,
            program: None,
        }
    }
}

/// An engine address as typed, made into the base requests go to: http(s) only, without a
/// trailing "/" or "/v1" ("127.0.0.1:8080" gets "http://"). None when it isn't an address.
pub fn normalize_engine_url(raw: &str) -> Option<String> {
    let raw = raw.trim();
    // The scheme first, so "http://" alone isn't mistaken for a host named "http:".
    let (scheme, rest) = match raw.split_once("://") {
        Some((s, r)) if s.eq_ignore_ascii_case("http") || s.eq_ignore_ascii_case("https") => (s.to_ascii_lowercase(), r),
        Some(_) => return None,
        None => ("http".to_string(), raw),
    };
    let mut rest = rest.trim_end_matches('/');
    if let Some(base) = rest.strip_suffix("/v1") {
        rest = base.trim_end_matches('/');
    }
    (!rest.is_empty() && !rest.contains(char::is_whitespace)).then(|| format!("{scheme}://{rest}"))
}

/// The model ids in an OpenAI-style `/v1/models` answer (`data[].id`; Ollama's `models[].name` too).
pub fn model_ids(v: &serde_json::Value) -> Vec<String> {
    let from = |list: Option<&serde_json::Value>, key: &str| -> Vec<String> {
        list.and_then(serde_json::Value::as_array)
            .map(|a| a.iter().filter_map(|m| m.get(key)?.as_str().map(String::from)).collect())
            .unwrap_or_default()
    };
    let mut ids = from(v.get("data"), "id");
    if ids.is_empty() {
        ids = from(v.get("models"), "name");
    }
    ids
}

/// Asks an external engine which models it serves (`/v1/models`) and, where it says, its
/// context size (`/props`, as llama-server and Strata have). Fails with a sentence for the user.
pub async fn check_external(http: &reqwest::Client, ext: &External) -> anyhow::Result<(Vec<String>, Option<u32>)> {
    if let Some(p) = ext.provider {
        return check_cloud(http, ext, p).await;
    }
    let get = |path: &str| {
        let mut req = http.get(format!("{}{path}", ext.url)).timeout(Duration::from_secs(5));
        if !ext.api_key.is_empty() {
            req = req.bearer_auth(&ext.api_key);
        }
        req.send()
    };
    let resp = get("/v1/models").await.map_err(|e| {
        anyhow!(
            "The external engine at {} didn't answer ({}). Start it first, or turn off External engine in Settings › Engine.",
            ext.url,
            crate::util::truncate(&format!("{e:#}"), 160)
        )
    })?;
    let status = resp.status();
    if status == reqwest::StatusCode::UNAUTHORIZED || status == reqwest::StatusCode::FORBIDDEN {
        bail!("The external engine at {} refused the API key ({status}). Check it in Settings › Engine.", ext.url);
    }
    if !status.is_success() {
        bail!("The external engine at {} answered {status} to /v1/models: is that an OpenAI-compatible server?", ext.url);
    }
    let ids = model_ids(&resp.json::<serde_json::Value>().await.unwrap_or_default());
    let n_ctx = match get("/props").await {
        Ok(r) if r.status().is_success() => r.json::<serde_json::Value>().await.ok().and_then(|v| {
            ["/default_generation_settings/n_ctx", "/n_ctx"].iter().find_map(|p| v.pointer(p)?.as_u64()).map(|n| n as u32)
        }),
        _ => None,
    };
    Ok((ids, n_ctx))
}

/// A cloud service's chat models (`/models`) and, for Claude, the chosen model's context window.
/// Fails with a sentence for the user (no key, key refused, no connection).
async fn check_cloud(http: &reqwest::Client, ext: &External, p: &crate::cloud::Provider) -> anyhow::Result<(Vec<String>, Option<u32>)> {
    if ext.api_key.trim().is_empty() {
        bail!("Add your {} API key in Settings › Engine (get one at {}).", p.name, p.keys_url);
    }
    let (base, token) = crate::cloud::endpoint(p, &ext.api_key);
    if crate::cloud::needs_account(p) && base.contains("/accounts//") {
        bail!("Add your {} account ID next to the API token in Settings › Engine.", p.name);
    }
    // Anthropic lists 20 models unless asked for more; the others refuse a parameter they don't
    // know (Gemini: "Unknown name \"limit\""); Cloudflare lists them at its model search.
    let mut req = http.get(crate::cloud::models_url(p, &base)).timeout(Duration::from_secs(15));
    req = if p.anthropic {
        req.header("x-api-key", &token).header("anthropic-version", crate::cloud::ANTHROPIC_VERSION)
    } else {
        req.bearer_auth(&token)
    };
    let resp = req.send().await.map_err(|e| {
        anyhow!("Couldn't reach {} ({}). Check the internet connection.", p.name, crate::util::truncate(&format!("{e:#}"), 160))
    })?;
    let status = resp.status();
    if status == reqwest::StatusCode::UNAUTHORIZED || status == reqwest::StatusCode::FORBIDDEN {
        bail!("{} refused the API key ({status}). Check it in Settings › Engine.", p.name);
    }
    if !status.is_success() {
        let text = resp.text().await.unwrap_or_default();
        bail!("{} answered {status}: {}", p.name, crate::cloud::error_text(&text));
    }
    let v = resp.json::<serde_json::Value>().await.unwrap_or_default();
    let ids = crate::cloud::chat_model_ids(&v);
    let model = if ext.model.is_empty() { p.default_model.unwrap_or_default() } else { ext.model.as_str() };
    let n_ctx = if p.anthropic { crate::cloud::anthropic_context(&v, model) } else { None };
    Ok((ids, n_ctx))
}

/// The external engine in use and what AlienLink last found out about it.
#[derive(Default)]
struct ExtState {
    config: Option<External>,
    /// "stopped" (not checked yet) | "ready" | "error"
    status: String,
    error: Option<String>,
    /// The model requests carry: the configured one, or the first the server listed.
    model: Option<String>,
    /// Context size the server reported.
    n_ctx: Option<u32>,
    /// Cloud services left out until then (`cloud::PROVIDERS` id), after running out of quota.
    waiting: std::collections::HashMap<String, Instant>,
    /// Why each one is left out, with what the service said (shown in the service picker).
    why: std::collections::HashMap<String, String>,
}

/// Context assumed for an external engine that doesn't say and isn't set.
const EXTERNAL_DEFAULT_CTX: u32 = 32768;

/// An external engine's context window: as set, else as it said, else its service's usual size
/// (a program on this computer: 32,768).
fn external_ctx(c: &External, reported: Option<u32>) -> u32 {
    if c.ctx > 0 {
        return c.ctx;
    }
    reported.unwrap_or_else(|| c.provider.map_or(EXTERNAL_DEFAULT_CTX, |p| p.ctx))
}

struct Inner {
    child: Option<Child>,
    /// Keeps llama-server tied to AlienLink's lifetime; dropped together with `child`.
    tie: Option<crate::util::AppTie>,
    port: u16,
    model_id: Option<String>,
    status: String,
    error: Option<String>,
    generation: u64,
    n_ctx: Option<u32>,
    vision: Option<bool>,
    /// Random key llama-server requires on every request but /health; made fresh per start.
    api_key: String,
}

pub struct Engine {
    dir: PathBuf,
    inner: Mutex<Inner>,
    logs: Arc<Mutex<VecDeque<String>>>,
    /// Serializes start requests so two chats can't race to load different models.
    pub start_lock: tokio::sync::Mutex<()>,
    /// llama-servers told to stop that may not have exited yet. The next start waits for them, so
    /// two models are never in memory together: on a laptop whose GPU shares RAM, a new model
    /// loading while the old one still held its memory could freeze the whole computer.
    stopping: Mutex<Vec<Child>>,
    /// Another local engine used instead of llama-server, when Settings turn one on.
    external: Mutex<ExtState>,
    /// How far llama-server's settings have been backed off after GPU failures this session
    /// (0 = as configured). See [`Engine::back_off`].
    safety: Mutex<u8>,
    /// The installed llama-server's `--help` text, per executable, to tell which options it knows
    /// (older builds refuse to start with options they don't know).
    help: Mutex<Option<(PathBuf, Arc<String>)>>,
    /// The GPU the installed llama-server uses (name, memory in bytes), from `--list-devices`, per
    /// executable. See [`Engine::gpu_device`].
    devices: Mutex<Option<(PathBuf, Option<(String, u64)>)>>,
    /// The installed llama library (path, modified time, bytes), to look up the architectures
    /// it knows. See [`Engine::knows_arch`].
    arch_names: Mutex<Option<(PathBuf, std::time::SystemTime, Arc<Vec<u8>>)>>,
}

/// A fresh random key for llama-server: 256 bits from two v4 UUIDs.
fn new_api_key() -> String {
    format!("{}{}", uuid::Uuid::new_v4().simple(), uuid::Uuid::new_v4().simple())
}

impl Engine {
    pub fn new(dir: PathBuf) -> Self {
        Self {
            dir,
            inner: Mutex::new(Inner {
                child: None,
                tie: None,
                port: 0,
                model_id: None,
                status: "stopped".into(),
                error: None,
                generation: 0,
                n_ctx: None,
                vision: None,
                api_key: String::new(),
            }),
            logs: Arc::new(Mutex::new(VecDeque::new())),
            start_lock: tokio::sync::Mutex::new(()),
            stopping: Mutex::new(Vec::new()),
            external: Mutex::new(ExtState::default()),
            safety: Mutex::new(0),
            help: Mutex::new(None),
            devices: Mutex::new(None),
            arch_names: Mutex::new(None),
        }
    }

    /// The key requests must carry (`Authorization: Bearer …`): llama-server's own, or the
    /// external engine's.
    pub fn api_key(&self) -> String {
        if let Some(ext) = &self.external.lock().unwrap().config {
            return ext.api_key.clone();
        }
        self.inner.lock().unwrap().api_key.clone()
    }

    /// Uses `config` instead of llama-server from now on (None: back to llama-server). Its
    /// state starts over: the next chat checks that it answers.
    pub fn set_external(&self, config: Option<External>) {
        let mut ext = self.external.lock().unwrap();
        if ext.config != config {
            *ext = ExtState { config, status: "stopped".into(), ..Default::default() };
        }
    }

    /// Whether AlienLink's own llama-server is running, or still exiting.
    pub fn local_running(&self) -> bool {
        self.inner.lock().unwrap().child.is_some() || !self.stopping.lock().unwrap().is_empty()
    }

    /// The external engine in use, if any.
    pub fn external(&self) -> Option<External> {
        self.external.lock().unwrap().config.clone()
    }

    /// The model name requests carry with an external engine (llama-server ignores it).
    pub fn request_model(&self) -> Option<String> {
        let ext = self.external.lock().unwrap();
        ext.config.as_ref().map(|c| ext.model.clone().unwrap_or_else(|| c.model.clone()))
    }

    /// Checks that the external engine answers and learns its models and context; the Models
    /// page and title bar show the result. Returns its address.
    pub async fn connect_external(&self, app: &AppHandle, http: &reqwest::Client) -> anyhow::Result<String> {
        let Some(config) = self.external() else { bail!("no external engine is set") };
        // A cloud service lists dozens of models: without one chosen, a sensible one is picked
        // (`cloud::auto_model`: its default, or its newest full-size model), not the first listed.
        let result = check_external(http, &config).await.and_then(|(ids, n_ctx)| match config.provider {
            Some(p) if config.model.is_empty() => match crate::cloud::auto_model(p, &ids) {
                Some(m) => Ok((vec![m], n_ctx)),
                None => bail!("Choose a {} model in Settings › Engine (Test connection lists them).", p.name),
            },
            _ => Ok((ids, n_ctx)),
        });
        {
            let mut ext = self.external.lock().unwrap();
            // Settings changed meanwhile: this answer is about the old one.
            if ext.config.as_ref() != Some(&config) {
                bail!("the external engine settings changed; try again");
            }
            match &result {
                Ok((ids, n_ctx)) => {
                    ext.status = "ready".into();
                    ext.error = None;
                    ext.n_ctx = *n_ctx;
                    // The chosen model; with none chosen, the picked one (first) or the first listed.
                    ext.model = Some(if config.model.is_empty() { ids.first().cloned().unwrap_or_default() } else { config.model.clone() });
                }
                Err(e) => {
                    ext.status = "error".into();
                    ext.error = Some(format!("{e:#}"));
                }
            }
        }
        self.emit_status(app);
        result.map(|_| config.url)
    }

    /// Whether the installed llama.cpp knows a model architecture (`general.architecture`), from
    /// the names compiled into its llama library. None when the engine isn't installed or can't be
    /// read. Lenient: a name that only appears as the end of another string still counts.
    pub fn knows_arch(&self, arch: &str) -> Option<bool> {
        let exe = self.server_exe()?;
        let dir = exe.parent()?;
        // Builds put the model code in a shared library; static builds keep it in the server.
        let lib = ["llama.dll", "libllama.dylib", "libllama.so"]
            .iter()
            .map(|n| dir.join(n))
            .find(|p| p.is_file())
            .unwrap_or(exe);
        let modified = std::fs::metadata(&lib).and_then(|m| m.modified()).ok()?;
        let bytes = {
            let mut cache = self.arch_names.lock().unwrap();
            match cache.as_ref() {
                Some((p, t, b)) if *p == lib && *t == modified => b.clone(),
                _ => {
                    let b = Arc::new(std::fs::read(&lib).ok()?);
                    *cache = Some((lib, modified, b.clone()));
                    b
                }
            }
        };
        Some(contains_cstr(&bytes, arch))
    }

    /// Whether `exe` accepts `--cors-origins`.
    async fn supports_cors_origins(&self, exe: &Path) -> bool {
        self.help_text(exe).await.contains("--cors-origins")
    }

    /// Whether `exe` can use a model's own multi-token prediction layers (`--spec-type draft-mtp`).
    async fn supports_mtp(&self, exe: &Path) -> bool {
        self.help_text(exe).await.contains("draft-mtp")
    }

    /// The GPU llama-server puts models on (its first device) with its memory in bytes, as
    /// `--list-devices` reports it: a graphics card's own memory, or an integrated GPU's share of
    /// RAM. Read once per executable. None without a GPU, or when the engine can't say.
    pub async fn gpu_device(&self) -> Option<(String, u64)> {
        let exe = self.server_exe()?;
        if let Some((path, device)) = self.devices.lock().unwrap().as_ref() {
            if *path == exe {
                return device.clone();
            }
        }
        let mut cmd = tokio::process::Command::new(&exe);
        cmd.arg("--list-devices").stdin(Stdio::null()).kill_on_drop(true);
        if let Some(dir) = exe.parent() {
            cmd.current_dir(dir);
        }
        crate::util::hide_window(&mut cmd);
        let device = match tokio::time::timeout(Duration::from_secs(30), cmd.output()).await {
            Ok(Ok(out)) => first_device(&format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr))),
            _ => None,
        };
        *self.devices.lock().unwrap() = Some((exe, device.clone()));
        device
    }

    /// Notes on the user's extra llama-server arguments (Settings): options this engine doesn't
    /// know, and ones that replace a setting or have no effect.
    pub async fn check_args(&self, args: &str) -> Vec<ArgNote> {
        let help = match self.server_exe() {
            Some(exe) => Some(self.help_text(&exe).await),
            None => None,
        };
        arg_notes(args, help.as_ref().map(|h| h.as_str()).filter(|h| !h.is_empty()))
    }

    /// `exe --help` (read once per executable; empty when it can't be run).
    async fn help_text(&self, exe: &Path) -> Arc<String> {
        if let Some((path, text)) = self.help.lock().unwrap().as_ref() {
            if path == exe {
                return text.clone();
            }
        }
        let mut cmd = tokio::process::Command::new(exe);
        cmd.arg("--help").stdin(Stdio::null()).kill_on_drop(true);
        if let Some(dir) = exe.parent() {
            cmd.current_dir(dir);
        }
        crate::util::hide_window(&mut cmd);
        let text = match tokio::time::timeout(Duration::from_secs(30), cmd.output()).await {
            Ok(Ok(out)) => format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr)),
            _ => String::new(),
        };
        let text = Arc::new(text);
        *self.help.lock().unwrap() = Some((exe.to_path_buf(), text.clone()));
        text
    }

    /// After a GPU "Compute error", moves to the next, safer way of running models and says
    /// what changed, or None once nothing safer is left. Takes effect on the next start and
    /// lasts until AlienLink quits.
    /// 1. Smaller batches: avoids macOS stopping long GPU jobs, and needs less GPU memory.
    /// 2. Also a 4,096-token context and no flash attention: less memory, fewer Metal paths.
    /// 3. CPU only: slow, but doesn't depend on the GPU at all.
    /// How many [`Engine::back_off`] steps are in effect (0–3).
    pub fn safety_level(&self) -> u8 {
        *self.safety.lock().unwrap()
    }

    pub fn back_off(&self) -> Option<&'static str> {
        let mut level = self.safety.lock().unwrap();
        let what = match *level {
            0 => "with smaller batches",
            1 => "with a 4,096-token context",
            2 => "on the CPU only (slower)",
            _ => return None,
        };
        *level += 1;
        Some(what)
    }

    fn install_dir(&self) -> PathBuf {
        self.dir.join("current")
    }

    pub fn install_info(&self) -> Option<InstallInfo> {
        let s = std::fs::read_to_string(self.dir.join("engine.json")).ok()?;
        let info: InstallInfo = serde_json::from_str(&s).ok()?;
        self.server_exe().map(|_| info)
    }

    pub fn server_exe(&self) -> Option<PathBuf> {
        find_file(&self.install_dir(), if cfg!(windows) { "llama-server.exe" } else { "llama-server" })
    }

    /// Ends llama-server processes left running by an earlier AlienLink session, for example one
    /// that was force-quit before the app tied its processes to its own lifetime. They keep a
    /// model in GPU memory, which on a Mac is the same memory the next model needs. Only
    /// processes started from AlienLink's own engine folder are touched. Returns how many ended.
    pub fn end_leftovers(&self) -> usize {
        crate::util::end_processes_in(&self.install_dir())
    }

    pub fn status(&self) -> EngineStatus {
        // Before locking: they lock too.
        let first = self.first_target();
        let n_ctx = self.n_ctx();
        let local_standing_in = (self.local_backup_in_use() && self.local_base_url().is_some()).then(|| self.local_model()).flatten();
        // A model on this computer next to a cloud service (loading or loaded).
        let (local_model, local_status) = {
            let inner = self.inner.lock().unwrap();
            match (inner.child.is_some(), &inner.model_id) {
                (true, Some(m)) => (Some(m.clone()), Some(inner.status.clone())),
                _ => (None, None),
            }
        };
        {
            let ext = self.external.lock().unwrap();
            if let Some(config) = &ext.config {
                let mut model = ext.model.clone().unwrap_or_else(|| config.model.clone());
                let mut label = config.label();
                // A backup standing in while the main service waits: name it, and its model.
                if let Some(t) = first.as_ref().filter(|t| t.backup) {
                    model = t.model.clone().unwrap_or_else(|| "picked automatically".into());
                    label = format!("{} (standing in for {})", t.name, config.label());
                }
                // Every cloud service waiting: the model on this computer answers.
                if let Some(local) = &local_standing_in {
                    model = local.clone();
                    label = format!("This computer (standing in for {})", config.label());
                }
                return EngineStatus {
                    installed: self.install_info(),
                    status: if ext.status.is_empty() { "stopped".into() } else { ext.status.clone() },
                    model_id: Some(if model.is_empty() { "external engine".into() } else { model }),
                    port: None,
                    error: ext.error.clone(),
                    n_ctx,
                    vision: None,
                    external: Some(label),
                    local_model: config.provider.and(local_model),
                    local_status: config.provider.and(local_status),
                };
            }
        }
        let mut inner = self.inner.lock().unwrap();
        // Notice a server that died on its own.
        let exited = inner.child.as_mut().and_then(|c| c.try_wait().ok().flatten());
        if let Some(code) = exited {
            inner.child = None;
            inner.tie = None;
            if inner.status != "stopped" {
                inner.status = "error".into();
                let tail = self.log_tail(6);
                let version = self.install_info().map(|i| i.version);
                inner.error = Some(match explain_exit(&self.log_tail(60), version.as_deref()) {
                    Some(why) => format!("{why}\n\nDetails: llama-server exited ({code}). {tail}"),
                    None => format!("llama-server exited ({code}). {tail}"),
                });
            }
        }
        EngineStatus {
            installed: self.install_info(),
            status: inner.status.clone(),
            model_id: inner.model_id.clone(),
            port: inner.child.as_ref().map(|_| inner.port),
            error: inner.error.clone(),
            n_ctx: inner.n_ctx,
            vision: inner.vision,
            external: None,
            local_model: None,
            local_status: None,
        }
    }

    pub fn n_ctx(&self) -> Option<u32> {
        {
            let ext = self.external.lock().unwrap();
            if let Some(c) = &ext.config {
                // The smallest of the cloud services along the chain, so one that takes over can
                // hold the request. (A program on this computer gets it fitted to its own context
                // when it's used, so its smaller window doesn't shorten every request.)
                return Some(c.backups.iter().filter_map(|b| b.provider).fold(external_ctx(c, ext.n_ctx), |n, p| n.min(p.ctx)));
            }
        }
        self.inner.lock().unwrap().n_ctx
    }

    /// Whether the loaded model accepts images (a vision projector is loaded). Unknown (None)
    /// for an external engine: pictures are sent, and it says if it can't take them.
    pub fn vision(&self) -> Option<bool> {
        if self.external.lock().unwrap().config.is_some() {
            return None;
        }
        self.inner.lock().unwrap().vision
    }

    /// Asks llama-server for the real context size (it may differ from what we asked for) and
    /// whether it can take images.
    async fn fetch_props(http: &reqwest::Client, port: u16, api_key: &str) -> (Option<u32>, Option<bool>) {
        let Some(v) = async {
            http.get(format!("http://127.0.0.1:{port}/props"))
                .bearer_auth(api_key)
                .timeout(Duration::from_secs(5))
                .send()
                .await
                .ok()?
                .json::<serde_json::Value>()
                .await
                .ok()
        }
        .await
        else {
            return (None, None);
        };
        let n_ctx = ["/default_generation_settings/n_ctx", "/n_ctx"]
            .iter()
            .find_map(|p| v.pointer(p).and_then(serde_json::Value::as_u64))
            .map(|n| n as u32);
        let vision = v.pointer("/modalities/vision").and_then(serde_json::Value::as_bool);
        (n_ctx, vision)
    }

    /// Where chat requests go: the running llama-server, or the external engine once it answered.
    pub fn base_url(&self) -> Option<String> {
        {
            let ext = self.external.lock().unwrap();
            if let Some(c) = &ext.config {
                return (ext.status == "ready").then(|| c.url.clone());
            }
        }
        let inner = self.inner.lock().unwrap();
        (inner.status == "ready" && inner.child.is_some()).then(|| format!("http://127.0.0.1:{}", inner.port))
    }

    /// Where and how a chat request goes, for the `base` [`Engine::base_url`] returned: the
    /// running llama-server or program on this computer, or a cloud service.
    pub fn chat_target(&self, base: &str) -> ChatTarget {
        let ext = self.external();
        let api_key = self.api_key();
        match ext {
            Some(e) => match e.provider {
                Some(p) => ChatTarget::cloud(p, api_key, None),
                None => ChatTarget::local(e.api_base(), api_key, e.label()),
            },
            None => ChatTarget::local(format!("{base}/v1"), api_key, "the model engine".into()),
        }
    }

    /// Every service a chat request may go to, in the order to try them: the main one, then its
    /// backups (cloud services and programs on this computer). Those left out for now (out of
    /// quota, or not running) come last, soonest back first, so a request still has somewhere to
    /// go when all of them are waiting.
    pub fn chat_targets(&self, base: &str) -> Vec<ChatTarget> {
        let main = self.chat_target(base);
        let Some(e) = self.external().filter(|e| e.provider.is_some()) else { return vec![main] };
        let mut all = vec![main];
        for b in &e.backups {
            let model = (!b.model.is_empty()).then(|| b.model.clone());
            let target = match b.provider {
                Some(p) => ChatTarget::cloud(p, b.api_key.clone(), model),
                None => ChatTarget {
                    model,
                    ctx: Some(crate::cloud::LOCAL_PROGRAM_CTX),
                    program: Some(b.url.clone()),
                    ..ChatTarget::local(format!("{}/v1", b.url), String::new(), b.name.clone())
                },
            };
            all.push(ChatTarget { backup: true, ..target });
        }
        let now = Instant::now();
        let waits = self.external.lock().unwrap().waiting.clone();
        let until = |t: &ChatTarget| waits.get(&t.id()).copied().filter(|u| *u > now);
        let (mut waiting, mut ready): (Vec<_>, Vec<_>) = all.into_iter().partition(|t| until(t).is_some());
        waiting.sort_by_key(|t| until(t));
        ready.extend(waiting);
        ready
    }

    /// Leaves a service or program out of [`Engine::chat_targets`] for `wait` (out of quota,
    /// rate-limited, overloaded, or not running); `id` as [`ChatTarget::id`] gives it.
    pub fn wait_for(&self, id: &str, wait: Duration) {
        self.wait_for_because(id, wait, String::new());
    }

    /// [`Engine::wait_for`], keeping why (the service's own words), for the service picker and
    /// the log.
    pub fn wait_for_because(&self, id: &str, wait: Duration, why: String) {
        eprintln!("AlienLink: {id} left out for {} s: {why}", wait.as_secs());
        let mut ext = self.external.lock().unwrap();
        ext.waiting.insert(id.to_string(), Instant::now() + wait);
        if why.is_empty() {
            ext.why.remove(id);
        } else {
            ext.why.insert(id.to_string(), why);
        }
    }

    /// Why a service or program is left out and when it's tried again ("ChatGPT (OpenAI) is out
    /// of quota …: You exceeded your current quota … · back at 16:30"); None when it isn't.
    pub fn waiting_note(&self, id: &str) -> Option<String> {
        let ext = self.external.lock().unwrap();
        let left = ext.waiting.get(id)?.checked_duration_since(Instant::now())?;
        let back = chrono::Local::now() + chrono::Duration::from_std(left).ok()?;
        let why = ext.why.get(id).map(String::as_str).unwrap_or("Left out for now");
        Some(format!("{why} · back at {}", back.format("%H:%M")))
    }

    /// Forgets every wait, so the next request tries the services in their usual order again (the
    /// service picker's "Try them all again now").
    pub fn clear_waits(&self) {
        let mut ext = self.external.lock().unwrap();
        ext.waiting.clear();
        ext.why.clear();
    }

    /// What requests go to first right now: the main service, or the backup standing in for it.
    pub fn first_target(&self) -> Option<ChatTarget> {
        self.chat_targets("").into_iter().next()
    }

    /// Whether a service or program is left out for now (`id` as [`ChatTarget::id`] gives it).
    pub fn is_waiting(&self, id: &str) -> bool {
        self.external.lock().unwrap().waiting.get(id).is_some_and(|until| *until > Instant::now())
    }

    /// Whether this computer's own model is the backup in use: it's turned on and everything
    /// before it in the chain is waiting. While it is, its llama-server stays loaded.
    pub fn local_backup_in_use(&self) -> bool {
        let Some(e) = self.external().filter(|e| e.local_backup) else { return false };
        let Some(main) = e.provider else { return false };
        self.is_waiting(main.id) && e.backups.iter().all(|b| self.is_waiting(&b.id()))
    }

    /// The local llama-server's address while it's serving (also while a cloud service is on).
    pub fn local_base_url(&self) -> Option<String> {
        let inner = self.inner.lock().unwrap();
        (inner.status == "ready" && inner.child.is_some()).then(|| format!("http://127.0.0.1:{}", inner.port))
    }

    /// The local llama-server's key, context and image support (also while a cloud service is on).
    pub fn local_api_key(&self) -> String {
        self.inner.lock().unwrap().api_key.clone()
    }
    pub fn local_ctx(&self) -> Option<u32> {
        self.inner.lock().unwrap().n_ctx
    }
    pub fn local_vision(&self) -> Option<bool> {
        self.inner.lock().unwrap().vision
    }
    pub fn local_model(&self) -> Option<String> {
        self.inner.lock().unwrap().model_id.clone()
    }

    /// The local model llama-server has loaded. With another program on this computer as the
    /// engine: None (its model isn't a file of AlienLink's, and AlienLink's own is stopped). With
    /// a cloud service: the local model while it's running (it can be loaded next to a cloud
    /// service, which uses no memory here), so memory checks and deletes still see it.
    pub fn loaded_model(&self) -> Option<String> {
        match self.external.lock().unwrap().config.as_ref() {
            Some(e) if e.provider.is_none() => return None,
            Some(_) => {
                let inner = self.inner.lock().unwrap();
                return inner.child.is_some().then(|| inner.model_id.clone()).flatten();
            }
            None => {}
        }
        self.inner.lock().unwrap().model_id.clone()
    }

    pub fn logs(&self) -> Vec<String> {
        self.logs.lock().unwrap().iter().cloned().collect()
    }

    fn log_tail(&self, n: usize) -> String {
        let logs = self.logs.lock().unwrap();
        let skip = logs.len().saturating_sub(n);
        logs.iter().skip(skip).cloned().collect::<Vec<_>>().join("\n")
    }

    /// Tells llama-server to end and returns at once. The next start waits until it has exited
    /// (see `wait_until_stopped`); use `stop_and_wait` to wait here.
    pub fn stop(&self) {
        if let Some(mut child) = self.take_child() {
            let _ = child.start_kill();
            self.stopping.lock().unwrap().push(child);
        }
    }

    /// Waits until every llama-server told to stop has exited and its memory is free (up to 15 s
    /// each). Every model load waits here first, so the old model is out before the new one loads.
    pub async fn wait_until_stopped(&self) {
        if !crate::util::wait_for_exits(&self.stopping, Duration::from_secs(15)).await {
            eprintln!("the previous llama-server took more than 15 s to close");
        }
    }

    /// Stops llama-server and waits (up to 15 s) until it has exited and Windows has let go of
    /// its files, so they can be replaced.
    pub async fn stop_and_wait(&self) {
        self.stop();
        self.wait_until_stopped().await;
        // Any other llama-server from this folder (one left by a crash, or a speed test's).
        crate::util::end_processes_in(&self.install_dir());
    }

    fn marker_path(&self) -> PathBuf {
        self.dir.join("loading.json")
    }

    fn last_model_path(&self) -> PathBuf {
        self.dir.join("last-model.json")
    }

    fn session_path(&self) -> PathBuf {
        self.dir.join("session.json")
    }

    /// Notes the model that just finished loading, so the next start loads it again.
    fn remember_loaded(&self, model_id: &str) {
        let note = serde_json::json!({ "model": model_id, "loadedAt": crate::util::now_ms() });
        if let Err(e) = crate::util::write_json_atomic(&self.last_model_path(), &note) {
            eprintln!("couldn't note the loaded model: {e:#}");
        }
    }

    /// The model loaded last (on this run or an earlier one), if any was.
    pub fn last_loaded_model(&self) -> Option<String> {
        let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(self.last_model_path()).ok()?).ok()?;
        v["model"].as_str().map(String::from).filter(|m| !m.is_empty())
    }

    /// Marks this run as open, and says whether the previous one ended normally. A run that crashed
    /// or was ended from outside (Task Manager, a power cut, a freeze) never marks itself closed.
    /// True also on the very first run.
    pub fn begin_session(&self) -> bool {
        let clean = match std::fs::read_to_string(self.session_path()) {
            Ok(s) => serde_json::from_str::<serde_json::Value>(&s).ok().and_then(|v| v["open"].as_bool()) != Some(true),
            Err(_) => true,
        };
        let note = serde_json::json!({ "open": true, "startedAt": crate::util::now_ms() });
        let _ = crate::util::write_json_atomic(&self.session_path(), &note);
        clean
    }

    /// Marks this run as closed normally (on quitting).
    pub fn end_session(&self) {
        let note = serde_json::json!({ "open": false, "endedAt": crate::util::now_ms() });
        let _ = crate::util::write_json_atomic(&self.session_path(), &note);
    }

    /// A model load that started on an earlier run and never finished, as a sentence for the
    /// user: the computer froze or lost power while it loaded (or AlienLink was closed then).
    /// See `LoadMarker`.
    pub fn unfinished_load(&self) -> Option<String> {
        let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(self.marker_path()).ok()?).ok()?;
        let model = v["model"].as_str().map(|m| m.rsplit('/').next().unwrap_or(m).trim_end_matches(".gguf").to_string())?;
        let engine = v["engine"].as_str().unwrap_or("llama.cpp");
        let when = v["startedAt"].as_i64().and_then(chrono::DateTime::from_timestamp_millis).map(|t| {
            t.with_timezone(&chrono::Local).format(" (%-d %B, %H:%M)").to_string()
        });
        Some(format!(
            "{model} didn't finish loading last time{} with the {engine} engine: the computer may have frozen, or \
             AlienLink was closed while it loaded. So it wasn't loaded automatically this time. If the computer froze, \
             install another engine below (Vulkan has run big models on integrated graphics) or load a smaller model.",
            when.unwrap_or_default()
        ))
    }

    /// Shows a problem on the Models page (and wherever the engine's state shows) until the next load.
    pub fn report(&self, app: &AppHandle, problem: String) {
        {
            let mut inner = self.inner.lock().unwrap();
            inner.status = "error".into();
            inner.error = Some(problem);
        }
        self.emit_status(app);
    }

    /// Marks the engine stopped and hands over its process, if one is running.
    fn take_child(&self) -> Option<Child> {
        let mut inner = self.inner.lock().unwrap();
        inner.generation += 1;
        inner.tie = None;
        inner.status = "stopped".into();
        inner.error = None;
        inner.model_id = None;
        inner.n_ctx = None;
        inner.vision = None;
        inner.child.take()
    }

    fn emit_status(&self, app: &AppHandle) {
        let _ = app.emit("engine-status", self.status());
    }

    pub async fn start(
        &self,
        app: &AppHandle,
        http: &reqwest::Client,
        model_path: &Path,
        model_id: &str,
        s: &Settings,
    ) -> anyhow::Result<()> {
        // A speculative-decoding drafter downloaded with the model makes replies faster. If the
        // engine can't use it, load the model without it.
        let Some(drafter) = crate::models::drafter_for(model_path, model_id) else {
            // Without a drafter, the model's own multi-token prediction layers do the same job,
            // when it has them and Settings allows it. If it won't load with them, load it without.
            if !self.wants_mtp(model_path, s).await {
                return self.start_with(app, http, model_path, model_id, s, None, false, None).await;
            }
            return match self.start_with(app, http, model_path, model_id, s, None, true, None).await {
                Err(e) if !e.to_string().contains("interrupted") => {
                    let note = format!("AlienLink: loading without multi-token prediction (MTP), which failed: {e}");
                    self.start_with(app, http, model_path, model_id, s, None, false, Some(&note)).await
                }
                result => result,
            };
        };
        match self.start_with(app, http, model_path, model_id, s, Some(&drafter), false, None).await {
            Err(e) if !e.to_string().contains("interrupted") => {
                let name = drafter.path.file_name().unwrap_or_default().to_string_lossy().to_string();
                let note = format!("AlienLink: loading without the drafter {name}, which failed: {e}");
                self.start_with(app, http, model_path, model_id, s, None, false, Some(&note)).await
            }
            result => result,
        }
    }

    /// Whether to load the model with its own multi-token prediction (MTP) layers: it has them,
    /// Settings allows it, the engine knows `--spec-type draft-mtp`, and no GPU failure made
    /// AlienLink fall back to safer settings this session.
    async fn wants_mtp(&self, model_path: &Path, s: &Settings) -> bool {
        if !s.mtp || *self.safety.lock().unwrap() > 0 || crate::fit::read_header(model_path).mtp_layers == 0 {
            return false;
        }
        match self.server_exe() {
            Some(exe) => self.supports_mtp(&exe).await,
            None => false,
        }
    }

    /// The llama-server arguments a model loads with for speed, as `start` would use them: its
    /// drafter, or else its own MTP layers. Empty when it has neither.
    pub(crate) async fn speculative_args(&self, model_path: &Path, model_id: &str, s: &Settings) -> Vec<String> {
        if let Some(d) = crate::models::drafter_for(model_path, model_id) {
            return vec!["-md".into(), d.path.display().to_string(), "--spec-type".into(), d.spec_type.into()];
        }
        if self.wants_mtp(model_path, s).await {
            return vec!["--spec-type".into(), "draft-mtp".into()];
        }
        Vec::new()
    }

    #[allow(clippy::too_many_arguments)]
    async fn start_with(
        &self,
        app: &AppHandle,
        http: &reqwest::Client,
        model_path: &Path,
        model_id: &str,
        s: &Settings,
        drafter: Option<&crate::models::Drafter>,
        mtp: bool,
        note: Option<&str>,
    ) -> anyhow::Result<()> {
        // Unload the old model and wait until it's really gone before loading the new one.
        self.stop();
        self.wait_until_stopped().await;
        let exe = self
            .server_exe()
            .ok_or_else(|| anyhow!("The llama.cpp engine isn't installed yet. Install it on the Models page."))?;
        if !model_path.exists() {
            bail!("Model file not found: {}", model_path.display());
        }
        // Split models: every part present and named the way llama.cpp looks for it.
        crate::models::prepare_model(model_path)?;
        // A file llama.cpp can't read fails with "unknown model architecture": say why first.
        if let Some(arch) = crate::fit::read_header(model_path).arch {
            if self.knows_arch(&arch) == Some(false) {
                let version = self.install_info().map(|i| format!(" ({})", i.version)).unwrap_or_default();
                bail!(
                    "Your llama.cpp engine{version} doesn't know this model's architecture ({arch}). A newer engine may \
                     support it (Models page, Inference engine). Some GGUF files are made for other programs and \
                     never run in llama.cpp; the model's Hugging Face page says which."
                );
            }
        }
        let port = free_port()?;

        let safety = *self.safety.lock().unwrap();
        let ngl = if safety >= 3 {
            "0".to_string()
        } else if s.gpu_layers < 0 {
            // llama.cpp fits as many layers as the GPU can hold (leaving 1 GB spare) and runs the
            // rest from RAM. "999" forced every layer onto the GPU and failed to load models
            // bigger than its memory ("unable to allocate Vulkan0 buffer").
            "auto".to_string()
        } else {
            s.gpu_layers.to_string()
        };
        // 8-bit KV cache needs flash attention, which safety step 2 (or the user) turns off.
        let kv_q8 = s.kv_cache_q8 && safety < 2 && s.flash_attn != "off";
        // A vision projector (mmproj) next to the model lets it read images.
        let mmproj = find_mmproj(model_path);
        // 0 = Auto: the largest context that fits next to this model (and its projector) in GPU memory.
        let configured = if s.ctx_size == 0 {
            let projector = mmproj.as_ref().and_then(|p| std::fs::metadata(p).ok()).map_or(0, |m| m.len());
            let draft = drafter.and_then(|d| std::fs::metadata(&d.path).ok()).map_or(0, |m| m.len());
            crate::fit::auto_ctx(model_path, crate::models::model_bytes(model_path) + projector + draft, kv_q8)
        } else {
            s.ctx_size
        };
        let ctx = if safety >= 2 { configured.min(4096) } else { configured };

        // Lock the server to AlienLink: a random key on every request but /health (passed in the
        // environment, so it isn't visible in the process list), and no requests from web pages.
        // Without these, any website open in a browser could use the local model.
        let api_key = new_api_key();
        let no_web = self.supports_cors_origins(&exe).await;

        let mut cmd = tokio::process::Command::new(&exe);
        cmd.arg("-m")
            .arg(model_path)
            .args(["--host", "127.0.0.1", "--port", &port.to_string()])
            .args(["--jinja", "--no-webui"])
            .args(["-ngl", &ngl])
            .args(["-c", &ctx.to_string()])
            .env("LLAMA_API_KEY", &api_key);
        if no_web {
            cmd.args(["--cors-origins", "localhost"]);
        }
        if let Some(mmproj) = &mmproj {
            cmd.arg("--mmproj").arg(mmproj);
        }
        if let Some(d) = drafter {
            cmd.arg("-md").arg(&d.path).args(["--spec-type", d.spec_type]);
        } else if mtp {
            // Before the user's own arguments, so a --spec-type of theirs wins.
            cmd.args(["--spec-type", "draft-mtp"]);
        }
        if let Some(t) = s.threads {
            cmd.args(["-t", &t.to_string()]);
        }
        if kv_q8 {
            // Before the user's own arguments, so theirs win. llama.cpp turns on flash attention for it.
            cmd.args(["-ctk", "q8_0", "-ctv", "q8_0"]);
        }
        // Engine options from Settings, also before the user's own arguments.
        if matches!(s.flash_attn.as_str(), "on" | "off") {
            cmd.args(["-fa", &s.flash_attn]);
        }
        if s.prompt_batch > 0 {
            let ub = s.prompt_batch.clamp(64, 4096);
            cmd.args(["-ub", &ub.to_string(), "-b", &ub.max(2048).to_string()]);
        }
        // A model bigger than memory (a big mixture of experts, like DeepSeek V4.1) runs from the
        // SSD: llama.cpp maps the file and the experts used most stay cached in RAM. Its warmup
        // runs every expert once, which would read the whole model from disk before the first
        // reply, so skip it.
        let streams = streams_from_disk(crate::models::model_bytes(model_path));
        if streams {
            cmd.arg("--no-warmup");
        }
        // One conversation at a time, each with the whole context. By default llama-server serves
        // 4 at once from one shared KV cache the size of the context; prompts cached for other
        // chats and agents fill it, and every request then fails with "Context size has been
        // exceeded". Requests from other agents wait their turn instead. (Users can override.)
        cmd.args(["-np", "1"]);
        cmd.args(s.extra_args.split_whitespace());
        // After the user's own arguments, so they win (llama-server keeps the last value).
        if safety >= 1 {
            cmd.args(["-b", "256", "-ub", "256"]);
        }
        if safety >= 2 {
            cmd.args(["-fa", "off"]);
        }
        if let Some(dir) = exe.parent() {
            cmd.current_dir(dir);
        }
        cmd.stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        crate::util::hide_window(&mut cmd);
        crate::util::own_process_group(&mut cmd);

        {
            let mut logs = self.logs.lock().unwrap();
            logs.clear();
            if let Some(note) = note {
                logs.push_back(note.to_string());
            }
            if let Some(d) = drafter {
                logs.push_back(format!(
                    "AlienLink: speculative decoding with {} (--spec-type {})",
                    d.path.file_name().unwrap_or_default().to_string_lossy(),
                    d.spec_type
                ));
            }
            if mtp {
                logs.push_back(
                    "AlienLink: faster replies with the model's built-in multi-token prediction (--spec-type draft-mtp). \
                     Turn it off in Settings › Engine if the model misbehaves."
                        .into(),
                );
            }
            if streams {
                logs.push_back(
                    "AlienLink: the model is bigger than GPU memory and RAM together, so it runs from the SSD \
                     (no warmup). The first replies are slow while the experts it uses most get cached."
                        .into(),
                );
            }
            if safety > 0 {
                logs.push_back(format!(
                    "AlienLink: safer settings after a GPU failure (step {safety} of 3): -ngl {ngl} -c {ctx}{}{}",
                    if safety >= 1 { " -b 256 -ub 256" } else { "" },
                    if safety >= 2 { " -fa off" } else { "" },
                ));
            }
        }
        // Removed whichever way this returns; left behind only if the computer freezes meanwhile.
        let _loading = LoadMarker::new(self.marker_path(), model_id, self.install_info());
        let mut child = cmd.spawn().with_context(|| format!("failed to start {}", exe.display()))?;
        let tie = crate::util::tie_to_app(&child);
        for pipe in [
            child.stdout.take().map(|p| Box::new(p) as Box<dyn tokio::io::AsyncRead + Unpin + Send>),
            child.stderr.take().map(|p| Box::new(p) as Box<dyn tokio::io::AsyncRead + Unpin + Send>),
        ]
        .into_iter()
        .flatten()
        {
            let logs = self.logs.clone();
            let app = app.clone();
            tokio::spawn(async move {
                let mut lines = BufReader::new(pipe).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    let _ = app.emit("engine-log", &line);
                    let mut logs = logs.lock().unwrap();
                    if logs.len() >= MAX_LOG_LINES {
                        logs.pop_front();
                    }
                    logs.push_back(line);
                }
            });
        }

        let generation = {
            let mut inner = self.inner.lock().unwrap();
            inner.generation += 1;
            inner.child = Some(child);
            inner.tie = Some(tie);
            inner.port = port;
            inner.api_key = api_key.clone();
            inner.model_id = Some(model_id.to_string());
            inner.status = "starting".into();
            inner.error = None;
            inner.generation
        };
        self.emit_status(app);

        let health = format!("http://127.0.0.1:{port}/health");
        let deadline = Instant::now() + Duration::from_secs(15 * 60);
        loop {
            tokio::time::sleep(Duration::from_millis(400)).await;
            if self.inner.lock().unwrap().generation != generation {
                bail!("Model load was interrupted by another load or stop.");
            }
            let st = self.status();
            if st.status == "error" {
                self.emit_status(app);
                bail!(st.error.unwrap_or_else(|| "llama-server failed to start".into()));
            }
            if let Ok(r) = http.get(&health).timeout(Duration::from_secs(2)).send().await {
                if r.status().is_success() {
                    let (n_ctx, vision) = Self::fetch_props(http, port, &api_key).await;
                    {
                        let mut inner = self.inner.lock().unwrap();
                        // The context actually passed (Auto resolves to a number), if the server didn't say.
                        inner.n_ctx = n_ctx.or(Some(ctx));
                        inner.vision = vision;
                        inner.status = "ready".into();
                    }
                    // The next start loads this one again (unless this run doesn't end normally).
                    self.remember_loaded(model_id);
                    self.emit_status(app);
                    return Ok(());
                }
            }
            if Instant::now() > deadline {
                self.stop();
                self.emit_status(app);
                bail!("Timed out waiting for the model to load.");
            }
        }
    }
}

/// Whether a model of `bytes` is bigger than what GPU memory and RAM can hold for models (the same
/// shares the Models page uses), so llama.cpp will read parts of it from disk while it runs.
pub(crate) fn streams_from_disk(bytes: u64) -> bool {
    let info = crate::fit::info();
    let room = match info.gpu_budget {
        Some(budget) => budget,
        None => info.ram_total / 10 * 7 + info.vram_total.unwrap_or(0) / 100 * 85,
    };
    room > 0 && bytes > room
}

/// The vision projector (`*mmproj*.gguf`) in the model's folder, if one was downloaded.
/// Prefers F16 over BF16 (wider GPU support), then any other.
pub fn find_mmproj(model_path: &Path) -> Option<PathBuf> {
    let dir = model_path.parent()?;
    let mut found: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| {
            let n = p.file_name().map(|n| n.to_string_lossy().to_lowercase()).unwrap_or_default();
            n.contains("mmproj") && n.ends_with(".gguf")
        })
        .collect();
    let rank = |p: &PathBuf| {
        let n = p.file_name().map(|n| n.to_string_lossy().to_lowercase()).unwrap_or_default();
        if n.contains("f16") && !n.contains("bf16") { 0 } else if n.contains("bf16") { 1 } else { 2 }
    };
    found.sort_by_key(rank);
    found.into_iter().next()
}

pub(crate) fn free_port() -> anyhow::Result<u16> {
    let l = std::net::TcpListener::bind("127.0.0.1:0")?;
    Ok(l.local_addr()?.port())
}

/// Starts the engine with `wanted` (or the current/default model) unless it's already serving it.
/// Returns the server's base URL.
pub async fn ensure_model(state: &AppState, app: &AppHandle, wanted: Option<String>) -> anyhow::Result<String> {
    let _guard = state.engine.start_lock.lock().await;
    if let Some(ext) = state.engine.external() {
        let cloud = ext.provider.is_some();
        // Another program on this computer (Strata, LM Studio …) shares this computer's memory:
        // AlienLink doesn't load its own models next to it, and stops its own first.
        if !cloud {
            if let Some(id) = wanted {
                let name = id.rsplit('/').next().unwrap_or(&id).trim_end_matches(".gguf").to_string();
                bail!(
                    "AlienLink is using another program on this computer as its engine (Settings › Engine), so it \
                     doesn't load its own models next to it. Turn that off to load {name}."
                );
            }
            if state.engine.local_running() {
                state.engine.stop_and_wait().await;
            }
            return state.engine.connect_external(app, &state.http).await;
        }
        // A cloud service uses no memory here: a model loaded on this computer stays loaded (for
        // chats set to "This computer"), and one can be loaded (below) as usual.
        if wanted.is_none() {
            return state.engine.connect_external(app, &state.http).await;
        }
    }
    let loaded = state.engine.loaded_model();
    if let Some(url) = state.engine.local_base_url() {
        if wanted.is_none() || wanted == loaded {
            return Ok(url);
        }
    }
    let settings = state.settings.read().await.clone();
    let target = wanted
        .or(loaded)
        .or(settings.default_model.clone())
        .ok_or_else(|| anyhow!("No model is loaded. Download one on the Models page, then load it."))?;
    let path = state.models_dir().await.join(&target);
    // The image model may be holding the GPU memory this model needs: stopped and gone first.
    state.images.release_for_chat(crate::models::model_bytes(&path), shared_gpu_budget(state).await).await;
    state.engine.start(app, &state.http, &path, &target, &settings).await?;
    state.engine.local_base_url().ok_or_else(|| anyhow!("Engine stopped unexpectedly"))
}

/// Loads AlienLink's own model as the backup for cloud services that are all out of quota (the
/// model loaded last, else the default), unless it's already serving. Returns its address.
pub async fn ensure_local_backup(state: &AppState, app: &AppHandle) -> anyhow::Result<String> {
    let _guard = state.engine.start_lock.lock().await;
    if let Some(url) = state.engine.local_base_url() {
        return Ok(url);
    }
    let settings = state.settings.read().await.clone();
    let target = state
        .engine
        .last_loaded_model()
        .or(settings.default_model.clone())
        .ok_or_else(|| anyhow!("There's no model on this computer to answer instead. Download one on the Models page."))?;
    let path = state.models_dir().await.join(&target);
    if !path.exists() {
        bail!("The model on this computer ({target}) isn't there any more. Download one on the Models page.");
    }
    state.images.release_for_chat(crate::models::model_bytes(&path), shared_gpu_budget(state).await).await;
    state.engine.start(app, &state.http, &path, &target, &settings).await?;
    state.engine.local_base_url().ok_or_else(|| anyhow!("The engine on this computer stopped unexpectedly"))
}

/// GPU memory the chat model and the image model have to share, so AlienLink can keep them from
/// filling it together. A Mac's GPU share of RAM, or elsewhere the GPU llama.cpp uses: an
/// integrated GPU's share of RAM (about 36 GB of 64 GB on an Intel Core Ultra laptop), or a
/// graphics card's memory. Overfilling an integrated GPU's share froze a whole Windows PC with a
/// 31 GB chat model and an 11 GB image model loaded together. None when it can't be told.
pub async fn shared_gpu_budget(state: &AppState) -> Option<u64> {
    if let Some(budget) = crate::fit::info().gpu_budget {
        return Some(budget);
    }
    state.engine.gpu_device().await.map(|(_, bytes)| bytes)
}

/// Marks a model load in progress with a small file in the engine folder, removed when the load
/// ends in any normal way (loaded, failed, interrupted). A load that freezes the computer never
/// removes it, so the next start knows not to load that model automatically again: on 3 December
/// 2026 loading a 31 GB model with the SYCL engine froze an Intel laptop, and loading it again at
/// start-up froze it again.
struct LoadMarker(PathBuf);

impl LoadMarker {
    fn new(path: PathBuf, model_id: &str, engine: Option<InstallInfo>) -> Self {
        let engine = engine.map_or("llama.cpp".to_string(), |i| format!("{} {}", i.backend, i.version));
        let note = serde_json::json!({ "model": model_id, "engine": engine, "startedAt": crate::util::now_ms() });
        if let Err(e) = crate::util::write_json_atomic(&path, &note) {
            eprintln!("couldn't note the model load: {e:#}");
        }
        Self(path)
    }
}

impl Drop for LoadMarker {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// A file named `name` in `dir` or a few folders down (builds unpack with or without a folder of
/// their own).
pub(crate) fn find_file(dir: &Path, name: &str) -> Option<PathBuf> {
    walkdir::WalkDir::new(dir)
        .max_depth(4)
        .into_iter()
        .filter_map(Result::ok)
        .find(|e| e.file_type().is_file() && e.file_name() == name)
        .map(|e| e.into_path())
}

/// A note on one of the user's extra llama-server arguments.
#[derive(Serialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ArgNote {
    pub arg: String,
    /// "error": llama-server won't start with it. "warn": it replaces a setting, or does nothing.
    pub level: &'static str,
    pub message: String,
}

/// What an option AlienLink handles itself does to it, if it's one of those.
fn managed_option(flag: &str) -> Option<(&'static str, &'static str)> {
    Some(match flag {
        "-m" | "--model" | "--host" | "--port" | "--api-key" | "--api-key-file" => {
            ("error", "AlienLink sets this itself. Changing it stops the app from reaching the model.")
        }
        "-c" | "--ctx-size" => ("warn", "Replaces Context size above."),
        "-ngl" | "--gpu-layers" | "--n-gpu-layers" => ("warn", "Replaces GPU layers above."),
        "-t" | "--threads" => ("warn", "Replaces CPU threads above."),
        "-fa" | "--flash-attn" => ("warn", "Replaces Flash attention above."),
        "-ub" | "--ubatch-size" | "-b" | "--batch-size" => ("warn", "Replaces Prompt batch size above."),
        "-ctk" | "--cache-type-k" | "-ctv" | "--cache-type-v" => ("warn", "Replaces Compact context memory above."),
        "--spec-type" | "-md" | "--model-draft" | "--spec-draft-model" => {
            ("warn", "Replaces faster replies (MTP, or the drafter downloaded with the model).")
        }
        "-np" | "--parallel" => (
            "warn",
            "AlienLink serves one chat at a time with the whole context; more slots split the context between them.",
        ),
        "--mmproj" => ("warn", "Replaces the vision file AlienLink finds next to the model."),
        "--temp" | "--temperature" | "--top-k" | "--top-p" | "--min-p" | "--repeat-penalty" | "--presence-penalty"
        | "--frequency-penalty" => ("warn", "No effect: every request sets this from Reply style. Set it there."),
        "--mlock" | "-lm" | "--load-mode" => (
            "warn",
            "Changes how the model is held in memory. Locking it in RAM (mlock) with integrated graphics keeps it in \
             memory twice, which can run the computer out of memory and freeze it.",
        ),
        "--jinja" | "--no-webui" | "--cors-origins" => ("warn", "AlienLink already sets this."),
        _ => return None,
    })
}

/// Notes on `args` (extra llama-server arguments). `help`: the installed engine's `--help`, to
/// spot options it doesn't know (None when it isn't installed or can't be asked).
fn arg_notes(args: &str, help: Option<&str>) -> Vec<ArgNote> {
    static FLAG: std::sync::LazyLock<regex::Regex> =
        std::sync::LazyLock::new(|| regex::Regex::new(r"(?:^|[\s,\[])(--?[A-Za-z][A-Za-z0-9-]*)").unwrap());
    let known: std::collections::HashSet<&str> =
        help.map(|h| FLAG.captures_iter(h).filter_map(|c| c.get(1)).map(|m| m.as_str()).collect()).unwrap_or_default();
    let mut notes: Vec<ArgNote> = Vec::new();
    for token in args.split_whitespace() {
        let flag = token.split('=').next().unwrap_or(token);
        // Options start with "-"; a negative number ("-1") is a value.
        let is_flag = flag.len() > 1 && flag.starts_with('-') && !flag[1..].starts_with(|c: char| c.is_ascii_digit() || c == '.');
        if !is_flag || notes.iter().any(|n| n.arg == flag) {
            continue;
        }
        // Unknown first: an option this engine doesn't have stops it from starting at all (newer
        // builds dropped some, e.g. --mlock and --no-mmap became --load-mode).
        let note = if help.is_some() && !known.contains(flag) {
            Some((
                "error",
                "This engine doesn't know this option, so llama-server would refuse to start and no model would load. \
                 Check the spelling, or remove it."
                    .to_string(),
            ))
        } else {
            managed_option(flag).map(|(level, message)| (level, message.to_string()))
        };
        if let Some((level, message)) = note {
            notes.push(ArgNote { arg: flag.to_string(), level, message });
        }
    }
    notes
}

/// The first device in `llama-server --list-devices` output, e.g.
/// "  Vulkan0: Intel(R) Graphics (37043 MiB, 36275 MiB free)": its name and total memory.
fn first_device(list: &str) -> Option<(String, u64)> {
    static DEVICE: std::sync::LazyLock<regex::Regex> =
        std::sync::LazyLock::new(|| regex::Regex::new(r"^\s*[A-Za-z]+\d+:\s*(.+?)\s*\((\d+) MiB").unwrap());
    list.lines().find_map(|line| {
        let c = DEVICE.captures(line)?;
        Some((c[1].to_string(), c[2].parse::<u64>().ok()? << 20))
    })
}

/// Restarts the loaded model, e.g. so a newly downloaded vision projector is picked up.
pub async fn reload_model(state: &AppState, app: &AppHandle) -> anyhow::Result<()> {
    if state.engine.external().is_some() {
        bail!("AlienLink is using an external engine (Settings › Engine); there's no model of its own to reload.");
    }
    let _guard = state.engine.start_lock.lock().await;
    let settings = state.settings.read().await.clone();
    let target = state
        .engine
        .loaded_model()
        .or(settings.default_model.clone())
        .ok_or_else(|| anyhow!("No model is loaded."))?;
    let path = state.models_dir().await.join(&target);
    state.images.release_for_chat(crate::models::model_bytes(&path), shared_gpu_budget(state).await).await;
    state.engine.start(app, &state.http, &path, &target, &settings).await
}

// ---------- installing llama.cpp ----------

#[derive(Deserialize)]
struct GhRelease {
    tag_name: String,
    assets: Vec<GhAsset>,
}

#[derive(Deserialize, Clone)]
struct GhAsset {
    name: String,
    size: u64,
    browser_download_url: String,
    /// "sha256:<hex>", which GitHub lists for release files.
    #[serde(default)]
    digest: Option<String>,
}

fn os_tag() -> &'static str {
    if cfg!(windows) {
        "win"
    } else if cfg!(target_os = "macos") {
        "macos"
    } else {
        "ubuntu"
    }
}

fn arch_tag() -> &'static str {
    if cfg!(target_arch = "aarch64") { "arm64" } else { "x64" }
}

/// CUDA version the installed NVIDIA driver supports, from `nvidia-smi`'s header.
async fn driver_cuda_version() -> Option<(u32, u32)> {
    let mut cmd = tokio::process::Command::new("nvidia-smi");
    crate::util::hide_window(&mut cmd);
    let out = cmd.output().await.ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    let v = parse_cuda_version(&text)?;
    let mut it = v.split('.');
    Some((it.next()?.parse().ok()?, it.next().unwrap_or("0").parse().ok()?))
}

/// The CUDA version from `nvidia-smi`'s header. Drivers up to the 500s print
/// "CUDA Version: 12.4"; newer ones (610+) print "CUDA UMD Version: 13.3".
pub(crate) fn parse_cuda_version(nvidia_smi: &str) -> Option<String> {
    static RE: std::sync::LazyLock<regex::Regex> =
        std::sync::LazyLock::new(|| regex::Regex::new(r"CUDA (?:UMD )?Version:\s*(\d+\.\d+)").unwrap());
    RE.captures(nvidia_smi).map(|c| c[1].to_string())
}

pub async fn detect_backend() -> String {
    if cfg!(target_os = "macos") {
        "metal".into()
    } else if driver_cuda_version().await.is_some() {
        "cuda".into()
    } else if cfg!(windows) {
        "vulkan".into()
    } else {
        "cpu".into()
    }
}

fn parse_ver(s: &str) -> Option<(u32, u32)> {
    let mut it = s.split('.');
    Some((it.next()?.parse().ok()?, it.next().unwrap_or("0").parse().ok()?))
}

/// The backend part of an asset name: "cuda-13.5", "vulkan", "cpu", or "" for the plain build.
fn backend_part<'a>(name: &'a str, os: &str, arch: &str) -> Option<&'a str> {
    let start = name.find(&format!("-bin-{os}-"))? + format!("-bin-{os}-").len();
    let rest = &name[start..];
    let end = rest.rfind(arch)?;
    Some(rest[..end].trim_end_matches('-'))
}

fn pick_assets(release: &GhRelease, backend: &str, driver_cuda: Option<(u32, u32)>) -> Option<Vec<GhAsset>> {
    let (os, arch) = (os_tag(), arch_tag());
    let archive = |n: &str| n.ends_with(".zip") || n.ends_with(".tar.gz");
    let mains: Vec<(&GhAsset, &str)> = release
        .assets
        .iter()
        .filter(|a| a.name.starts_with("llama-") && archive(&a.name))
        .filter_map(|a| backend_part(&a.name, os, arch).map(|b| (a, b)))
        .collect();

    match backend {
        "cuda" => {
            let mut best: Option<(&GhAsset, (u32, u32), &str)> = None;
            for (a, b) in &mains {
                let Some(v) = b.strip_prefix("cuda-").and_then(parse_ver) else { continue };
                if driver_cuda.is_some_and(|d| v > d) {
                    continue;
                }
                if best.is_none_or(|(_, bv, _)| v > bv) {
                    best = Some((a, v, b));
                }
            }
            let (main, _, b) = best?;
            let mut out = vec![main.clone()];
            // Windows builds ship the CUDA runtime DLLs separately.
            if os == "win" {
                if let Some(rt) = release
                    .assets
                    .iter()
                    .find(|a| a.name.starts_with("cudart-") && a.name.contains(&format!("-bin-{os}-{b}-{arch}")))
                {
                    out.push(rt.clone());
                }
            }
            Some(out)
        }
        "vulkan" => mains.iter().find(|(_, b)| *b == "vulkan").map(|(a, _)| vec![(*a).clone()]),
        // Intel's own GPU engine (oneAPI); the build includes the runtime it needs. On Intel
        // graphics it's often much faster than Vulkan at reading prompts.
        "sycl" => mains.iter().find(|(_, b)| b.starts_with("sycl")).map(|(a, _)| vec![(*a).clone()]),
        _ => mains
            .iter()
            .find(|(_, b)| *b == "cpu" || b.is_empty())
            .map(|(a, _)| vec![(*a).clone()]),
    }
}

pub(crate) async fn extract(archive: &Path, dest: &Path) -> anyhow::Result<()> {
    // bsdtar ships with Windows 10+ and macOS and reads both .zip and .tar.gz.
    let mut cmd = tokio::process::Command::new("tar");
    cmd.arg("-xf").arg(archive).arg("-C").arg(dest);
    crate::util::hide_window(&mut cmd);
    let out = cmd.output().await.context("couldn't run `tar` to extract the download")?;
    if !out.status.success() {
        bail!("extracting {} failed: {}", archive.display(), String::from_utf8_lossy(&out.stderr));
    }
    Ok(())
}

pub async fn install(state: Arc<AppState>, app: AppHandle, backend: String) -> anyhow::Result<InstallInfo> {
    // Macs only have the Metal build; a CUDA/Vulkan choice carried over from settings would find nothing.
    let backend = if backend == "auto" || backend.is_empty() || cfg!(target_os = "macos") {
        detect_backend().await
    } else {
        backend
    };
    let driver_cuda = driver_cuda_version().await;

    let releases: Vec<GhRelease> = state
        .http
        .get("https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=15")
        .header("Accept", "application/vnd.github+json")
        .send()
        .await?
        .error_for_status()
        .context("couldn't list llama.cpp releases on GitHub")?
        .json()
        .await?;
    let (release, assets) = releases
        .iter()
        .filter(|r| r.tag_name.starts_with('b'))
        .find_map(|r| pick_assets(r, &backend, driver_cuda).map(|a| (r, a)))
        .ok_or_else(|| anyhow!("No llama.cpp build found for {} {} ({backend})", os_tag(), arch_tag()))?;

    let id = format!("engine-{}", release.tag_name);
    let total: u64 = assets.iter().map(|a| a.size).sum();
    let label = format!("llama.cpp {} ({backend})", release.tag_name);
    let cancel = state.downloads.begin(&app, &id, "engine", &label, Some(total));

    let result: anyhow::Result<InstallInfo> = async {
        let tmp = state.tmp_dir();
        let mut done = 0u64;
        let mut files = Vec::new();
        let mut verified = true;
        for a in &assets {
            let dest = tmp.join(&a.name);
            let base = done;
            let sha256 = a.digest.as_deref().and_then(|d| d.strip_prefix("sha256:"));
            verified &= crate::download::fetch_to_file(&state.http, &a.browser_download_url, &dest, None, sha256, &cancel, |n, speed| {
                state.downloads.progress(&app, &id, base + n, speed)
            })
            .await?;
            done += a.size;
            files.push(dest);
        }
        state.downloads.update(&app, &id, |p| {
            p.status = "extracting".into();
            p.verified = verified;
        });

        // Unpacked next to the installed engine, which keeps working meanwhile.
        let install_dir = state.engine.install_dir();
        let incoming = state.engine.dir.join("incoming");
        if incoming.exists() {
            tokio::fs::remove_dir_all(&incoming).await.context("couldn't clear an earlier, unfinished install")?;
        }
        tokio::fs::create_dir_all(&incoming).await?;
        for f in &files {
            extract(f, &incoming).await?;
        }
        if find_file(&incoming, if cfg!(windows) { "llama-server.exe" } else { "llama-server" }).is_none() {
            let _ = tokio::fs::remove_dir_all(&incoming).await;
            bail!("llama-server wasn't found in the downloaded build");
        }
        // Swap it in: no model loads meanwhile, and the running one has fully exited first, so
        // Windows lets go of its files. If the old engine can't be moved, it stays as it was.
        {
            let _no_loads = state.engine.start_lock.lock().await;
            state.engine.stop_and_wait().await;
            state.engine.emit_status(&app);
            if let Err(e) = crate::util::replace_dir(&install_dir, &incoming).await {
                let _ = tokio::fs::remove_dir_all(&incoming).await;
                return Err(e);
            }
        }
        for f in &files {
            let _ = tokio::fs::remove_file(f).await;
            let _ = tokio::fs::remove_file(crate::download::checksum_record(f)).await;
        }
        // The new build may know options the old one didn't.
        *state.engine.help.lock().unwrap() = None;
        *state.engine.devices.lock().unwrap() = None;
        let info = InstallInfo {
            version: release.tag_name.clone(),
            backend: backend.clone(),
            assets: assets.iter().map(|a| a.name.clone()).collect(),
        };
        crate::util::write_json_atomic(&state.engine.dir.join("engine.json"), &info)?;
        Ok(info)
    }
    .await;

    let unit = result.as_ref().map(|_| ()).map_err(|e| anyhow!("{e:#}"));
    state.downloads.finish(&app, &id, &unit);
    state.engine.emit_status(&app);
    result
}

/// A plain explanation for the usual reasons llama-server fails to load a model, from its log.
pub fn explain_exit(log: &str, version: Option<&str>) -> Option<String> {
    static UNKNOWN_ARCH: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| regex::Regex::new(r"unknown model architecture: '([^']+)'").unwrap());
    if let Some(c) = UNKNOWN_ARCH.captures(log) {
        let engine = version.map_or("The installed llama.cpp".to_string(), |v| format!("llama.cpp {v}"));
        return Some(format!(
            "{engine} doesn't know this model's type (\"{}\"). Either the file is made for a different \
             program (some repos target their own engine, e.g. MLX or a custom fork), or it needs a newer \
             llama.cpp: try Update on the Models page. Your other models are not affected.",
            &c[1]
        ));
    }
    if log.contains("dflash requires ctx_other") {
        return crate::fit::not_a_chat_model("dflash").map(str::to_string);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_load_that_froze_the_computer_is_reported_at_the_next_start() {
        let dir = std::env::temp_dir().join(format!("alienlink-marker-{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&dir).unwrap();
        let engine = Engine::new(dir.clone());
        assert!(engine.unfinished_load().is_none());
        // The computer froze while loading: the marker is never removed.
        let sycl = InstallInfo { version: "b12957".into(), backend: "sycl".into(), assets: vec![] };
        std::mem::forget(LoadMarker::new(engine.marker_path(), "unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf", Some(sycl)));
        let note = engine.unfinished_load().unwrap();
        assert!(note.starts_with("Qwen3.8-27B-UD-Q8_K_XL didn't finish loading last time"), "{note}");
        assert!(note.contains("with the sycl b12957 engine") && note.contains("wasn't loaded automatically"), "{note}");
        // A load that ends in any normal way (loaded, failed) leaves nothing behind.
        drop(LoadMarker::new(engine.marker_path(), "m.gguf", None));
        assert!(engine.unfinished_load().is_none());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn the_next_start_loads_the_last_model_unless_the_app_crashed() {
        let dir = std::env::temp_dir().join(format!("alienlink-session-{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&dir).unwrap();
        let engine = Engine::new(dir.clone());
        // First run ever: nothing remembered, and nothing to call a crash.
        assert!(engine.begin_session());
        assert_eq!(engine.last_loaded_model(), None);
        engine.remember_loaded("unsloth/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf");
        engine.remember_loaded("mistralai/Ministral-3-14B-GGUF/Ministral-3-14B-Q4_K_M.gguf");
        assert_eq!(engine.last_loaded_model().as_deref(), Some("mistralai/Ministral-3-14B-GGUF/Ministral-3-14B-Q4_K_M.gguf"));
        // Quit normally: the next run starts clean and remembers the model.
        engine.end_session();
        let next = Engine::new(dir.clone());
        assert!(next.begin_session(), "closed normally");
        assert_eq!(next.last_loaded_model().as_deref(), Some("mistralai/Ministral-3-14B-GGUF/Ministral-3-14B-Q4_K_M.gguf"));
        // This run never marks itself closed (a crash, a freeze, Task Manager): the next one knows.
        let after_crash = Engine::new(dir.clone());
        assert!(!after_crash.begin_session(), "the run before didn't close normally");
        // Once it quits normally again, the start after that is clean.
        after_crash.end_session();
        assert!(Engine::new(dir.clone()).begin_session());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn picks_each_backends_build() {
        let (os, arch) = (os_tag(), arch_tag());
        let asset = |name: String| GhAsset { name, size: 1, browser_download_url: String::new(), digest: None };
        let release = GhRelease {
            tag_name: "b9000".into(),
            assets: ["vulkan", "sycl", "cpu", "cuda-12.4"]
                .iter()
                .map(|b| asset(format!("llama-b9000-bin-{os}-{b}-{arch}.zip")))
                .chain([asset(format!("cudart-llama-bin-{os}-cuda-12.4-{arch}.zip"))])
                .collect(),
        };
        let pick = |b: &str| pick_assets(&release, b, Some((12, 4))).map(|v| v[0].name.clone());
        assert_eq!(pick("sycl"), Some(format!("llama-b9000-bin-{os}-sycl-{arch}.zip")));
        assert_eq!(pick("vulkan"), Some(format!("llama-b9000-bin-{os}-vulkan-{arch}.zip")));
        assert_eq!(pick("cpu"), Some(format!("llama-b9000-bin-{os}-cpu-{arch}.zip")));
        // A release without a SYCL build: none from it (an older release may have one).
        let no_sycl = GhRelease { tag_name: "b9001".into(), assets: vec![asset(format!("llama-b9001-bin-{os}-vulkan-{arch}.zip"))] };
        assert!(pick_assets(&no_sycl, "sycl", None).is_none());
    }

    #[test]
    fn explains_extra_arguments() {
        let help = "-t,    --threads N   number of threads\n-fa,   --flash-attn [on|off|auto]\n--temp, --temperature N\n\
                    --prio N   set priority\n--no-mmap, --mmap   whether to memory-map\n-ub,   --ubatch-size N\n\
                    --top-k N\n--port PORT";
        let notes = arg_notes("--prio 1 --temp 0.6 --no-mmap --prio 2 -fa on --cache-reus 256 --top-k=20 --port 9", Some(help));
        let got: Vec<(&str, &str)> = notes.iter().map(|n| (n.arg.as_str(), n.level)).collect();
        assert_eq!(
            got,
            vec![("--temp", "warn"), ("-fa", "warn"), ("--cache-reus", "error"), ("--top-k", "warn"), ("--port", "error")],
            "{notes:#?}"
        );
        assert!(notes[0].message.contains("Reply style"));
        // A negative value isn't an option; without the engine, only the known cases are noted.
        assert!(arg_notes("--prio -1", Some(help)).is_empty());
        assert_eq!(arg_notes("--anything --mlock", None).len(), 1);
        // An option this engine dropped is an error, even one AlienLink has its own note for.
        assert_eq!(arg_notes("--mlock", Some(help))[0].level, "error");
    }

    #[test]
    fn reads_the_gpu_from_list_devices() {
        // This laptop's integrated GPU (Vulkan build).
        let out = "load_backend: loaded Vulkan backend from ggml-vulkan.dll\nAvailable devices:\n  Vulkan0: Intel(R) Graphics (37043 MiB, 36275 MiB free)\n";
        assert_eq!(first_device(out), Some(("Intel(R) Graphics".to_string(), 37043 << 20)));
        // The first of several (CUDA build).
        let out = "Available devices:\n  CUDA0: NVIDIA GeForce RTX 4070 (12282 MiB, 11000 MiB free)\n  CUDA1: NVIDIA GeForce RTX 3060 (12288 MiB, 12000 MiB free)\n";
        assert_eq!(first_device(out).map(|d| d.1), Some(12282 << 20));
        // CPU-only build: no GPU.
        assert_eq!(first_device("Available devices:\n"), None);
    }

    #[test]
    fn explains_unknown_architectures() {
        let log = "E llama_model_load: error loading model: unknown model architecture: 'deepseek4-vision'\nE srv load_model: failed";
        let why = explain_exit(log, Some("b12780")).unwrap();
        assert!(why.starts_with("llama.cpp b12780 doesn't know this model's type (\"deepseek4-vision\")"), "{why}");
        assert!(explain_exit("E llama_init_from_model: dflash requires ctx_other to be set", None).unwrap().contains("draft model"));
        assert_eq!(explain_exit("out of memory", None), None);
    }

    #[test]
    fn reads_cuda_version_from_old_and_new_drivers() {
        // Driver 610.88 (this PC's RTX 4090): "CUDA UMD Version".
        let new = "| NVIDIA-SMI 610.88                 KMD Version: 610.88        CUDA UMD Version: 13.3     |";
        assert_eq!(parse_cuda_version(new).as_deref(), Some("13.3"));
        let old = "| NVIDIA-SMI 560.94                 Driver Version: 560.94         CUDA Version: 12.6     |";
        assert_eq!(parse_cuda_version(old).as_deref(), Some("12.6"));
        assert_eq!(parse_cuda_version("no GPU here"), None);
    }

    /// A process running from the engine folder is ended; one running from elsewhere is not.
    #[test]
    fn end_leftovers_only_touches_the_engine_folder() {
        let root = std::env::temp_dir().join(format!("alienlink-leftover-{}", std::process::id()));
        let engine = Engine::new(root.clone());
        std::fs::create_dir_all(engine.install_dir()).unwrap();
        let (src, args): (PathBuf, Vec<&str>) = if cfg!(windows) {
            (PathBuf::from(r"C:\Windows\System32\PING.EXE"), vec!["-n", "60", "127.0.0.1"])
        } else {
            (PathBuf::from("/bin/sleep"), vec!["60"])
        };
        let inside = engine.install_dir().join(src.file_name().unwrap());
        std::fs::copy(&src, &inside).unwrap();
        let mut leftover = std::process::Command::new(&inside).args(&args).stdout(Stdio::null()).spawn().unwrap();
        let mut other = std::process::Command::new(&src).args(&args).stdout(Stdio::null()).spawn().unwrap();
        std::thread::sleep(Duration::from_millis(500));

        assert_eq!(engine.end_leftovers(), 1);
        std::thread::sleep(Duration::from_millis(500));
        assert!(leftover.try_wait().unwrap().is_some(), "the engine-folder process should have ended");
        assert!(other.try_wait().unwrap().is_none(), "a process from elsewhere must keep running");

        let _ = other.kill();
        let _ = other.wait();
        let _ = std::fs::remove_dir_all(&root);
    }
}

/// Whether `bytes` holds `s` followed by a NUL, as a C string literal in a compiled library.
fn contains_cstr(bytes: &[u8], s: &str) -> bool {
    let needle = [s.as_bytes(), b"\0"].concat();
    !s.is_empty() && bytes.windows(needle.len()).any(|w| w == needle)
}

#[cfg(test)]
mod arch_tests {
    #[test]
    fn finds_c_strings() {
        let lib = b"\0llama\0qwen3moe\0deepseek41\0";
        assert!(super::contains_cstr(lib, "qwen3moe"));
        assert!(super::contains_cstr(lib, "deepseek41"));
        assert!(!super::contains_cstr(lib, "deepseek4"));
        assert!(!super::contains_cstr(lib, "deepseek4-vision"));
        assert!(!super::contains_cstr(lib, ""));
    }
}

#[cfg(test)]
mod external_tests {
    use super::*;
    use tokio::io::AsyncWriteExt;

    #[test]
    fn engine_addresses_are_made_usable() {
        assert_eq!(normalize_engine_url("127.0.0.1:8080").as_deref(), Some("http://127.0.0.1:8080"));
        assert_eq!(normalize_engine_url(" http://localhost:1234/v1/ ").as_deref(), Some("http://localhost:1234"));
        assert_eq!(normalize_engine_url("https://box.lan:11434/v1").as_deref(), Some("https://box.lan:11434"));
        assert_eq!(normalize_engine_url(""), None);
        assert_eq!(normalize_engine_url("ftp://127.0.0.1"), None);
        assert_eq!(normalize_engine_url("http://"), None);
        assert_eq!(normalize_engine_url("http://a b"), None);
    }

    #[test]
    fn reads_model_lists_of_each_kind() {
        let openai = serde_json::json!({ "object": "list", "data": [{ "id": "strata" }, { "id": "qwen4-35b" }] });
        assert_eq!(model_ids(&openai), ["strata", "qwen4-35b"]);
        let ollama = serde_json::json!({ "models": [{ "name": "llama3.2:3b" }] });
        assert_eq!(model_ids(&ollama), ["llama3.2:3b"]);
        assert!(model_ids(&serde_json::json!({})).is_empty());
    }

    #[test]
    fn settings_turn_the_external_engine_on_and_off() {
        let mut s = Settings::default();
        s.external_engine.url = "127.0.0.1:8080/v1".into();
        assert_eq!(External::from_settings(&s), None, "off unless enabled");
        s.external_engine.enabled = true;
        s.external_engine.model = " strata ".into();
        s.external_engine.api_key = Some(" k ".into());
        let ext = External::from_settings(&s).unwrap();
        assert_eq!(ext, External { url: "http://127.0.0.1:8080".into(), api_key: "k".into(), model: "strata".into(), ctx: 0, provider: None, backups: vec![], local_backup: false });
        assert_eq!(ext.api_base(), "http://127.0.0.1:8080/v1");
        s.external_engine.url = "not an address".into();
        assert_eq!(External::from_settings(&s), None);
        // A cloud service: its own address, whatever the address field says, and its name.
        s.external_engine.provider = "gemini".into();
        let ext = External::from_settings(&s).unwrap();
        assert_eq!(ext.api_base(), "https://generativelanguage.googleapis.com/v1beta/openai");
        assert_eq!(ext.label(), "Google Gemini");
    }

    #[test]
    fn requests_go_where_the_service_listens() {
        let engine = Engine::new(std::env::temp_dir().join("alienlink-target-test"));
        let local = engine.chat_target("http://127.0.0.1:5000");
        assert_eq!((local.url.as_str(), local.api), ("http://127.0.0.1:5000/v1/chat/completions", ChatApi::Local));
        let claude = crate::cloud::provider("anthropic");
        engine.set_external(Some(External { url: "x".into(), api_key: "k".into(), provider: claude, ..Default::default() }));
        let t = engine.chat_target("ignored");
        assert_eq!((t.url.as_str(), t.api, t.api_key.as_str()), ("https://api.anthropic.com/v1/messages", ChatApi::Anthropic, "k"));
        engine.set_external(Some(External { url: "x".into(), provider: crate::cloud::provider("openai"), ..Default::default() }));
        let t = engine.chat_target("ignored");
        assert_eq!((t.url.as_str(), t.api), ("https://api.openai.com/v1/chat/completions", ChatApi::OpenAiCloud));
        assert_eq!(engine.n_ctx(), Some(128_000), "a cloud service's usual context");
    }

    #[test]
    fn a_backup_stands_in_while_the_main_service_waits() {
        let p = |id: &str| crate::cloud::provider(id).unwrap();
        let engine = Engine::new(std::env::temp_dir().join("alienlink-backup-test"));
        let backup = |id: &str, model: &str| Backup {
            provider: Some(p(id)),
            url: String::new(),
            name: p(id).name.into(),
            model: model.into(),
            api_key: format!("{id}-key"),
        };
        engine.set_external(Some(External {
            url: "x".into(),
            api_key: "main-key".into(),
            model: "gpt-x".into(),
            provider: Some(p("openai")),
            backups: vec![backup("gemini", "gemini-y"), backup("anthropic", "")],
            ..Default::default()
        }));
        let order = |e: &Engine| e.chat_targets("").iter().map(|t| t.provider.unwrap().id).collect::<Vec<_>>();
        assert_eq!(order(&engine), ["openai", "gemini", "anthropic"]);
        // Each backup carries its own model (picked when used, when none is set) and key.
        let targets = engine.chat_targets("");
        assert_eq!((targets[1].model.as_deref(), targets[1].api_key.as_str()), (Some("gemini-y"), "gemini-key"));
        assert!(targets[1].backup && !targets[0].backup);
        assert_eq!(targets[2].model, None);
        assert_eq!(engine.n_ctx(), Some(128_000), "the smallest context along the chain");
        // OpenAI ran out: Gemini first, OpenAI last until it may be tried again.
        engine.wait_for("openai", Duration::from_secs(3600));
        assert_eq!(order(&engine), ["gemini", "anthropic", "openai"]);
        assert_eq!(engine.first_target().and_then(|t| t.provider).map(|p| p.id), Some("gemini"));
        assert!(engine.status().external.unwrap().contains("Google Gemini (standing in for ChatGPT (OpenAI))"));
        assert_eq!(engine.status().model_id.as_deref(), Some("gemini-y"));
        // Both waiting: the one back sooner goes first.
        engine.wait_for("gemini", Duration::from_secs(60));
        assert_eq!(order(&engine), ["anthropic", "gemini", "openai"]);
        // The model on this computer stands in only once every cloud service waits, and only when on.
        assert!(!engine.local_backup_in_use(), "turned off");
        let mut with_local = engine.external().unwrap();
        with_local.local_backup = true;
        engine.set_external(Some(with_local));
        engine.wait_for("openai", Duration::from_secs(3600));
        engine.wait_for("gemini", Duration::from_secs(3600));
        assert!(!engine.local_backup_in_use(), "Claude can still answer");
        engine.wait_for("anthropic", Duration::from_secs(3600));
        assert!(engine.local_backup_in_use());
        // Why it waits, and when it's back; "try them all again" forgets every wait.
        engine.wait_for_because("openai", Duration::from_secs(3600), "ChatGPT (OpenAI) is out of quota".into());
        let note = engine.waiting_note("openai").unwrap();
        assert!(note.starts_with("ChatGPT (OpenAI) is out of quota · back at "), "{note}");
        engine.clear_waits();
        assert!(!engine.is_waiting("openai") && engine.waiting_note("openai").is_none());
        assert!(!engine.local_backup_in_use());
    }

    #[test]
    fn ollama_and_lm_studio_can_be_backups() {
        let mut s = Settings::default();
        s.external_engine.enabled = true;
        s.external_engine.provider = "openai".into();
        s.external_engine.backups = vec![
            crate::settings::CloudBackup { provider: "ollama".into(), model: "llama-local".into(), url: String::new() },
            crate::settings::CloudBackup { provider: "lmstudio".into(), model: String::new(), url: "127.0.0.1:4321".into() },
            crate::settings::CloudBackup { provider: "ollama".into(), ..Default::default() }, // twice: once
            crate::settings::CloudBackup { provider: "nonsense".into(), ..Default::default() },
        ];
        let ext = External::from_settings(&s).unwrap();
        let names: Vec<&str> = ext.backups.iter().map(|b| b.name.as_str()).collect();
        assert_eq!(names, ["Ollama", "LM Studio"], "no key needed; the unknown and the repeat are left out");
        assert_eq!(ext.backups[0].url, "http://127.0.0.1:11434", "its usual address");
        assert_eq!(ext.backups[1].url, "http://127.0.0.1:4321");
        let engine = Engine::new(std::env::temp_dir().join("alienlink-program-backup-test"));
        engine.set_external(Some(ext));
        let t = &engine.chat_targets("")[1];
        assert_eq!((t.url.as_str(), t.api, t.backup), ("http://127.0.0.1:11434/v1/chat/completions", ChatApi::Local, true));
        assert_eq!((t.model.as_deref(), t.ctx), (Some("llama-local"), Some(crate::cloud::LOCAL_PROGRAM_CTX)));
        assert_eq!(t.id(), "local:http://127.0.0.1:11434");
        // Its smaller context doesn't shorten every request.
        assert_eq!(engine.n_ctx(), Some(128_000));
        // Nothing loaded here: no local model is reported next to the cloud service.
        assert_eq!((engine.loaded_model(), engine.status().local_model), (None, None));
        // Not running: left out, the next one goes first.
        engine.wait_for(&t.id(), Duration::from_secs(60));
        assert_eq!(engine.chat_targets("")[1].name, "LM Studio");
    }

    #[test]
    fn the_engine_answers_for_the_external_one() {
        let engine = Engine::new(std::env::temp_dir().join("alienlink-external-test"));
        engine.set_external(Some(External { url: "http://127.0.0.1:9".into(), api_key: "k".into(), model: "strata".into(), ctx: 0, provider: None, backups: vec![], local_backup: false }));
        // Not checked yet: nothing is sent there until it answered.
        assert_eq!(engine.base_url(), None);
        assert_eq!(engine.status().status, "stopped");
        assert_eq!(engine.status().external.as_deref(), Some("http://127.0.0.1:9"));
        assert_eq!(engine.n_ctx(), Some(EXTERNAL_DEFAULT_CTX));
        assert_eq!((engine.vision(), engine.loaded_model()), (None, None), "its model isn't a file of AlienLink's");
        assert_eq!(engine.api_key(), "k");
        assert_eq!(engine.request_model().as_deref(), Some("strata"));
        engine.external.lock().unwrap().status = "ready".into();
        assert_eq!(engine.base_url().as_deref(), Some("http://127.0.0.1:9"));
        // Off again: back to its own llama-server (not running here).
        engine.set_external(None);
        assert_eq!((engine.base_url(), engine.request_model()), (None, None));
        assert_eq!(engine.status().external, None);
    }

    /// A tiny OpenAI-style server: `/v1/models` lists two models (only with the key "secret"),
    /// `/props` gives a context size. Returns its address.
    async fn fake_engine() -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else { break };
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 4096];
                    let n = tokio::io::AsyncReadExt::read(&mut sock, &mut buf).await.unwrap_or(0);
                    let req = String::from_utf8_lossy(&buf[..n]).to_string();
                    let authorized = req.lines().any(|l| l.eq_ignore_ascii_case("authorization: bearer secret"));
                    let (status, body) = if req.starts_with("GET /v1/models") && !authorized {
                        ("401 Unauthorized", r#"{"error":"bad key"}"#.to_string())
                    } else if req.starts_with("GET /v1/models") {
                        ("200 OK", r#"{"object":"list","data":[{"id":"strata"},{"id":"other"}]}"#.to_string())
                    } else if req.starts_with("GET /props") {
                        ("200 OK", r#"{"default_generation_settings":{"n_ctx":65536}}"#.to_string())
                    } else {
                        ("404 Not Found", "{}".to_string())
                    };
                    let reply = format!(
                        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = sock.write_all(reply.as_bytes()).await;
                });
            }
        });
        format!("http://{addr}")
    }

    #[tokio::test]
    async fn checks_a_real_server_and_explains_failures() {
        let http = reqwest::Client::new();
        let url = fake_engine().await;
        let ext = External { url: url.clone(), api_key: "secret".into(), ..Default::default() };
        let (ids, n_ctx) = check_external(&http, &ext).await.unwrap();
        assert_eq!(ids, ["strata", "other"]);
        assert_eq!(n_ctx, Some(65536));

        let wrong_key = External { url: url.clone(), api_key: "nope".into(), ..Default::default() };
        let e = check_external(&http, &wrong_key).await.unwrap_err().to_string();
        assert!(e.contains("refused the API key"), "{e}");

        // Nothing listens there (port 9 is "discard", closed on ordinary computers).
        let down = External { url: "http://127.0.0.1:9".into(), ..Default::default() };
        let e = check_external(&http, &down).await.unwrap_err().to_string();
        assert!(e.contains("didn't answer") && e.contains("Start it first"), "{e}");
    }
}
