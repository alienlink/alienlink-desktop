mod agent;
mod apps;
mod cloud;
mod download;
mod engine;
mod environment;
mod error;
mod fit;
mod images;
mod import;
mod location;
mod mcp;
mod models;
mod node;
mod runs;
mod schedule;
mod settings;
mod state;
mod store;
mod tasks;
mod textart;
mod tools;
mod tune;
mod util;

use std::sync::Arc;

use tauri::ipc::Channel;
use tauri::{AppHandle, Manager, State};

use error::CmdResult;
use state::AppState;

type S<'a> = State<'a, Arc<AppState>>;

// ---------- settings ----------

#[tauri::command]
async fn get_settings(state: S<'_>) -> CmdResult<settings::Settings> {
    Ok(state.settings.read().await.clone())
}

#[tauri::command]
async fn save_settings(app: AppHandle, state: S<'_>, mut settings: settings::Settings) -> CmdResult<()> {
    // An API key pasted into a Model box is never written to the settings file.
    cloud::clear_keys_from_models(&mut settings);
    settings::save(&state.settings_file(), &settings)?;
    // The external engine on, off or changed: the next chat goes to the right one.
    state.engine.set_external(engine::External::from_settings(&settings));
    let _ = tauri::Emitter::emit(&app, "engine-status", state.engine.status());
    let mcp_changed = {
        let mut cur = state.settings.write().await;
        let changed = serde_json::to_string(&cur.mcp_servers)? != serde_json::to_string(&settings.mcp_servers)?;
        *cur = settings;
        changed
    };
    if mcp_changed {
        let st = state.inner().clone();
        tokio::spawn(async move {
            let cfg = st.settings.read().await.mcp_servers.clone();
            st.mcp.reload(&st.http, cfg).await;
        });
    }
    Ok(())
}

/// Tries a web search setup from the Settings page before it's saved.
#[tauri::command]
async fn test_web_search(state: S<'_>, provider: String, api_key: Option<String>, searxng_url: Option<String>) -> CmdResult<String> {
    let cfg = tools::SearchConfig { provider, api_key, searxng_url };
    Ok(tools::web_search(&state.http, &cfg, "Rust programming language").await?)
}

/// Settings' Test connection for an external engine before it's saved: the models it serves.
#[tauri::command]
async fn test_external_engine(state: S<'_>, url: String, api_key: Option<String>, provider: Option<String>) -> CmdResult<EngineModels> {
    // A cloud service: its own address and the key saved for it.
    if let Some(p) = provider.as_deref().and_then(cloud::provider) {
        let api_key = cloud::load_key(p.id).unwrap_or_default();
        let ext = engine::External {
            url: cloud::endpoint(p, &api_key).0,
            api_key,
            provider: Some(p),
            ..Default::default()
        };
        let models = engine::check_external(&state.http, &ext).await?.0;
        let suggested = cloud::auto_model(p, &models);
        return Ok(EngineModels { models, suggested });
    }
    let url = engine::normalize_engine_url(&url)
        .ok_or_else(|| anyhow::anyhow!("That isn't a web address. Use one like http://127.0.0.1:8080."))?;
    let ext = engine::External { url, api_key: api_key.unwrap_or_default().trim().to_string(), ..Default::default() };
    let models = engine::check_external(&state.http, &ext).await?.0;
    let suggested = models.first().cloned();
    Ok(EngineModels { models, suggested })
}

/// Test connection's answer: the models it offers, and the one to fill in when none is chosen.
#[derive(serde::Serialize)]
struct EngineModels {
    models: Vec<String>,
    suggested: Option<String>,
}

/// A service a chat can go to first (the message box's service picker).
#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct ChatService {
    /// What `Conversation::service` holds for it.
    id: String,
    name: String,
    /// Its model, when known ("" = picked when it's used).
    model: String,
    /// "main" | "cloud" | "program" | "this-computer"
    kind: &'static str,
    /// The one chats on Automatic go to right now: the main service, or the backup standing in
    /// while it's out of quota.
    active: bool,
    /// Left out for now (out of quota, limiting requests, or not running): a chat that chose it
    /// gets the next one meanwhile.
    waiting: bool,
    /// Why, in the service's own words, and when it's tried again.
    note: Option<String>,
}

/// The service picker's "Try them all again now": forgets every wait, so the next message goes
/// to the services in their usual order (for a key just topped up, or a limit already over).
#[tauri::command]
fn retry_services(app: AppHandle, state: S<'_>) {
    state.engine.clear_waits();
    let _ = tauri::Emitter::emit(&app, "engine-status", state.engine.status());
}

/// The services chats can go to with cloud services on: the main one, the backups, and
/// AlienLink's own model when there is one. Empty when no cloud service is set up.
#[tauri::command]
async fn chat_services(state: S<'_>) -> CmdResult<Vec<ChatService>> {
    let Some(e) = state.engine.external().filter(|e| e.provider.is_some()) else { return Ok(Vec::new()) };
    let main = e.provider.unwrap();
    // Who answers chats on Automatic now: this computer once everything before it waits, else
    // the first service that isn't waiting.
    let local_now = state.engine.local_backup_in_use();
    let first = state.engine.first_target().map(|t| t.id());
    let active = |id: &str| !local_now && first.as_deref() == Some(id);
    let mut out = vec![ChatService {
        id: main.id.to_string(),
        name: main.name.to_string(),
        model: state.engine.request_model().unwrap_or_default(),
        kind: "main",
        active: active(main.id),
        waiting: state.engine.is_waiting(main.id),
        note: state.engine.waiting_note(main.id),
    }];
    for b in &e.backups {
        out.push(ChatService {
            id: b.id(),
            name: b.name.clone(),
            model: b.model.clone(),
            kind: if b.provider.is_some() { "cloud" } else { "program" },
            active: active(&b.id()),
            waiting: state.engine.is_waiting(&b.id()),
            note: state.engine.waiting_note(&b.id()),
        });
    }
    let settings = state.settings.read().await.clone();
    if let Some(local) = state.engine.last_loaded_model().or(settings.default_model) {
        let name = local.rsplit('/').next().unwrap_or(&local).trim_end_matches(".gguf").to_string();
        out.push(ChatService {
            id: agent::THIS_COMPUTER.to_string(),
            name: "This computer".into(),
            model: name,
            kind: "this-computer",
            active: local_now,
            waiting: false,
            note: None,
        });
    }
    Ok(out)
}

/// A cloud AI service for the Settings page.
#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct CloudProviderInfo {
    id: &'static str,
    name: &'static str,
    keys_url: &'static str,
    default_model: Option<&'static str>,
    /// An API key is saved for it.
    has_key: bool,
    /// Its address includes the user's account ID (Cloudflare): asked for next to the key and
    /// saved with it as "ID:token".
    needs_account: bool,
    /// It can draw pictures.
    draws: bool,
}

#[tauri::command]
fn cloud_providers() -> Vec<CloudProviderInfo> {
    cloud::PROVIDERS
        .iter()
        .map(|p| CloudProviderInfo {
            id: p.id,
            name: p.name,
            keys_url: p.keys_url,
            default_model: p.default_model,
            has_key: cloud::load_key(p.id).is_some(),
            needs_account: cloud::needs_account(p),
            draws: cloud::draws(p),
        })
        .collect()
}

/// Saves a cloud service's API key in the credential store (or removes it with an empty key),
/// and uses it at once when that service is the engine in use.
#[tauri::command]
async fn cloud_set_key(app: AppHandle, state: S<'_>, provider: String, key: String) -> CmdResult<()> {
    let p = cloud::provider(&provider).ok_or_else(|| anyhow::anyhow!("unknown service {provider}"))?;
    if key.trim().is_empty() {
        cloud::delete_key(p.id)?;
    } else if cloud::needs_account(p) && !key.split_once(':').is_some_and(|(a, t)| !a.trim().is_empty() && !t.trim().is_empty()) {
        return Err(anyhow::anyhow!("{} needs both the account ID and the API token.", p.name).into());
    } else {
        cloud::save_key(p.id, &key)?;
    }
    let settings = state.settings.read().await.clone();
    state.engine.set_external(engine::External::from_settings(&settings));
    let _ = tauri::Emitter::emit(&app, "engine-status", state.engine.status());
    Ok(())
}

/// Settings' Detect button: where this computer is ("City, Region, Country"), from its location
/// service or else its internet address.
#[tauri::command]
async fn detect_location(state: S<'_>) -> CmdResult<String> {
    Ok(location::locate(&state.http, true).await?.label())
}

#[tauri::command]
fn data_dir(state: S<'_>) -> String {
    state.root.to_string_lossy().to_string()
}

// ---------- engine ----------

#[tauri::command]
fn engine_status(state: S<'_>) -> engine::EngineStatus {
    state.engine.status()
}

#[tauri::command]
fn engine_logs(state: S<'_>) -> Vec<String> {
    state.engine.logs()
}

#[tauri::command]
async fn engine_detect_backend() -> String {
    engine::detect_backend().await
}

#[tauri::command]
async fn engine_install(app: AppHandle, state: S<'_>, backend: String) -> CmdResult<engine::InstallInfo> {
    Ok(engine::install(state.inner().clone(), app, backend).await?)
}

#[tauri::command]
async fn engine_load(app: AppHandle, state: S<'_>, model_id: String) -> CmdResult<()> {
    engine::ensure_model(&state, &app, Some(model_id)).await?;
    // Read the agent's instructions and tools now, so the next chat's first reply starts sooner.
    let state = state.inner().clone();
    tokio::spawn(async move { agent::warm_up(&state).await });
    Ok(())
}

/// "Find the fastest settings": measures the default model each way it can run, keeps the fastest.
#[tauri::command]
async fn tune_start(app: AppHandle, state: S<'_>) -> CmdResult<()> {
    Ok(tune::start(state.inner().clone(), app).await?)
}

#[tauri::command]
fn tune_status() -> tune::TuneStatus {
    tune::status()
}

#[tauri::command]
fn tune_cancel() {
    tune::cancel();
}

/// Notes on extra llama-server arguments, for Settings: unknown options and ones that replace a setting.
#[tauri::command]
async fn check_engine_args(state: S<'_>, args: String) -> CmdResult<Vec<engine::ArgNote>> {
    Ok(state.engine.check_args(&args).await)
}

#[tauri::command]
fn engine_stop(app: AppHandle, state: S<'_>) {
    state.engine.stop();
    let _ = tauri::Emitter::emit(&app, "engine-status", state.engine.status());
}

/// Downloads the vision projector for a model; it reloads with it automatically.
#[tauri::command]
async fn download_vision(app: AppHandle, state: S<'_>, model_id: String) -> CmdResult<String> {
    Ok(models::download_vision(state.inner().clone(), app, &model_id).await?)
}

// ---------- models ----------

#[tauri::command]
async fn hf_search(state: S<'_>, query: String, task: Option<String>) -> CmdResult<Vec<models::HfModel>> {
    Ok(models::search(&state, &query, task.as_deref()).await?)
}

/// A repo's builds. `light`: from its file list only, without reading each build's header (fast,
/// for picking a build by name and size; see `models::repo_files`).
#[tauri::command]
async fn hf_files(state: S<'_>, repo: String, light: Option<bool>) -> CmdResult<Vec<models::HfVariant>> {
    Ok(models::repo_files(&state, &repo, !light.unwrap_or(false)).await?)
}

/// What a Hugging Face repo's model can do (chat, tools, thinking, context), before downloading.
#[tauri::command]
async fn hf_repo_abilities(state: S<'_>, repo: String) -> CmdResult<models::RepoAbilities> {
    Ok(models::repo_abilities(&state, &repo).await?)
}

#[tauri::command]
async fn hf_smallest_build(state: S<'_>, repo: String, params: Option<u64>) -> CmdResult<Option<models::SmallestBuild>> {
    Ok(models::smallest_build(&state, &repo, params).await?)
}

#[tauri::command]
async fn download_model(app: AppHandle, state: S<'_>, repo: String, files: Vec<String>, sizes: Vec<u64>) -> CmdResult<String> {
    Ok(models::start_download(state.inner().clone(), app, repo, files, sizes).await?)
}

#[tauri::command]
fn list_downloads(state: S<'_>) -> Vec<download::DownloadProgress> {
    state.downloads.list()
}

#[tauri::command]
fn cancel_download(state: S<'_>, id: String) {
    state.downloads.cancel(&id);
}

#[tauri::command]
fn clear_downloads(state: S<'_>) {
    // A dismissed failure doesn't continue on the next start.
    for d in state.downloads.list() {
        if d.status != "downloading" && d.status != "extracting" {
            models::forget_download(&state.root, &d.id);
        }
    }
    state.downloads.clear_finished();
}

/// Tries a failed model download again, resuming from its partial files.
#[tauri::command]
async fn retry_download(app: AppHandle, state: S<'_>, id: String) -> CmdResult<()> {
    Ok(models::retry_download(state.inner().clone(), app, &id).await?)
}

/// Adds GGUF files picked on this computer to the library (copied, or linked on the same drive).
#[tauri::command]
async fn import_models(app: AppHandle, state: S<'_>, paths: Vec<String>) -> CmdResult<import::ImportResult> {
    Ok(import::import(state.inner().clone(), app, paths).await)
}

#[tauri::command]
async fn list_local_models(state: S<'_>) -> CmdResult<Vec<models::LocalModel>> {
    Ok(models::list_local(&state).await)
}

#[tauri::command]
async fn delete_local_model(state: S<'_>, id: String) -> CmdResult<()> {
    Ok(models::delete_local(&state, &id).await?)
}

#[tauri::command]
async fn set_default_model(state: S<'_>, id: Option<String>) -> CmdResult<()> {
    let mut s = state.settings.write().await;
    s.default_model = id;
    settings::save(&state.settings_file(), &s)?;
    Ok(())
}

// ---------- conversations ----------

#[tauri::command]
fn list_conversations(state: S<'_>) -> Vec<store::ConversationSummary> {
    store::list_conversations(&state.conversations_dir())
}

#[tauri::command]
fn get_conversation(state: S<'_>, id: String) -> CmdResult<store::Conversation> {
    Ok(store::load_conversation(&state.conversations_dir(), &id)?)
}

#[tauri::command]
fn create_conversation(
    state: S<'_>,
    agent_id: String,
    workspace: Option<String>,
    mode: Option<String>,
    effort: Option<String>,
    model_id: Option<String>,
) -> CmdResult<store::Conversation> {
    Ok(store::create_conversation(&state.conversations_dir(), &agent_id, workspace, mode, effort, model_id)?)
}

/// Partial update. Fields left out are unchanged; for `workspace` and `modelId`, an explicit null clears them.
#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
struct ConversationPatch {
    title: Option<String>,
    agent_id: Option<String>,
    #[serde(default, with = "double_option")]
    workspace: Option<Option<String>>,
    mode: Option<String>,
    effort: Option<String>,
    #[serde(default, with = "double_option")]
    model_id: Option<Option<String>>,
    /// The service this chat goes to first; null: the main one.
    #[serde(default, with = "double_option")]
    service: Option<Option<String>>,
    instructions: Option<String>,
    /// A repeating task's notes (the user can correct them).
    notes: Option<String>,
}

mod double_option {
    use serde::{Deserialize, Deserializer};
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Option<Option<String>>, D::Error> {
        Option::<String>::deserialize(d).map(Some)
    }
}

#[tauri::command]
fn update_conversation(state: S<'_>, id: String, patch: ConversationPatch) -> CmdResult<store::Conversation> {
    let dir = state.conversations_dir();
    let mut c = store::load_conversation(&dir, &id)?;
    let mut switched = false;
    if let Some(t) = patch.title {
        c.title = t;
    }
    if let Some(a) = patch.agent_id {
        c.agent_id = a;
    }
    if let Some(w) = patch.workspace {
        c.workspace = w;
    }
    if let Some(m) = patch.mode {
        c.mode = m;
    }
    if let Some(e) = patch.effort {
        c.effort = e;
    }
    if let Some(m) = patch.model_id {
        c.model_id = m;
    }
    if let Some(s) = patch.service {
        let s = s.filter(|s| !s.trim().is_empty());
        switched = s != c.service;
        c.service = s;
    }
    if let Some(i) = patch.instructions {
        c.instructions = i;
    }
    if let Some(n) = patch.notes {
        c.notes = n;
    }
    store::save_conversation(&dir, &c)?;
    // Switched while a request waits: it goes to the new service now, not after the old answers
    // (the step reads the choice it just saved).
    if switched {
        if let Some(waiting) = state.switches.lock().unwrap().get(&id) {
            waiting.cancel();
        }
    }
    Ok(c)
}

/// Undoes one file change the agent made (restores the old content, or deletes a created file).
#[tauri::command]
fn revert_change(state: S<'_>, conversation_id: String, change_id: String) -> CmdResult<store::Conversation> {
    let dir = state.conversations_dir();
    let mut c = store::load_conversation(&dir, &conversation_id)?;
    let ws = c.workspace.clone().ok_or_else(|| anyhow::anyhow!("this chat has no workspace"))?;
    let change = c
        .changes
        .iter_mut()
        .find(|ch| ch.id == change_id)
        .ok_or_else(|| anyhow::anyhow!("change not found"))?;
    let path = tools::resolve_in(std::path::Path::new(&ws), &change.path)?;
    match &change.before {
        Some(before) => std::fs::write(&path, before)?,
        None => {
            if path.exists() {
                std::fs::remove_file(&path)?;
            }
        }
    }
    change.reverted = true;
    store::save_conversation(&dir, &c)?;
    Ok(c)
}

// ---------- background tasks ----------

#[tauri::command]
fn list_tasks(state: S<'_>, conversation_id: Option<String>) -> Vec<tasks::TaskInfo> {
    state.tasks.list(conversation_id.as_deref())
}

#[tauri::command]
fn task_output(state: S<'_>, id: String) -> CmdResult<String> {
    Ok(state.tasks.output(&id, 60_000)?)
}

#[tauri::command]
fn stop_task(state: S<'_>, id: String) -> CmdResult<()> {
    Ok(state.tasks.stop(&id)?)
}

// ---------- environment & connectors ----------

#[tauri::command]
async fn environment_info(state: S<'_>) -> CmdResult<environment::EnvInfo> {
    Ok(environment::collect(&state).await)
}

#[tauri::command]
async fn connector_setup(task: String) -> CmdResult<String> {
    Ok(environment::run_setup(&task).await?)
}

/// How much memory the GPU may use, for the Models page's "fits this Mac" labels.
#[tauri::command]
fn fit_info() -> fit::FitInfo {
    fit::info()
}

/// Raises (or with 0, resets) how much memory the Mac's GPU may use. macOS asks for the
/// user's password. The loaded model is reloaded so llama-server sees the new limit.
#[tauri::command]
async fn gpu_limit_set(app: AppHandle, state: S<'_>, mb: u64) -> CmdResult<fit::FitInfo> {
    fit::set_gpu_limit(mb).await?;
    if let Some(model) = state.engine.loaded_model() {
        let state = state.inner().clone();
        tauri::async_runtime::spawn(async move {
            state.engine.stop();
            if let Err(e) = engine::ensure_model(&state, &app, Some(model)).await {
                eprintln!("reloading the model after the GPU limit change failed: {e:#}");
            }
        });
    }
    Ok(fit::info())
}

#[tauri::command]
async fn node_install(app: AppHandle, state: S<'_>) -> CmdResult<String> {
    Ok(node::install(state.inner().clone(), app).await?)
}

/// Whether `path` is the top folder of a Git repository, which is what the Git connector needs.
#[tauri::command]
fn is_git_repo(path: String) -> bool {
    std::path::Path::new(&path).join(".git").exists()
}

// ---------- images ----------

#[tauri::command]
fn images_status(state: S<'_>) -> images::ImagesStatus {
    state.images.status()
}

#[tauri::command]
async fn images_install(app: AppHandle, state: S<'_>) -> CmdResult<images::EngineInfo> {
    Ok(images::install(state.inner().clone(), app).await?)
}

#[tauri::command]
async fn images_download_model(app: AppHandle, state: S<'_>, id: String) -> CmdResult<()> {
    Ok(images::download_bundle(state.inner().clone(), app, &id).await?)
}

/// Deletes an image model's files for good (not to the Recycle Bin). Returns the bytes freed.
#[tauri::command]
async fn images_delete_model(state: S<'_>, id: String) -> CmdResult<u64> {
    Ok(state.images.delete_bundle(&id).await?)
}

#[tauri::command]
async fn images_generate(
    state: S<'_>,
    request: images::GenRequest,
    on_event: Channel<images::GenEvent>,
) -> CmdResult<images::GalleryImage> {
    let (meta, _) = images::generate(&state, request, |e| {
        let _ = on_event.send(e);
    })
    .await?;
    Ok(meta)
}

#[tauri::command]
async fn images_cancel(state: S<'_>) -> CmdResult<()> {
    state.images.cancel(&state.http).await;
    Ok(())
}

#[tauri::command]
fn images_gallery(state: S<'_>) -> Vec<images::GalleryImage> {
    state.images.gallery()
}

#[tauri::command]
fn images_read(state: S<'_>, id: String) -> CmdResult<String> {
    Ok(state.images.read_data_url(&id)?)
}

#[tauri::command]
fn images_delete(state: S<'_>, id: String) -> CmdResult<()> {
    Ok(state.images.delete(&id)?)
}

#[tauri::command]
fn images_logs(state: S<'_>) -> Vec<String> {
    state.images.logs()
}

#[tauri::command]
fn delete_conversation(state: S<'_>, id: String) -> CmdResult<()> {
    agent::cancel_turn(&state, &id);
    state.tasks.stop_conversation(&id);
    state.runs.forget(&id);
    store::delete_conversation(&state.conversations_dir(), &id)?;
    store::delete_attachments(&state.root, &id);
    Ok(())
}

/// Starts the agent on a conversation in the background and returns at once. Progress reaches
/// every window as `agent-event` and `run-update` events, so the run keeps going whatever the
/// user looks at.
fn spawn_run(
    app: AppHandle,
    state: Arc<AppState>,
    conversation_id: String,
    text: String,
    images: Vec<store::ImageInput>,
    files: Vec<store::FileInput>,
) -> CmdResult<()> {
    if state.turns.lock().unwrap().contains_key(&conversation_id) {
        return Err(anyhow::anyhow!("This chat is already running. Stop it first.").into());
    }
    tauri::async_runtime::spawn(async move {
        let _ = agent::run_turn(state, app, conversation_id, text, images, files).await;
    });
    Ok(())
}

#[tauri::command]
fn send_message(
    app: AppHandle,
    state: S<'_>,
    conversation_id: String,
    text: String,
    images: Option<Vec<store::ImageInput>>,
    files: Option<Vec<store::FileInput>>,
) -> CmdResult<()> {
    spawn_run(app, state.inner().clone(), conversation_id, text, images.unwrap_or_default(), files.unwrap_or_default())
}

/// Runs the agent again from user message `index`: with `text`, the message is edited first.
/// Everything after that message is removed (files the agent changed stay changed; undo them
/// in the Changes panel).
#[tauri::command]
fn rerun_from(app: AppHandle, state: S<'_>, conversation_id: String, index: usize, text: Option<String>) -> CmdResult<()> {
    if state.turns.lock().unwrap().contains_key(&conversation_id) {
        return Err(anyhow::anyhow!("Stop the agent before editing or retrying.").into());
    }
    let dir = state.conversations_dir();
    let mut c = store::load_conversation(&dir, &conversation_id)?;
    let Some(msg) = c.messages.get_mut(index).filter(|m| m.role == "user") else {
        return Err(anyhow::anyhow!("That message can't be edited or retried.").into());
    };
    if let Some(t) = text {
        if t.trim().is_empty() && msg.images.is_empty() && msg.files.is_empty() {
            return Err(anyhow::anyhow!("The message can't be empty.").into());
        }
        msg.content = t;
        // The title comes from the first message, so it follows an edit of that message.
        if !c.messages[..index].iter().any(|m| m.role == "user") {
            let first = c.messages[index].content.trim();
            if !first.is_empty() {
                c.title = first.chars().take(60).collect::<String>().lines().next().unwrap_or("").to_string();
            }
        }
    }
    c.messages.truncate(index + 1);
    c.updated_at = util::now_ms();
    store::save_conversation(&dir, &c)?;
    spawn_run(app, state.inner().clone(), conversation_id, String::new(), Vec::new(), Vec::new())
}

/// Starts an agent on a task: once, or every `interval_secs` seconds until stopped or the
/// agent reports it complete (round results are saved in the chat and a Markdown file).
#[tauri::command]
fn start_task(app: AppHandle, state: S<'_>, conversation_id: String, text: String, interval_secs: Option<u64>) -> CmdResult<()> {
    let Some(interval) = interval_secs else {
        return spawn_run(app, state.inner().clone(), conversation_id, text, Vec::new(), Vec::new());
    };
    if state.turns.lock().unwrap().contains_key(&conversation_id) || state.loops.is_running(&conversation_id) {
        return Err(anyhow::anyhow!("This chat is already running. Stop it first.").into());
    }
    let dir = state.conversations_dir();
    let mut c = store::load_conversation(&dir, &conversation_id)?;
    let file = schedule::results_file(&state.root, &conversation_id, c.workspace.as_deref());
    c.schedule = Some(store::Schedule {
        interval_secs: interval.max(schedule::MIN_INTERVAL_SECS),
        active: true,
        rounds: 0,
        ended: None,
        results_file: Some(file.to_string_lossy().into_owned()),
        started_at: util::now_ms(),
        ..Default::default()
    });
    store::save_conversation(&dir, &c)?;
    schedule::start(state.inner().clone(), app, conversation_id, Some(text));
    Ok(())
}

/// A repeating task: start the next round now instead of waiting.
#[tauri::command]
fn run_now(state: S<'_>, conversation_id: String) {
    state.loops.run_now(&conversation_id);
}

/// A repeating task's saved round results, oldest first.
#[tauri::command]
fn task_results(state: S<'_>, conversation_id: String) -> CmdResult<Vec<store::RoundResult>> {
    Ok(store::load_conversation(&state.conversations_dir(), &conversation_id)?.results)
}

/// Agent runs of this session (running, waiting and finished), newest first.
#[tauri::command]
fn list_runs(state: S<'_>) -> Vec<runs::RunInfo> {
    state.runs.list()
}

/// Removes finished runs from the Agents page's Recent list. The chats stay; runs still working
/// or between rounds are left alone. Returns the conversations whose run was removed.
#[tauri::command]
fn dismiss_runs(state: S<'_>, conversation_ids: Vec<String>) -> CmdResult<Vec<String>> {
    let dir = state.conversations_dir();
    let mut removed = Vec::new();
    for id in conversation_ids {
        if state.runs.get(&id).is_some_and(|r| r.is_working() || r.status == "idle") {
            continue;
        }
        state.runs.forget(&id);
        if let Ok(mut conv) = store::load_conversation(&dir, &id) {
            if conv.last_run.take().is_some() {
                store::save_conversation(&dir, &conv)?;
            }
        }
        removed.push(id);
    }
    Ok(removed)
}

/// Which project instruction files (AGENTS.md, CLAUDE.md) agents will read in `workspace`.
#[tauri::command]
fn project_instruction_files(workspace: String) -> Vec<String> {
    store::project_instructions(std::path::Path::new(&workspace)).into_iter().map(|(name, _)| name).collect()
}

#[tauri::command]
fn queue_message(
    state: S<'_>,
    conversation_id: String,
    text: String,
    images: Option<Vec<store::ImageInput>>,
    files: Option<Vec<store::FileInput>>,
) -> CmdResult<bool> {
    Ok(agent::queue_message(&state, &conversation_id, text, &images.unwrap_or_default(), &files.unwrap_or_default())?)
}

/// A stored chat image as a data: URL, for showing it in the conversation.
#[tauri::command]
fn read_attachment(state: S<'_>, conversation_id: String, file: String) -> CmdResult<String> {
    Ok(store::image_data_url(&state.root, &conversation_id, &file)?)
}

/// A stored text file attachment, for showing it in the conversation.
#[tauri::command]
fn read_file_attachment(state: S<'_>, conversation_id: String, file: String) -> CmdResult<String> {
    Ok(store::read_file_attachment(&state.root, &conversation_id, &file)?)
}

/// A file the user picked or dropped, read as text for the composer: {name, text}. Fails for
/// binary files.
#[tauri::command]
fn read_text_file(path: String) -> CmdResult<serde_json::Value> {
    let (name, text) = store::read_text_file(std::path::Path::new(&path))?;
    Ok(serde_json::json!({ "name": name, "text": text }))
}

/// An image file the user picked or dropped, as {mime, data} for the composer.
#[tauri::command]
fn read_image_file(path: String) -> CmdResult<serde_json::Value> {
    let (mime, data) = store::read_image_file(std::path::Path::new(&path))?;
    Ok(serde_json::json!({ "mime": mime, "data": data }))
}

#[tauri::command]
fn cancel_turn(state: S<'_>, conversation_id: String) {
    agent::cancel_turn(&state, &conversation_id);
}

#[tauri::command]
fn running_turns(state: S<'_>) -> Vec<String> {
    state.turns.lock().unwrap().keys().cloned().collect()
}

/// Allows or denies a tool call; a deny can carry the user's reason, which the agent sees.
#[tauri::command]
fn resolve_approval(state: S<'_>, call_id: String, approved: bool, reason: Option<String>) {
    if let Some(tx) = state.approvals.lock().unwrap().remove(&call_id) {
        let _ = tx.send((approved, reason));
    }
}

// ---------- agents ----------

#[tauri::command]
fn list_agents(state: S<'_>) -> Vec<store::Agent> {
    store::load_agents(&state.agents_file())
}

#[tauri::command]
fn save_agent(state: S<'_>, agent: store::Agent) -> CmdResult<store::Agent> {
    Ok(store::save_agent(&state.agents_file(), agent)?)
}

#[tauri::command]
fn delete_agent(state: S<'_>, id: String) -> CmdResult<()> {
    Ok(store::delete_agent(&state.agents_file(), &id)?)
}

// ---------- MCP ----------

#[tauri::command]
fn mcp_status(state: S<'_>) -> Vec<mcp::McpServerStatus> {
    state.mcp.statuses()
}

#[tauri::command]
async fn mcp_reload(state: S<'_>) -> CmdResult<Vec<mcp::McpServerStatus>> {
    let cfg = state.settings.read().await.mcp_servers.clone();
    state.mcp.reload(&state.http, cfg).await;
    Ok(state.mcp.statuses())
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_opener::init())
        .plugin(tauri_plugin_dialog::init())
        .setup(|app| {
            let root = app.path().app_data_dir()?;
            let state = Arc::new(AppState::new(root)?);
            state.tasks.set_app(app.handle().clone());
            state.runs.set_app(app.handle().clone());
            // One-time upgrades of saved agents (e.g. give Coder the new dev-apps tools).
            {
                let mut s = tauri::async_runtime::block_on(state.settings.write());
                if s.agents_version < store::AGENTS_VERSION {
                    match store::upgrade_agents(&state.agents_file(), s.agents_version) {
                        Ok(()) => {
                            s.agents_version = store::AGENTS_VERSION;
                            let _ = settings::save(&state.settings_file(), &s);
                        }
                        Err(e) => eprintln!("agent upgrade failed: {e:#}"),
                    }
                }
            }
            app.manage(state.clone());
            {
                let state = state.clone();
                tauri::async_runtime::spawn(async move {
                    // Reads the login shell's PATH once, off the async threads, before servers start.
                    let _ = tauri::async_runtime::spawn_blocking(util::augmented_path).await;
                    let cfg = state.settings.read().await.mcp_servers.clone();
                    state.mcp.reload(&state.http, cfg).await;
                });
            }
            // Whether the last run ended normally; this run is marked open until it quits.
            let clean_last_time = state.engine.begin_session();
            // Load the model used last time right away so the first message doesn't wait for it.
            let handle = app.handle().clone();
            tauri::async_runtime::spawn(async move {
                // First free the GPU memory an engine from an earlier, force-quit session still holds.
                let s = state.clone();
                let ended = tauri::async_runtime::spawn_blocking(move || s.engine.end_leftovers() + s.images.end_leftovers())
                    .await
                    .unwrap_or(0);
                if ended > 0 {
                    eprintln!("ended {ended} llama-server/sd-server process(es) left over from an earlier session");
                }
                // Model downloads that hadn't finished continue where they stopped.
                models::resume_downloads(state.clone(), handle.clone()).await;
                let (auto, default) = {
                    let s = state.settings.read().await;
                    (s.auto_load_model, s.default_model.clone())
                };
                // A load that never finished last time (the computer froze while it loaded): don't
                // load it again by itself, which would freeze it again; say what happened instead.
                if state.engine.external().is_some() {
                    // Another engine serves the chats: see whether it's up, so the title bar says.
                    if let Err(e) = engine::ensure_model(&state, &handle, None).await {
                        eprintln!("the external engine isn't answering yet: {e:#}");
                    }
                } else if let Some(problem) = state.engine.unfinished_load() {
                    state.engine.report(&handle, problem);
                } else if !clean_last_time {
                    // It crashed, froze or was ended from outside last time: loading a model by
                    // itself could do the same again. Say so; the user loads one when ready.
                    state.engine.report(
                        &handle,
                        "AlienLink didn't close normally last time (it crashed, froze or was ended from outside), so no \
                         model was loaded automatically. Load one below when you're ready."
                            .into(),
                    );
                } else if auto && state.engine.install_info().is_some() {
                    // The model used last time, if it's still there; otherwise the default.
                    let models = state.models_dir().await;
                    let target = state
                        .engine
                        .last_loaded_model()
                        .filter(|m| models.join(m).is_file())
                        .or(default.filter(|m| models.join(m).is_file()));
                    if let Some(target) = target {
                        match engine::ensure_model(&state, &handle, Some(target)).await {
                            // So the first chat's first reply starts sooner.
                            Ok(_) => {
                                let state = state.clone();
                                tokio::spawn(async move { agent::warm_up(&state).await });
                            }
                            Err(e) => eprintln!("loading the model at start failed: {e:#}"),
                        }
                    }
                }
                // Repeating tasks that weren't stopped carry on where they left off.
                for id in store::active_schedules(&state.conversations_dir()) {
                    schedule::start(state.clone(), handle.clone(), id, None);
                }
            });
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            get_settings,
            save_settings,
            test_web_search,
            test_external_engine,
            cloud_providers,
            cloud_set_key,
            chat_services,
            retry_services,
            detect_location,
            data_dir,
            engine_status,
            engine_logs,
            engine_detect_backend,
            engine_install,
            engine_load,
            check_engine_args,
            tune_start,
            tune_status,
            tune_cancel,
            engine_stop,
            download_vision,
            read_attachment,
            read_image_file,
            read_file_attachment,
            read_text_file,
            hf_search,
            hf_files,
            hf_smallest_build,
            hf_repo_abilities,
            download_model,
            list_downloads,
            cancel_download,
            clear_downloads,
            retry_download,
            import_models,
            list_local_models,
            delete_local_model,
            set_default_model,
            list_conversations,
            get_conversation,
            create_conversation,
            update_conversation,
            revert_change,
            list_tasks,
            task_output,
            stop_task,
            environment_info,
            connector_setup,
            is_git_repo,
            node_install,
            fit_info,
            gpu_limit_set,
            images_status,
            images_install,
            images_download_model,
            images_delete_model,
            images_generate,
            images_cancel,
            images_gallery,
            images_read,
            images_delete,
            images_logs,
            rerun_from,
            start_task,
            run_now,
            task_results,
            list_runs,
            project_instruction_files,
            delete_conversation,
            dismiss_runs,
            send_message,
            queue_message,
            cancel_turn,
            running_turns,
            resolve_approval,
            list_agents,
            save_agent,
            delete_agent,
            mcp_status,
            mcp_reload,
        ])
        .build(tauri::generate_context!())
        .expect("error while building AlienLink")
        .run(|app, event| {
            if let tauri::RunEvent::Exit = event {
                // Don't leave llama-server or MCP servers running after the window closes.
                let state = app.state::<Arc<AppState>>();
                state.engine.stop();
                state.images.stop();
                tauri::async_runtime::block_on(state.mcp.shutdown());
                // Closed normally: the next start may load the last model again.
                state.engine.end_session();
            }
        });
}
