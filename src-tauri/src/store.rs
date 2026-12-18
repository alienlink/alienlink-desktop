//! Conversations (one JSON file each) and agent profiles (agents.json).

use std::path::Path;

use anyhow::{Context, bail};
use serde::{Deserialize, Serialize};

use crate::util::{now_ms, write_json_atomic};

#[derive(Serialize, Deserialize, Clone, Debug, Default)]
#[serde(default, rename_all = "camelCase")]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    /// JSON-encoded arguments, as the model produced them.
    pub arguments: String,
    /// Gemini's thought signature for this call (`extra_content.google.thought_signature`):
    /// Gemini 3 requires it back, unchanged, on the following requests.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thought_signature: Option<String>,
}

#[derive(Serialize, Deserialize, Clone, Debug, Default)]
#[serde(default, rename_all = "camelCase")]
pub struct Message {
    /// "user" | "assistant" | "tool"
    pub role: String,
    pub content: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// For tool results: "ok" | "error" | "denied".
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_status: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stats: Option<Stats>,
    /// Images attached to a user message, stored under attachments/<conversation id>/.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<ImageRef>,
    /// Text files (JSON, CSV, code, logs, …) attached to a user message, stored next to its images.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub files: Vec<FileRef>,
    pub created_at: i64,
    /// An assistant turn Claude wrote, as Anthropic's API returned it (content blocks with their
    /// thinking signatures): sent back unchanged on the next requests, as the API requires.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub provider_content: Option<serde_json::Value>,
    /// Shown to the user with the message, never sent to a model: a service that was skipped or
    /// switched away from and why, or a picture drawn on this computer instead of the cloud.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

/// A text file attached to a user message.
#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq, Eq)]
#[serde(default, rename_all = "camelCase")]
pub struct FileRef {
    /// File name inside the conversation's attachments folder (`<id>.txt`).
    pub file: String,
    /// The name the user's file had, e.g. "data.json".
    pub name: String,
    /// Size of its text in bytes.
    pub size: u64,
}

/// A text file as the UI sends it: its name and its text.
#[derive(Deserialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct FileInput {
    pub name: String,
    pub text: String,
}

/// Largest text file that can be attached. The model sees as much of it as fits its context.
pub const MAX_TEXT_FILE_BYTES: usize = 20 * 1024 * 1024;

/// Saves text files for a conversation and returns references to put on the message.
pub fn save_files(root: &Path, conversation_id: &str, files: &[FileInput]) -> anyhow::Result<Vec<FileRef>> {
    if files.is_empty() {
        return Ok(Vec::new());
    }
    let dir = attachments_dir(root, conversation_id)?;
    std::fs::create_dir_all(&dir)?;
    files
        .iter()
        .map(|f| {
            if f.text.len() > MAX_TEXT_FILE_BYTES {
                bail!("{} is larger than 20 MB", f.name);
            }
            let file = format!("{}.txt", uuid::Uuid::new_v4().simple());
            std::fs::write(dir.join(&file), &f.text)?;
            Ok(FileRef { file, name: clean_file_name(&f.name), size: f.text.len() as u64 })
        })
        .collect()
}

/// A file's name without any folders, for showing it and naming it to the model.
fn clean_file_name(name: &str) -> String {
    let base = name.rsplit(['/', '\\']).next().unwrap_or("").trim();
    let base: String = base.chars().filter(|c| !c.is_control()).take(200).collect();
    if base.is_empty() { "file.txt".into() } else { base }
}

/// Reads a stored text file attachment.
pub fn read_file_attachment(root: &Path, conversation_id: &str, file: &str) -> anyhow::Result<String> {
    if !file.ends_with(".txt") || !file.chars().all(|c| c.is_ascii_alphanumeric() || c == '.') {
        bail!("invalid attachment name");
    }
    std::fs::read_to_string(attachments_dir(root, conversation_id)?.join(file)).context("attachment not found")
}

/// Reads a file the user picked or dropped as text: UTF-8 (with or without a byte-order mark) or
/// UTF-16 with a byte-order mark. Returns its name and text; fails for binary files.
pub fn read_text_file(path: &Path) -> anyhow::Result<(String, String)> {
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "file.txt".into());
    let meta = std::fs::metadata(path).with_context(|| format!("couldn't open {name}"))?;
    if meta.is_dir() {
        bail!("{name} is a folder, not a file");
    }
    if meta.len() as usize > MAX_TEXT_FILE_BYTES {
        bail!("{name} is larger than 20 MB");
    }
    let bytes = std::fs::read(path).with_context(|| format!("couldn't read {name}"))?;
    let text = decode_text(&bytes).ok_or_else(|| {
        anyhow::anyhow!("{name} isn't a text file. Images, JSON, CSV, code, logs and other text files can be attached.")
    })?;
    Ok((name, text))
}

/// Text from file bytes, or None for binary data (NUL bytes, or mostly invalid UTF-8).
pub fn decode_text(bytes: &[u8]) -> Option<String> {
    let utf16 = |be: bool| {
        let units: Vec<u16> = bytes[2..]
            .chunks_exact(2)
            .map(|c| if be { u16::from_be_bytes([c[0], c[1]]) } else { u16::from_le_bytes([c[0], c[1]]) })
            .collect();
        Some(String::from_utf16_lossy(&units))
    };
    match bytes {
        [0xFF, 0xFE, ..] => return utf16(false),
        [0xFE, 0xFF, ..] => return utf16(true),
        _ => {}
    }
    let bytes = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(bytes);
    if bytes[..bytes.len().min(64 * 1024)].contains(&0) {
        return None;
    }
    match std::str::from_utf8(bytes) {
        Ok(s) => Some(s.to_string()),
        Err(_) => {
            // Older 8-bit encodings: keep the text when only a few bytes aren't UTF-8.
            let s = String::from_utf8_lossy(bytes);
            let bad = s.chars().filter(|&c| c == char::REPLACEMENT_CHARACTER).count();
            (bad * 100 <= s.chars().count().max(1)).then(|| s.into_owned())
        }
    }
}

#[derive(Serialize, Deserialize, Clone, Debug, Default)]
#[serde(default, rename_all = "camelCase")]
pub struct ImageRef {
    /// File name inside the conversation's attachments folder.
    pub file: String,
    pub mime: String,
}

/// An image as the UI sends it: base64 data plus its MIME type.
#[derive(Deserialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct ImageInput {
    pub mime: String,
    pub data: String,
}

const MAX_IMAGE_BYTES: usize = 25 * 1024 * 1024;

fn image_ext(mime: &str) -> anyhow::Result<&'static str> {
    Ok(match mime {
        "image/png" => "png",
        "image/jpeg" | "image/jpg" => "jpg",
        "image/webp" => "webp",
        "image/gif" => "gif",
        "image/bmp" => "bmp",
        other => bail!("unsupported image type `{other}`"),
    })
}

fn attachments_dir(root: &Path, conversation_id: &str) -> anyhow::Result<std::path::PathBuf> {
    conv_path(root, conversation_id)?; // validates the id
    Ok(root.join("attachments").join(conversation_id))
}

/// Saves images for a conversation and returns references to put on the message.
pub fn save_images(root: &Path, conversation_id: &str, images: &[ImageInput]) -> anyhow::Result<Vec<ImageRef>> {
    use base64::Engine as _;
    let dir = attachments_dir(root, conversation_id)?;
    std::fs::create_dir_all(&dir)?;
    images
        .iter()
        .map(|img| {
            let ext = image_ext(&img.mime)?;
            let bytes = base64::engine::general_purpose::STANDARD.decode(img.data.trim()).context("image data isn't valid base64")?;
            if bytes.len() > MAX_IMAGE_BYTES {
                bail!("image is larger than 25 MB");
            }
            let file = format!("{}.{ext}", uuid::Uuid::new_v4().simple());
            std::fs::write(dir.join(&file), bytes)?;
            Ok(ImageRef { file, mime: img.mime.clone() })
        })
        .collect()
}

/// Reads a stored image as a `data:` URL, for the model request or the UI.
pub fn image_data_url(root: &Path, conversation_id: &str, file: &str) -> anyhow::Result<String> {
    use base64::Engine as _;
    if file.is_empty() || !file.chars().all(|c| c.is_ascii_alphanumeric() || c == '.') {
        bail!("invalid attachment name");
    }
    let ext = file.rsplit('.').next().unwrap_or("");
    let mime = match ext {
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "gif" => "image/gif",
        "bmp" => "image/bmp",
        _ => bail!("invalid attachment type"),
    };
    let bytes = std::fs::read(attachments_dir(root, conversation_id)?.join(file)).context("attachment not found")?;
    Ok(format!("data:{mime};base64,{}", base64::engine::general_purpose::STANDARD.encode(bytes)))
}

/// Reads an image file the user picked or dropped, for the composer preview.
pub fn read_image_file(path: &Path) -> anyhow::Result<(String, String)> {
    use base64::Engine as _;
    let ext = path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
    let mime = match ext.as_str() {
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "gif" => "image/gif",
        "bmp" => "image/bmp",
        _ => bail!("`{}` isn't a supported image (PNG, JPEG, WebP, GIF or BMP)", path.display()),
    };
    let meta = std::fs::metadata(path)?;
    if meta.len() as usize > MAX_IMAGE_BYTES {
        bail!("image is larger than 25 MB");
    }
    let bytes = std::fs::read(path)?;
    Ok((mime.into(), base64::engine::general_purpose::STANDARD.encode(bytes)))
}

/// Removes a conversation's stored images and files.
pub fn delete_attachments(root: &Path, conversation_id: &str) {
    if let Ok(dir) = attachments_dir(root, conversation_id) {
        let _ = std::fs::remove_dir_all(dir);
    }
}

#[derive(Serialize, Deserialize, Clone, Debug, Default)]
#[serde(default, rename_all = "camelCase")]
pub struct Stats {
    pub model: Option<String>,
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
    pub tokens_per_second: Option<f64>,
    /// When this step started (before loading the model, when it had to), in ms since 1970. The
    /// message's `created_at` is when it ended.
    pub started_at: Option<i64>,
    /// How long llama-server read the prompt (the `prompt_tokens` not in its cache), in ms.
    pub prompt_ms: Option<f64>,
    /// How long it wrote the reply, in ms.
    pub gen_ms: Option<f64>,
}

#[derive(Serialize, Deserialize, Clone, Debug, Default)]
#[serde(default, rename_all = "camelCase")]
pub struct Conversation {
    pub id: String,
    pub title: String,
    pub agent_id: String,
    pub workspace: Option<String>,
    /// Permission mode: "ask" | "acceptEdits" | "plan" | "auto".
    pub mode: String,
    /// Reasoning effort: "default" | "off" | "low" | "medium" | "high".
    pub effort: String,
    /// Model for this chat; overrides the agent's model when set.
    pub model_id: Option<String>,
    /// With cloud services on (Settings › Engine): the one this chat goes to first, chosen in the
    /// message box (a cloud service's id, "local:<address>" for Ollama or LM Studio, or
    /// "this-computer"); None: the main service. The rest stay behind it as backups.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub service: Option<String>,
    pub created_at: i64,
    pub updated_at: i64,
    pub messages: Vec<Message>,
    /// Files the agent changed in this chat, oldest first.
    pub changes: Vec<FileChange>,
    /// How the context window was used by the latest request.
    pub context: Option<ContextStats>,
    /// Standing instructions for this chat, added to the agent's own. Editable any time; a
    /// running agent picks up changes at its next step.
    pub instructions: String,
    /// How the most recent agent run in this chat went.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_run: Option<RunRecord>,
    /// Set for a repeating task: the agent runs a round every `interval_secs` until stopped
    /// or it reports the task complete.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub schedule: Option<Schedule>,
    /// Each round's result of a repeating task, oldest first (the last 500 are kept).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub results: Vec<RoundResult>,
    /// A repeating task's working memory, written by the agent (save_notes) and editable by the
    /// user: where the data comes from and how to read it, running state, decisions so far.
    /// Every round starts from these notes instead of from scratch.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub notes: String,
}

/// Longest task notes kept (characters).
pub const MAX_NOTES: usize = 6000;

#[derive(Serialize, Deserialize, Clone, Debug, Default)]
#[serde(default, rename_all = "camelCase")]
pub struct Schedule {
    pub interval_secs: u64,
    /// False once the user stopped it, the agent completed it, or it failed repeatedly.
    pub active: bool,
    /// Rounds run so far.
    pub rounds: u32,
    /// "stopped" | "done" | "failed" once inactive.
    pub ended: Option<String>,
    /// Where results are appended, as Markdown.
    pub results_file: Option<String>,
    /// When the task was started (ms since the epoch); 0 for tasks from before this was kept.
    pub started_at: i64,
    /// Total time spent running rounds, in ms.
    pub busy_ms: u64,
    /// Total time spent idle between rounds, in ms.
    pub idle_ms: u64,
}

#[derive(Serialize, Deserialize, Clone, Debug, Default)]
#[serde(default, rename_all = "camelCase")]
pub struct RoundResult {
    pub round: u32,
    pub at: i64,
    pub text: String,
    /// The round failed; `text` is the error.
    pub failed: bool,
}

pub const MAX_RESULTS: usize = 500;

/// Conversations with a repeating task that should be running (to resume at startup).
pub fn active_schedules(dir: &Path) -> Vec<String> {
    std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .filter(|e| e.path().extension().is_some_and(|x| x == "json"))
        .filter_map(|e| std::fs::read_to_string(e.path()).ok())
        .filter_map(|s| serde_json::from_str::<Conversation>(&s).ok())
        .filter(|c| c.schedule.as_ref().is_some_and(|s| s.active))
        .map(|c| c.id)
        .collect()
}

/// The outcome of one agent run (a turn, possibly with many steps and tool calls).
#[derive(Serialize, Deserialize, Clone, Debug, Default)]
#[serde(default, rename_all = "camelCase")]
pub struct RunRecord {
    /// "done" | "stopped" | "failed"
    pub status: String,
    pub started_at: i64,
    pub ended_at: i64,
    pub steps: u32,
    pub tool_calls: u32,
    /// Distinct files the agent created or edited in this chat (not reverted).
    pub files_changed: u32,
    /// The agent's final reply, shortened.
    pub summary: Option<String>,
    pub error: Option<String>,
}

/// Copies what the user may change while an agent runs (mode, effort, model, title,
/// instructions, reverted files) from the file on disk into the running agent's copy, so the
/// agent follows those changes and doesn't write over them.
pub fn merge_user_settings(running: &mut Conversation, disk: &Conversation) {
    running.mode = disk.mode.clone();
    running.effort = disk.effort.clone();
    running.model_id = disk.model_id.clone();
    running.service = disk.service.clone();
    running.instructions = disk.instructions.clone();
    // The schedule and results belong to the round loop, which writes them between rounds.
    running.schedule = disk.schedule.clone();
    running.results = disk.results.clone();
    // Notes are written by the save_notes tool and by the user, both straight to disk.
    running.notes = disk.notes.clone();
    if !disk.title.is_empty() {
        running.title = disk.title.clone();
    }
    for ch in running.changes.iter_mut() {
        if disk.changes.iter().any(|d| d.id == ch.id && d.reverted) {
            ch.reverted = true;
        }
    }
}

/// Instruction files a workspace may hold, in the order they're read.
pub const PROJECT_INSTRUCTION_FILES: &[&str] = &["AGENTS.md", "CLAUDE.md"];
const MAX_PROJECT_INSTRUCTIONS: usize = 8000;

/// The project's own instructions for agents (AGENTS.md, CLAUDE.md in the workspace root):
/// (file name, content), each shortened to 8,000 characters.
pub fn project_instructions(workspace: &Path) -> Vec<(String, String)> {
    PROJECT_INSTRUCTION_FILES
        .iter()
        .filter_map(|name| {
            let text = std::fs::read_to_string(workspace.join(name)).ok()?;
            let text = text.trim();
            if text.is_empty() {
                return None;
            }
            let mut cut = text.len().min(MAX_PROJECT_INSTRUCTIONS);
            while !text.is_char_boundary(cut) {
                cut -= 1;
            }
            let more = if cut < text.len() { "\n[... shortened]" } else { "" };
            Some((name.to_string(), format!("{}{more}", &text[..cut])))
        })
        .collect()
}

/// Token use of the latest request, split by part. Parts are measured from the request text
/// and scaled so they add up to the prompt size llama-server reported.
#[derive(Serialize, Deserialize, Clone, Debug, Default)]
#[serde(default, rename_all = "camelCase")]
pub struct ContextStats {
    pub n_ctx: u64,
    pub system_prompt: u64,
    pub tools: u64,
    pub mcp_tools: u64,
    /// Conversation history, including the reply just generated.
    pub messages: u64,
    /// True when the prompt size came from llama-server rather than an estimate.
    pub exact: bool,
    /// Older messages were shortened or left out to make the request fit.
    pub trimmed: bool,
    pub updated_at: i64,
}

#[derive(Serialize, Deserialize, Clone, Debug, Default)]
#[serde(default, rename_all = "camelCase")]
pub struct FileChange {
    pub id: String,
    /// Path relative to the workspace, with forward slashes.
    pub path: String,
    /// Content before the change; None when the file was created.
    pub before: Option<String>,
    pub after: String,
    pub tool_call_id: String,
    pub created_at: i64,
    pub reverted: bool,
}

#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct ConversationSummary {
    pub id: String,
    pub title: String,
    pub agent_id: String,
    pub updated_at: i64,
    pub workspace: Option<String>,
    pub last_run: Option<RunRecord>,
    pub schedule: Option<Schedule>,
}

fn conv_path(dir: &Path, id: &str) -> anyhow::Result<std::path::PathBuf> {
    if id.is_empty() || !id.chars().all(|c| c.is_ascii_alphanumeric() || c == '-') {
        bail!("invalid conversation id");
    }
    Ok(dir.join(format!("{id}.json")))
}

pub fn create_conversation(
    dir: &Path,
    agent_id: &str,
    workspace: Option<String>,
    mode: Option<String>,
    effort: Option<String>,
    model_id: Option<String>,
) -> anyhow::Result<Conversation> {
    let now = now_ms();
    let c = Conversation {
        id: uuid::Uuid::new_v4().to_string(),
        title: String::new(),
        agent_id: agent_id.into(),
        workspace,
        mode: mode.unwrap_or_else(|| "ask".into()),
        effort: effort.unwrap_or_else(|| "default".into()),
        model_id,
        service: None,
        created_at: now,
        updated_at: now,
        messages: Vec::new(),
        changes: Vec::new(),
        context: None,
        instructions: String::new(),
        last_run: None,
        schedule: None,
        results: Vec::new(),
        notes: String::new(),
    };
    save_conversation(dir, &c)?;
    Ok(c)
}

pub fn load_conversation(dir: &Path, id: &str) -> anyhow::Result<Conversation> {
    let p = conv_path(dir, id)?;
    let s = std::fs::read_to_string(&p).context("conversation not found")?;
    let mut c: Conversation = serde_json::from_str(&s)?;
    if c.mode.is_empty() {
        c.mode = "ask".into();
    }
    if c.effort.is_empty() {
        c.effort = "default".into();
    }
    Ok(c)
}

pub fn save_conversation(dir: &Path, c: &Conversation) -> anyhow::Result<()> {
    write_json_atomic(&conv_path(dir, &c.id)?, c)
}

pub fn delete_conversation(dir: &Path, id: &str) -> anyhow::Result<()> {
    std::fs::remove_file(conv_path(dir, id)?)?;
    Ok(())
}

pub fn list_conversations(dir: &Path) -> Vec<ConversationSummary> {
    let mut out: Vec<ConversationSummary> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .filter(|e| e.path().extension().is_some_and(|x| x == "json"))
        .filter_map(|e| std::fs::read_to_string(e.path()).ok())
        .filter_map(|s| serde_json::from_str::<Conversation>(&s).ok())
        .map(|c| ConversationSummary {
            title: if c.title.is_empty() { "New chat".into() } else { c.title },
            id: c.id,
            agent_id: c.agent_id,
            updated_at: c.updated_at,
            workspace: c.workspace,
            last_run: c.last_run,
            schedule: c.schedule,
        })
        .collect();
    out.sort_by(|a, b| b.updated_at.cmp(&a.updated_at));
    out
}

// ---------- agents ----------

#[derive(Serialize, Deserialize, Clone, Debug, Default)]
#[serde(default, rename_all = "camelCase")]
pub struct Agent {
    pub id: String,
    pub name: String,
    pub description: String,
    pub system_prompt: String,
    /// Tool groups: "files", "shell", "web", "mcp".
    pub tools: Vec<String>,
    pub temperature: f32,
    /// Run write/shell/MCP tools without asking.
    pub auto_approve: bool,
    /// Model this agent prefers; loaded automatically when the chat starts.
    pub model_id: Option<String>,
    /// Connectors (MCP servers, by name) whose tools this agent gets with the "mcp" group; None
    /// (agents saved before this existed) means all of them. Every tool's description goes with
    /// every request, so a small model's context only fits a few (GIMP alone is about 22k tokens).
    pub mcp_servers: Option<Vec<String>>,
}

fn default_agents() -> Vec<Agent> {
    vec![
        Agent {
            id: "assistant".into(),
            name: "Assistant".into(),
            description: ASSISTANT_DESCRIPTION.into(),
            system_prompt: ASSISTANT_PROMPT.into(),
            tools: vec!["images".into(), "web".into()],
            temperature: 0.7,
            ..Default::default()
        },
        Agent {
            id: "coder".into(),
            name: "Coder".into(),
            description: "Works on files in a workspace folder and runs commands.".into(),
            system_prompt: "You are a careful software engineering agent. Work inside the user's workspace folder. Read files before editing them, make focused changes, and run commands to check your work. Explain what you changed when you finish.".into(),
            tools: vec!["files".into(), "shell".into(), "apps".into(), "web".into()],
            temperature: 0.2,
            ..Default::default()
        },
        Agent {
            id: "researcher".into(),
            name: "Researcher".into(),
            description: "Searches the web and reads pages to answer questions.".into(),
            system_prompt: "You are a research agent. Use web search and fetch pages to find accurate, current information. Cite the URLs you used.".into(),
            tools: vec!["web".into()],
            temperature: 0.4,
            ..Default::default()
        },
    ]
}

pub fn load_agents(path: &Path) -> Vec<Agent> {
    std::fs::read_to_string(path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_else(default_agents)
}

pub fn save_agent(path: &Path, mut agent: Agent) -> anyhow::Result<Agent> {
    if agent.name.trim().is_empty() {
        bail!("agent needs a name");
    }
    if agent.id.is_empty() {
        agent.id = uuid::Uuid::new_v4().to_string();
    }
    let mut agents = load_agents(path);
    match agents.iter_mut().find(|a| a.id == agent.id) {
        Some(a) => *a = agent.clone(),
        None => agents.push(agent.clone()),
    }
    write_json_atomic(path, &agents)?;
    Ok(agent)
}

/// Latest version of the one-time agent upgrades below.
pub const AGENTS_VERSION: u32 = 4;

/// Applies upgrades to saved agents once, so new tool groups reach agents created earlier.
/// Each step runs only when `from` is below it, so a user's later changes are never undone.
pub fn upgrade_agents(path: &Path, from: u32) -> anyhow::Result<()> {
    if from >= AGENTS_VERSION || !path.exists() {
        return Ok(());
    }
    let mut agents = load_agents(path);
    if from < 1 {
        // v1: the built-in Coder agent gets "Dev apps & builds" (VS, VS Code, Unreal, MSBuild).
        for a in agents.iter_mut().filter(|a| a.id == "coder") {
            if a.tools.iter().any(|t| t == "shell") && !a.tools.iter().any(|t| t == "apps") {
                a.tools.push("apps".into());
            }
        }
    }
    if from < 2 {
        // v2: the built-in Assistant can create pictures ("Images").
        for a in agents.iter_mut().filter(|a| a.id == "assistant") {
            if !a.tools.iter().any(|t| t == "images") {
                a.tools.push("images".into());
                if a.description == "General chat, no tools." {
                    a.description = ASSISTANT_DESCRIPTION_V2.into();
                }
            }
        }
    }
    if from < 3 {
        // v3: the built-in Assistant can search the web (asked for the weather, it could only say
        // it had no way to look it up). Its prompt and description follow if they're unchanged.
        for a in agents.iter_mut().filter(|a| a.id == "assistant") {
            if !a.tools.iter().any(|t| t == "web") {
                a.tools.push("web".into());
                if a.description == ASSISTANT_DESCRIPTION_V2 {
                    a.description = ASSISTANT_DESCRIPTION.into();
                }
                if a.system_prompt == ASSISTANT_PROMPT_V2 {
                    a.system_prompt = ASSISTANT_PROMPT.into();
                }
            }
        }
    }
    if from < 4 {
        // v4: the built-in Coder can look things up (docs, error messages, versions) and find
        // where the user is, like the other built-in agents, with no setup.
        for a in agents.iter_mut().filter(|a| a.id == "coder") {
            if !a.tools.iter().any(|t| t == "web") {
                a.tools.push("web".into());
            }
        }
    }
    write_json_atomic(path, &agents)
}

const ASSISTANT_DESCRIPTION: &str = "General chat. Can search the web and create pictures.";
const ASSISTANT_DESCRIPTION_V2: &str = "General chat. Can create pictures.";
const ASSISTANT_PROMPT: &str = "You are AlienLink, a helpful assistant running locally on the user's computer. Answer \
    clearly and concisely. Use Markdown for formatting. When the question needs current or real-world information \
    (weather, news, prices, recent events, or facts you aren't sure of), look it up with web_search and web_fetch \
    instead of saying you can't, and mention where it came from. When the user asks for a picture, drawing, photo or \
    illustration, create it with the generate_image tool.";
/// The Assistant's prompt before it could search the web (v2).
const ASSISTANT_PROMPT_V2: &str = "You are AlienLink, a helpful assistant running locally on the user's computer. Answer clearly and concisely. Use Markdown for formatting. When the user asks for a picture, drawing, photo or illustration, create it with the generate_image tool.";

pub fn delete_agent(path: &Path, id: &str) -> anyhow::Result<()> {
    let mut agents = load_agents(path);
    agents.retain(|a| a.id != id);
    if agents.is_empty() {
        bail!("keep at least one agent");
    }
    write_json_atomic(path, &agents)
}

pub fn find_agent(path: &Path, id: &str) -> Agent {
    let agents = load_agents(path);
    agents
        .iter()
        .find(|a| a.id == id)
        .or(agents.first())
        .cloned()
        .unwrap_or_else(|| default_agents().remove(0))
}

#[cfg(test)]
mod text_file_tests {
    use super::*;

    #[test]
    fn text_is_told_apart_from_binary() {
        assert_eq!(decode_text(b"{\"a\": 1}").as_deref(), Some("{\"a\": 1}"));
        assert_eq!(decode_text("ünïcödé".as_bytes()).as_deref(), Some("ünïcödé"));
        // UTF-8 with a byte-order mark (Notepad) and UTF-16 (PowerShell's `>`).
        assert_eq!(decode_text(b"\xEF\xBB\xBFhello").as_deref(), Some("hello"));
        assert_eq!(decode_text(b"\xFF\xFEh\0i\0").as_deref(), Some("hi"));
        assert_eq!(decode_text(b"\xFE\xFF\0h\0i").as_deref(), Some("hi"));
        // A few bytes in an older 8-bit encoding are kept; binary data isn't.
        let latin1: Vec<u8> = b"caf\xE9 ".iter().copied().chain(std::iter::repeat_n(b'a', 200)).collect();
        assert!(decode_text(&latin1).is_some_and(|s| s.starts_with("caf\u{FFFD} ")));
        assert_eq!(decode_text(b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR"), None);
        assert_eq!(decode_text(&[0xC3u8, 0x28, 0xA0, 0xA1, 0xE2, 0x28, 0xA1]), None);
        assert_eq!(decode_text(b"").as_deref(), Some(""));
    }

    #[test]
    fn reads_text_files_and_refuses_others() {
        let dir = std::env::temp_dir().join(format!("alienlink-textfile-{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("data.json"), "{\"ok\": true}").unwrap();
        std::fs::write(dir.join("photo.bin"), [0u8, 1, 2, 3, 0, 5]).unwrap();
        assert_eq!(read_text_file(&dir.join("data.json")).unwrap(), ("data.json".to_string(), "{\"ok\": true}".to_string()));
        let err = read_text_file(&dir.join("photo.bin")).unwrap_err().to_string();
        assert!(err.contains("photo.bin isn't a text file"), "{err}");
        assert!(read_text_file(&dir).unwrap_err().to_string().contains("is a folder"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod upgrade_tests {
    use super::*;

    #[test]
    fn coder_gets_apps_once_and_user_choices_stick() {
        let dir = std::env::temp_dir().join(format!("alienlink-agents-{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("agents.json");
        let mut agents = default_agents();
        for a in agents.iter_mut() {
            a.tools.retain(|t| t != "apps" && t != "images"); // as saved before these tool groups existed
            if a.id == "coder" {
                a.tools.retain(|t| t != "web");
            }
            if a.id == "assistant" {
                a.tools.retain(|t| t != "web");
                a.system_prompt = ASSISTANT_PROMPT_V2.into();
            }
        }
        write_json_atomic(&path, &agents).unwrap();

        upgrade_agents(&path, 0).unwrap();
        let coder = load_agents(&path).into_iter().find(|a| a.id == "coder").unwrap();
        assert!(coder.tools.contains(&"apps".to_string()));
        assert!(coder.tools.contains(&"web".to_string()), "v4: Coder can look things up");
        let researcher = load_agents(&path).into_iter().find(|a| a.id == "researcher").unwrap();
        assert_eq!(researcher.tools, ["web"], "the Researcher had web already and gets nothing else");
        let assistant = load_agents(&path).into_iter().find(|a| a.id == "assistant").unwrap();
        assert!(!assistant.tools.contains(&"apps".to_string()), "only Coder is upgraded");
        assert!(assistant.tools.contains(&"images".to_string()), "v2: Assistant can create pictures");
        assert!(assistant.tools.contains(&"web".to_string()), "v3: Assistant can search the web");
        assert!(assistant.system_prompt.contains("web_search"), "its unchanged prompt says when to search");

        // The user turns it off again; an up-to-date version never re-adds it.
        let mut off = coder.clone();
        off.tools.retain(|t| t != "apps");
        save_agent(&path, off).unwrap();
        upgrade_agents(&path, AGENTS_VERSION).unwrap();
        let coder = load_agents(&path).into_iter().find(|a| a.id == "coder").unwrap();
        assert!(!coder.tools.contains(&"apps".to_string()));
        let _ = std::fs::remove_dir_all(dir);
    }
}
