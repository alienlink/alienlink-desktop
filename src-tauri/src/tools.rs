//! Built-in tools agents can call: workspace files, shell commands, and the web.
//! File tools are confined to the conversation's workspace folder.

use std::path::{Component, Path, PathBuf};
use std::process::Stdio;
use std::sync::LazyLock;
use std::time::Duration;

use anyhow::{Context, anyhow, bail};
use regex::Regex;
use serde_json::{Value, json};

use crate::state::AppState;
use crate::util::truncate;

const MAX_OUTPUT: usize = 24_000;
const SKIP_DIRS: &[&str] = &[".git", "node_modules", "target", ".venv", "__pycache__", "dist", "build"];

/// A tool's result: text for the model, plus pictures (stored as chat attachments). The user
/// sees them with the tool call; the most recent ones also go to models that can see images
/// (see `agent::build_request`).
#[derive(Default)]
pub struct ToolOutput {
    pub text: String,
    pub images: Vec<crate::store::ImageRef>,
    /// Shown to the user with the result (`Message::warnings`): a picture drawn on this computer
    /// because no cloud service could draw it, say.
    pub warnings: Vec<String>,
}

/// Runs a tool, including those that return pictures as well as text.
pub async fn execute_with_images(
    state: &AppState,
    conversation_id: &str,
    workspace: Option<&Path>,
    name: &str,
    args: &Value,
) -> anyhow::Result<ToolOutput> {
    if name == "generate_image" {
        return crate::images::tool_generate(state, conversation_id, args).await;
    }
    if name == "save_notes" {
        let notes = args.get("notes").and_then(Value::as_str).unwrap_or("").trim().to_string();
        if notes.is_empty() {
            bail!("missing argument `notes`");
        }
        let dir = state.conversations_dir();
        let mut conv = crate::store::load_conversation(&dir, conversation_id)?;
        // Notes carry over to every round, so a made-up source would mislead all of them.
        let unverified = unverified_sources(&notes, &conv);
        if !unverified.is_empty() {
            bail!(
                "Notes not saved: {} never returned data in this task: {}. Only list sources that worked (fetch them \
                 first), or mark them as failed on the same line (e.g. \"failed: 404\"). Then call save_notes again.",
                if unverified.len() == 1 { "this URL" } else { "these URLs" },
                unverified.join(", ")
            );
        }
        let mut kept = notes;
        if kept.len() > crate::store::MAX_NOTES {
            let mut cut = crate::store::MAX_NOTES;
            while !kept.is_char_boundary(cut) {
                cut -= 1;
            }
            kept.truncate(cut);
        }
        let len = kept.len();
        conv.notes = kept;
        crate::store::save_conversation(&dir, &conv)?;
        return Ok(ToolOutput {
            text: format!("Saved your notes ({len} characters). Every next round starts with them."),
            ..Default::default()
        });
    }
    if name == "update_plan" {
        let steps = parse_plan(args)?;
        return Ok(ToolOutput { text: plan_summary(&steps), ..Default::default() });
    }
    if name == "task_complete" {
        state.loops.mark_complete(conversation_id);
        let why = args.get("summary").and_then(Value::as_str).unwrap_or("").trim();
        let text = format!(
            "The task is marked complete; no more rounds will run.{} Now give your final result.",
            if why.is_empty() { String::new() } else { format!(" Reason: {why}.") }
        );
        return Ok(ToolOutput { text, ..Default::default() });
    }
    if name.starts_with("mcp__") {
        // Connectors can return pictures: Blender's renders, GIMP's canvas, asset previews.
        let out = state.mcp.call(name, args.clone()).await?;
        let (images, skipped) = save_tool_images(&state.root, conversation_id, &out.images);
        let text = if skipped > 0 {
            format!("{}\n[{skipped} image(s) in a format AlienLink can't show were left out]", out.text)
        } else {
            out.text
        };
        return Ok(ToolOutput { text, images, ..Default::default() });
    }
    execute(state, conversation_id, workspace, name, args).await.map(|text| ToolOutput { text, ..Default::default() })
}

/// Saves the images a tool returned with the chat. Returns them, and how many couldn't be saved
/// (formats other than PNG, JPEG, WebP, GIF and BMP, or broken data).
fn save_tool_images(root: &Path, conversation_id: &str, images: &[crate::store::ImageInput]) -> (Vec<crate::store::ImageRef>, usize) {
    let mut saved = Vec::new();
    for img in images {
        if let Ok(mut refs) = crate::store::save_images(root, conversation_id, std::slice::from_ref(img)) {
            saved.append(&mut refs);
        }
    }
    let skipped = images.len() - saved.len();
    (saved, skipped)
}

/// A URL's host and path, for comparing sources (the query, case of the host and a trailing slash
/// don't matter).
fn source_key(url: &str) -> String {
    let no_query = url.split(['?', '#']).next().unwrap_or(url);
    let rest = no_query.split_once("://").map_or(no_query, |(_, r)| r);
    let (host, path) = rest.split_once('/').unwrap_or((rest, ""));
    format!("{}/{}", host.to_lowercase(), path.trim_end_matches('/'))
}

/// URLs in `notes` that never returned data in this conversation (no successful web_fetch of them),
/// except ones the notes mark as failed on the same line.
fn unverified_sources(notes: &str, conv: &crate::store::Conversation) -> Vec<String> {
    static URL: LazyLock<Regex> = LazyLock::new(|| Regex::new(r#"https?://[^\s)\]>"'`,]+"#).unwrap());
    static FAILED: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)fail|error|unreachable|not work|n't work|broken|timed? ?out|no data|blocked|tried|\b(?:4|5)\d\d\b").unwrap()
    });
    let worked: std::collections::HashSet<String> = conv
        .messages
        .iter()
        .filter(|m| m.role == "tool" && m.tool_status.as_deref() == Some("ok") && m.content.starts_with("HTTP 2"))
        .filter_map(|m| m.tool_call_id.as_deref())
        .filter_map(|id| conv.messages.iter().flat_map(|m| &m.tool_calls).find(|c| c.id == id && c.name == "web_fetch"))
        .filter_map(|c| serde_json::from_str::<Value>(&c.arguments).ok()?.get("url")?.as_str().map(source_key))
        .collect();
    let mut out: Vec<String> = Vec::new();
    for line in notes.lines() {
        if FAILED.is_match(line) {
            continue;
        }
        for m in URL.find_iter(line) {
            let url = m.as_str().trim_end_matches(['.', ';', ':', '*']);
            if !worked.contains(&source_key(url)) && !out.iter().any(|u| u == url) {
                out.push(url.to_string());
            }
        }
    }
    out
}

/// For repeating tasks: the agent's working memory across rounds.
pub fn save_notes_definition() -> Value {
    func(
        "save_notes",
        "Save your notes for this repeating task; every later round starts with them. Replaces the previous notes, so \
         include everything worth keeping: where the data comes from (exact URL, tool and arguments, how to read the \
         value from the result), anything you set up (e.g. a script in the workspace), the running state (recent \
         values, positions, decisions and why). Keep it short and factual: only sources that actually returned the \
         data and values you actually read from tool results, never invented or simulated ones.",
        json!({
            "type": "object",
            "properties": { "notes": { "type": "string", "description": "The full notes, in Markdown." } },
            "required": ["notes"]
        }),
    )
}

/// For repeating tasks: the agent ends the schedule when the whole task is done.
pub fn task_complete_definition() -> Value {
    func(
        "task_complete",
        "End this repeating task: call it only when the whole task is finished (its goal is reached or it can't \
         continue), not after a normal round. No more rounds run afterwards.",
        json!({
            "type": "object",
            "properties": { "summary": { "type": "string", "description": "Why the task is complete." } },
            "required": ["summary"]
        }),
    )
}

/// The agent's plan for a task with several steps, shown to the user as a checklist above the
/// message box (the chat reads it from the latest call's arguments).
pub fn update_plan_definition() -> Value {
    func(
        "update_plan",
        "Show the user your plan for a task with several steps, as a checklist they can follow, and keep it current. \
         Call it before starting, with every step (the first one in_progress, the rest pending), then again whenever a \
         step finishes or the plan changes, always sending the whole list. Keep exactly one step in_progress while you \
         work. 2 to 8 steps of a few words each. Skip it for questions and one-step tasks.",
        json!({
            "type": "object",
            "properties": {
                "steps": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "step": { "type": "string", "description": "What this step does, in a few words." },
                            "status": { "type": "string", "enum": ["pending", "in_progress", "done"] }
                        },
                        "required": ["step", "status"]
                    }
                }
            },
            "required": ["steps"]
        }),
    )
}

/// One step of an agent's plan. `status` is "pending", "in_progress" or "done".
#[derive(Debug, PartialEq)]
pub struct PlanStep {
    pub step: String,
    pub status: &'static str,
}

/// Most steps a plan may have.
const MAX_PLAN_STEPS: usize = 12;

/// Reads update_plan's arguments, taking the variations small models send ("completed",
/// "in progress", `content` for `step`, a bare string for a pending step). Keep in step with
/// `parsePlan` in the frontend (`src/lib/plan.ts`).
pub fn parse_plan(args: &Value) -> anyhow::Result<Vec<PlanStep>> {
    let list = args
        .get("steps")
        .or_else(|| args.get("plan"))
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow!(r#"missing `steps`: send the whole list, e.g. {{"steps": [{{"step": "Read the code", "status": "in_progress"}}]}}"#))?;
    if list.is_empty() {
        bail!("`steps` is empty: send every step of the plan");
    }
    if list.len() > MAX_PLAN_STEPS {
        bail!("{} steps is too many: keep the plan to {MAX_PLAN_STEPS} or fewer by merging small steps", list.len());
    }
    list.iter()
        .enumerate()
        .map(|(i, s)| {
            let text = s
                .as_str()
                .or_else(|| ["step", "content", "title", "text"].iter().find_map(|k| s.get(*k)?.as_str()))
                .map(str::trim)
                .filter(|t| !t.is_empty())
                .ok_or_else(|| anyhow!("step {} has no text: give each step a `step`", i + 1))?;
            let raw = s.get("status").and_then(Value::as_str).unwrap_or("pending");
            let status = plan_status(raw)
                .ok_or_else(|| anyhow!("step {} has status `{raw}`: use pending, in_progress or done", i + 1))?;
            Ok(PlanStep { step: text.to_string(), status })
        })
        .collect()
}

fn plan_status(raw: &str) -> Option<&'static str> {
    match raw.trim().to_lowercase().replace([' ', '-'], "_").as_str() {
        "pending" | "todo" | "to_do" | "not_started" | "waiting" => Some("pending"),
        "in_progress" | "inprogress" | "active" | "doing" | "current" | "started" | "working" => Some("in_progress"),
        "done" | "completed" | "complete" | "finished" | "ok" => Some("done"),
        _ => None,
    }
}

/// update_plan's reply to the agent: where it stands, and a nudge when the plan isn't kept right.
fn plan_summary(steps: &[PlanStep]) -> String {
    let done = steps.iter().filter(|s| s.status == "done").count();
    let active: Vec<&str> = steps.iter().filter(|s| s.status == "in_progress").map(|s| s.step.as_str()).collect();
    let mut out = format!("Plan updated: {done} of {} done.", steps.len());
    if done == steps.len() {
        out.push_str(" Every step is done: give your final answer.");
    } else if active.is_empty() {
        out.push_str(" No step is in_progress: mark the one you're working on.");
    } else {
        out.push_str(&format!(" Now: {}.", active[0]));
        if active.len() > 1 {
            out.push_str(" Keep only one step in_progress at a time.");
        }
    }
    out
}

fn func(name: &str, description: &str, params: Value) -> Value {
    json!({ "type": "function", "function": { "name": name, "description": description, "parameters": params } })
}

/// OpenAI-style tool definitions for the enabled groups.
pub fn definitions(groups: &[String], has_workspace: bool) -> Vec<Value> {
    let on = |g: &str| groups.iter().any(|x| x == g);
    let mut out = Vec::new();
    if on("files") && has_workspace {
        out.push(func("list_directory", "List files and folders in a workspace directory.", json!({
            "type": "object",
            "properties": { "path": { "type": "string", "description": "Directory relative to the workspace root. Defaults to the root." } }
        })));
        out.push(func("read_file", "Read a text file from the workspace. Returns numbered lines.", json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "File path relative to the workspace root." },
                "offset": { "type": "integer", "description": "First line to read (1-based)." },
                "limit": { "type": "integer", "description": "Maximum number of lines (default 400)." }
            },
            "required": ["path"]
        })));
        out.push(func("write_file", "Create or overwrite a file in the workspace with the given content.", json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "File path relative to the workspace root." },
                "content": { "type": "string", "description": "Full new file content." }
            },
            "required": ["path", "content"]
        })));
        out.push(func("edit_file", "Replace one exact occurrence of old_string with new_string in a workspace file. old_string must match exactly once.", json!({
            "type": "object",
            "properties": {
                "path": { "type": "string" },
                "old_string": { "type": "string" },
                "new_string": { "type": "string" }
            },
            "required": ["path", "old_string", "new_string"]
        })));
        out.push(func("search_files", "Search file contents in the workspace with a regular expression. Returns path:line: text matches.", json!({
            "type": "object",
            "properties": {
                "pattern": { "type": "string", "description": "Regular expression to search for." },
                "path": { "type": "string", "description": "Subdirectory to search in. Defaults to the root." }
            },
            "required": ["pattern"]
        })));
    }
    if on("shell") {
        let shell = if cfg!(windows) { "PowerShell" } else { "sh" };
        out.push(func("run_command", &format!(
            "Run a {shell} command in the workspace folder. By default waits for it to finish (up to 120 seconds) and returns its output. \
             Set background to true for long-running commands such as dev servers, watchers or long builds: it returns a task id at once, \
             and you can check on it with read_task_output and end it with stop_task."
        ), json!({
            "type": "object",
            "properties": {
                "command": { "type": "string" },
                "background": { "type": "boolean", "description": "Run in the background and return a task id immediately." }
            },
            "required": ["command"]
        })));
        out.push(func("read_task_output", "Read the status and latest output of a background task started with run_command.", json!({
            "type": "object",
            "properties": {
                "task_id": { "type": "string" },
                "max_chars": { "type": "integer", "description": "How much of the newest output to return (default 6000)." }
            },
            "required": ["task_id"]
        })));
        out.push(func("stop_task", "Stop a running background task.", json!({
            "type": "object",
            "properties": { "task_id": { "type": "string" } },
            "required": ["task_id"]
        })));
    }
    if on("apps") {
        let mac = cfg!(target_os = "macos");
        let (ide, ide_file, ide_id, tool_paths) = if mac {
            ("Xcode", "an .xcodeproj or .xcworkspace in Xcode", "xcode", "xcodebuild, Build.sh, RunUAT.sh and GenerateProjectFiles.sh")
        } else {
            ("Visual Studio", "a .sln in Visual Studio", "visualstudio", "MSBuild, Build.bat, RunUAT and UnrealEditor-Cmd")
        };
        out.push(func("list_apps", &format!("List developer apps installed on this computer ({ide}, VS Code, Unreal Engine versions and source builds) with their ids, versions and tool paths such as {tool_paths}."), json!({
            "type": "object", "properties": {}
        })));
        out.push(func("open_app", &format!("Open a developer app, optionally with a file or folder: {ide_file}, a folder or file in VS Code, a .uproject in Unreal Editor. The app keeps running on its own."), json!({
            "type": "object",
            "properties": {
                "app": { "type": "string", "description": format!("App id from list_apps, or a family: {ide_id}, vscode, unreal.") },
                "path": { "type": "string", "description": "File or folder to open; relative paths are in the workspace." },
                "args": { "type": "array", "items": { "type": "string" }, "description": "Extra command-line arguments." }
            },
            "required": ["app"]
        })));
        let project_files = if mac { "Xcode workspace" } else { "Visual Studio solution" };
        out.push(func("unreal", &format!("Run an Unreal Engine project action in the background with the engine the project uses: generate_project_files ({project_files}), build (compile, default target <Project>Editor), package (BuildCookRun into a Packaged folder) or open_editor. Returns a task id; follow it with read_task_output."), json!({
            "type": "object",
            "properties": {
                "action": { "type": "string", "enum": ["generate_project_files", "build", "package", "open_editor"] },
                "project": { "type": "string", "description": "Path to the .uproject file (relative paths are in the workspace)." },
                "target": { "type": "string", "description": "Build target, e.g. MyGameEditor or MyGame. Defaults to <Project>Editor." },
                "configuration": { "type": "string", "description": "Development (default), DebugGame, Shipping…" },
                "platform": { "type": "string", "description": if mac { "Mac (default), IOS…" } else { "Win64 (default), Linux, Android…" } },
                "compiler": { "type": "string", "description": if mac { "Not needed on macOS (Xcode's clang is used)." } else { "Override the compiler, e.g. VisualStudio2022. By default the newest installed Visual Studio the engine supports is used." } }
            },
            "required": ["action", "project"]
        })));
        if cfg!(windows) {
            out.push(func("msbuild", "Build a Visual Studio solution or project (.sln, .vcxproj, .csproj) with MSBuild in the background. Returns a task id; follow it with read_task_output.", json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Solution or project file (relative paths are in the workspace)." },
                    "configuration": { "type": "string", "description": "e.g. Debug, Release, Development Editor" },
                    "platform": { "type": "string", "description": "e.g. x64, Win64, Any CPU" },
                    "target": { "type": "string", "description": "Build (default), Rebuild or Clean" }
                },
                "required": ["path"]
            })));
        }
    }
    if on("images") {
        out.push(func(
            "generate_image",
            "Create a picture from a text description with the local image model. The user sees it in the chat. \
             Write the prompt as a detailed visual description in English: subject, setting, style, lighting, composition. \
             Takes about 10–60 seconds at the standard size; 2K and 4K take many times longer, so use them only when the \
             user asks for a big, high-resolution or 4K picture (or a wallpaper).\n\
             Words in the picture: image models misspell words, can't write letters like ă, ș, ț or Cyrillic, and garble \
             anything longer than a few words. So for a title, caption, name, slogan, any non-English text or more than a \
             few words, put the exact words in `text` (and leave them out of the prompt): AlienLink writes them on with a \
             real font, spelled exactly. Only for one to three English words that belong inside the scene (a shop sign, \
             a label on a bottle), put the exact words in double quotes in the prompt and say where they are, e.g. a red \
             neon sign above the door that reads \"OPEN\".",
            json!({
                "type": "object",
                "properties": {
                    "prompt": { "type": "string", "description": "Detailed description of the picture, in English. Short in-scene text goes in double quotes; titles and captions go in `text` instead." },
                    "text": { "type": "string", "description": "Exact words to write on the finished picture with a real font (title, caption, any language). A line break starts a new line. Optional." },
                    "text_position": { "type": "string", "enum": ["top", "center", "bottom"], "description": "Where the text goes. Default bottom." },
                    "text_size": { "type": "string", "enum": ["small", "medium", "large", "huge"], "description": "Text size. Default medium." },
                    "text_color": { "type": "string", "description": "white (default), black, yellow, red, blue, green, orange or #rrggbb." },
                    "text_style": { "type": "string", "enum": ["outline", "band", "plain"], "description": "outline (default, readable anywhere), band (a dark strip behind it) or plain." },
                    "aspect": { "type": "string", "enum": ["square", "portrait", "landscape", "wide", "ultrawide"], "description": "Shape: wide is 16:9, ultrawide 21:9. Default square." },
                    "size": { "type": "string", "enum": ["draft", "quick", "standard", "2k", "4k"], "description": "Resolution: draft (512×512 for a square, about 4× faster than standard: for trying an idea or when the user wants it fast), quick (768×768 for a square, the default: about twice as fast as standard), standard (about 1 megapixel, 1024×1024), 2k (long side 2560) or 4k (long side 3840, e.g. 3840×2160 wide). Bigger is much slower on computers without a strong graphics card; only ask for more than quick when the user wants a bigger picture." },
                    "negative_prompt": { "type": "string", "description": "Things to keep out of the picture (optional), e.g. \"cars, people\". Using it makes the picture about twice as slow, so only add it when something unwanted keeps appearing; otherwise describe what you want." },
                    "seed": { "type": "integer", "description": "Reuse a seed from an earlier picture to make a close variation (optional). It draws the whole picture again; to keep a picture and change it, use change_image." },
                    "change_image": { "type": "string", "description": "Change an existing picture instead of drawing a new one (optional): \"last\" for the latest picture in this chat (one the user attached or one you made), or a picture's path (from an earlier generate_image result, or a PNG/JPEG/WebP file). The picture is redrawn on top of itself, so it stays recognisable. Use it when the user wants an existing picture with more detail or a change (\"make the sky orange\", \"add a hat\"). Write `prompt` as the whole picture as it should look, not just the change. Shape and size come from the picture, unless `size` is standard, 2k or 4k: then it's made bigger (long side 1280, 2560 or 3840) and redrawn at that size with new detail, not just stretched (keep the same prompt for that). Bigger is much slower." },
                    "change_amount": { "type": "string", "enum": ["detail", "small", "big", "redraw"], "description": "With change_image: how much to change. detail keeps the picture and adds finer detail; small (default) keeps layout and colours with small changes; big keeps the rough layout; redraw keeps only rough shapes and colours." },
                    "model": { "type": "string", "enum": image_model_ids(), "description": image_model_description() }
                },
                "required": ["prompt"]
            }),
        ));
    }
    if on("web") {
        out.push(func("web_search", "Search the web. Returns titles, URLs and snippets. For live data (prices, rates, \
             weather) go straight to a free data source with web_fetch instead (see web_fetch).", json!({
            "type": "object",
            "properties": { "query": { "type": "string" } },
            "required": ["query"]
        })));
        out.push(func("web_fetch", FETCH_DESCRIPTION, json!({
            "type": "object",
            "properties": { "url": { "type": "string" } },
            "required": ["url"]
        })));
        out.push(func(
            "get_location",
            "Find where the user is: city, region, country, coordinates and time zone. Call it whenever the answer \
             depends on where they are and they haven't said (weather, local time, nearby places, local news, prices in \
             their currency, \"where am I\"). Needs no arguments and no setup.",
            json!({ "type": "object", "properties": {} }),
        ));
    }
    out
}

/// `generate_image`'s `model` choices: "auto" and every image model AlienLink offers.
fn image_model_ids() -> Vec<&'static str> {
    std::iter::once("auto").chain(crate::images::BUNDLES.iter().map(|b| b.id)).collect()
}

/// What each image model is best at, for the agent choosing one.
fn image_model_description() -> String {
    let models: Vec<String> = crate::images::BUNDLES.iter().map(|b| format!("`{}`: {}", b.id, b.best_for)).collect();
    format!(
        "Image model (optional). Leave it out or use `auto` for the user's default, which also picks a model that writes \
         words well when the prompt has quoted text. Choose one when the picture needs it: {}. Only downloaded models \
         work; if you pick another, you're told which are downloaded.",
        models.join("; ")
    )
}

/// web_fetch's description, with free public data sources that need no key or search, so agents
/// can go straight to live data (and keep using the same URL every round of a repeating task).
const FETCH_DESCRIPTION: &str = "Fetch a web page or API and return its text content (JSON as-is).\n\
Free data sources (no key needed; fetch them directly, no search):\n\
- Stocks, ETFs, indexes, crypto, currencies: https://query1.finance.yahoo.com/v8/finance/chart/SYMBOL?range=1d&interval=1d \
  (SYMBOL e.g. U for Unity Software, AAPL, ^GSPC, BTC-USD, EURUSD=X). Price: chart.result[0].meta.regularMarketPrice; \
  previous close: meta.chartPreviousClose. Use range=5d&interval=1h for a recent trend.\n\
- Crypto: https://api.coingecko.com/api/v3/simple/price?ids=bitcoin,ethereum&vs_currencies=usd\n\
- Exchange rates: https://api.frankfurter.dev/v1/latest?base=USD&symbols=EUR,GBP\n\
- Weather now, by city name in one step (no coordinates needed): \
  https://wttr.in/CITY?m&format=%l:+%C,+%t+(feels+like+%f),+wind+%w,+humidity+%h,+rain+%p\n\
- Weather forecast: https://geocoding-api.open-meteo.com/v1/search?name=CITY&count=1 for the coordinates, then \
  https://api.open-meteo.com/v1/forecast?latitude=LAT&longitude=LON&daily=temperature_2m_max,temperature_2m_min,precipitation_sum&timezone=auto\n\
- Encyclopedia: https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch=TERMS&format=json";

/// Tools that change things outside the chat need the user's OK, depending on the chat's mode.
pub fn needs_approval(name: &str, mode: &str) -> bool {
    let risky = is_edit(name)
        || matches!(name, "run_command" | "open_app" | "unreal" | "msbuild")
        || name.starts_with("mcp__");
    match mode {
        "auto" => false,
        "acceptEdits" => risky && !is_edit(name),
        _ => risky,
    }
}

pub fn is_edit(name: &str) -> bool {
    matches!(name, "write_file" | "edit_file")
}

/// Tools allowed in plan mode: they only look, never change anything.
pub fn is_read_only(name: &str) -> bool {
    matches!(
        name,
        "list_directory" | "read_file" | "search_files" | "web_search" | "web_fetch" | "get_location" | "read_task_output" | "list_apps"
    )
}

/// For file-editing calls: the resolved path, its workspace-relative form, and current content (if any).
pub fn edit_target(workspace: &Path, args: &Value) -> Option<(PathBuf, String, Option<String>)> {
    let rel = args.get("path")?.as_str()?;
    let p = resolve(workspace, rel).ok()?;
    let root = dunce::canonicalize(workspace).ok()?;
    let rel_norm = p.strip_prefix(&root).unwrap_or(&p).to_string_lossy().replace('\\', "/");
    let before = std::fs::read_to_string(&p).ok();
    Some((p, rel_norm, before))
}

/// A file or folder for an app or build tool. Unlike file tools these may be outside the
/// workspace (projects live anywhere), but they must exist; relative paths are in the workspace.
fn outside_path(workspace: Option<&Path>, p: &str) -> anyhow::Result<PathBuf> {
    let path = Path::new(p);
    let full = if path.is_absolute() {
        path.to_path_buf()
    } else {
        workspace.ok_or_else(|| anyhow!("`{p}` is relative but this chat has no workspace folder; use a full path"))?.join(path)
    };
    if !full.exists() {
        bail!("`{}` doesn't exist", full.display());
    }
    Ok(dunce::canonicalize(&full).unwrap_or(full))
}

/// Starts a build as a background task and returns a short report with its first output.
async fn start_build_task(state: &AppState, conversation_id: &str, line: &str, cwd: Option<&Path>, what: &str) -> anyhow::Result<String> {
    let id = state.tasks.spawn(conversation_id, line, cwd)?;
    tokio::time::sleep(Duration::from_millis(2000)).await;
    let info = state.tasks.info(&id);
    let early = state.tasks.output(&id, 2000).unwrap_or_default();
    Ok(format!(
        "Started {what} as background task {id} (status: {}). Builds can take many minutes; check progress with read_task_output.\nCommand: {line}\n{}",
        info.map(|i| i.status).unwrap_or_default(),
        if early.trim().is_empty() { "No output yet.".to_string() } else { format!("First output:\n{early}") }
    ))
}

/// Resolves a workspace-relative path for revert operations.
pub fn resolve_in(workspace: &Path, rel: &str) -> anyhow::Result<PathBuf> {
    resolve(workspace, rel)
}

pub async fn execute(
    state: &AppState,
    conversation_id: &str,
    workspace: Option<&Path>,
    name: &str,
    args: &Value,
) -> anyhow::Result<String> {
    let s = |k: &str| args.get(k).and_then(Value::as_str);
    let req = |k: &str| s(k).ok_or_else(|| anyhow!("missing argument `{k}`"));
    let ws = || workspace.ok_or_else(|| anyhow!("This chat has no workspace folder. Ask the user to pick one."));

    if name.starts_with("mcp__") {
        return state.mcp.call(name, args.clone()).await.map(|out| out.text);
    }
    match name {
        "list_directory" => list_directory(&resolve(ws()?, s("path").unwrap_or("."))?),
        "read_file" => {
            let offset = args.get("offset").and_then(Value::as_u64).unwrap_or(1).max(1) as usize;
            let limit = args.get("limit").and_then(Value::as_u64).unwrap_or(400) as usize;
            read_file(&resolve(ws()?, req("path")?)?, offset, limit)
        }
        "write_file" => {
            let p = resolve(ws()?, req("path")?)?;
            let content = req("content")?;
            if let Some(parent) = p.parent() {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::write(&p, content)?;
            Ok(format!("Wrote {} bytes to {}", content.len(), req("path")?))
        }
        "edit_file" => {
            let p = resolve(ws()?, req("path")?)?;
            let text = std::fs::read_to_string(&p).context("couldn't read file")?;
            let (old, new) = (req("old_string")?, req("new_string")?);
            match text.matches(old).count() {
                0 => bail!("old_string was not found in the file"),
                1 => {
                    std::fs::write(&p, text.replacen(old, new, 1))?;
                    Ok(format!("Edited {}", req("path")?))
                }
                n => bail!("old_string matches {n} times; include more surrounding text so it matches once"),
            }
        }
        "search_files" => search_files(ws()?, &resolve(ws()?, s("path").unwrap_or("."))?, req("pattern")?),
        "run_command" if args.get("background").and_then(Value::as_bool).unwrap_or(false) => {
            let id = state.tasks.spawn(conversation_id, req("command")?, workspace)?;
            // Give it a moment so early errors (typos, missing tools) show up right away.
            tokio::time::sleep(Duration::from_millis(1500)).await;
            let info = state.tasks.info(&id);
            let early = state.tasks.output(&id, 2000).unwrap_or_default();
            Ok(format!(
                "Started background task {id} (status: {}).\n{}",
                info.map(|i| i.status).unwrap_or_default(),
                if early.trim().is_empty() { "No output yet.".to_string() } else { format!("First output:\n{early}") }
            ))
        }
        "run_command" => run_command(req("command")?, workspace).await,
        "read_task_output" => {
            let id = req("task_id")?;
            let info = state.tasks.info(id).ok_or_else(|| anyhow!("no background task `{id}`"))?;
            if info.conversation_id != conversation_id {
                bail!("task `{id}` belongs to another chat");
            }
            let max = args.get("max_chars").and_then(Value::as_u64).unwrap_or(6000).clamp(200, 20_000) as usize;
            let elapsed = (info.ended_at.unwrap_or_else(crate::util::now_ms) - info.started_at) / 1000;
            Ok(format!(
                "Task {id}: {}{} after {elapsed}s\nCommand: {}\n--- output ---\n{}",
                info.status,
                info.exit_code.map(|c| format!(" (exit code {c})")).unwrap_or_default(),
                info.command,
                state.tasks.output(id, max)?
            ))
        }
        "stop_task" => {
            let id = req("task_id")?;
            match state.tasks.info(id) {
                Some(i) if i.conversation_id == conversation_id => {
                    state.tasks.stop(id)?;
                    Ok(format!("Stopped task {id}."))
                }
                Some(_) => bail!("task `{id}` belongs to another chat"),
                None => bail!("no background task `{id}`"),
            }
        }
        "list_apps" => {
            let apps = crate::apps::detect().await;
            if apps.is_empty() {
                return Ok(format!(
                    "No {}, VS Code or Unreal Engine installs were found.",
                    if cfg!(target_os = "macos") { "Xcode" } else { "Visual Studio" }
                ));
            }
            Ok(apps
                .iter()
                .map(|a| {
                    let mut s = format!("- {} [{}]{} at {}", a.name, a.id, a.version.as_deref().map(|v| format!(" v{v}")).unwrap_or_default(), a.path);
                    if a.exe.is_none() {
                        s.push_str(" (can't be opened: program not built/found)");
                    }
                    for (k, p) in &a.tools {
                        s.push_str(&format!("\n    {k}: {p}"));
                    }
                    s
                })
                .collect::<Vec<_>>()
                .join("\n"))
        }
        "open_app" => {
            let apps = crate::apps::detect().await;
            let id = req("app")?;
            let mut extra: Vec<String> = args
                .get("args")
                .and_then(Value::as_array)
                .map(|a| a.iter().filter_map(|v| v.as_str().map(String::from)).collect())
                .unwrap_or_default();
            let mut app = crate::apps::find(&apps, id).cloned();
            if let Some(p) = s("path") {
                let path = outside_path(workspace, p)?;
                // A .uproject opens in the engine it was made with.
                if id.starts_with("unreal") && path.extension().is_some_and(|e| e.eq_ignore_ascii_case("uproject")) {
                    app = Some(crate::apps::engine_for_project(&path, &apps).await?);
                }
                extra.insert(0, path.to_string_lossy().into_owned());
            }
            let app = app.ok_or_else(|| anyhow!("no installed app `{id}`. Use list_apps to see what's available."))?;
            let pid = crate::apps::launch(&app, &extra)?;
            Ok(format!("Opened {} (process {pid}).", app.name))
        }
        "unreal" => {
            let apps = crate::apps::detect().await;
            let project = outside_path(workspace, req("project")?)?;
            if !project.extension().is_some_and(|e| e.eq_ignore_ascii_case("uproject")) {
                bail!("`project` must be a .uproject file");
            }
            let engine = crate::apps::engine_for_project(&project, &apps).await?;
            let action = req("action")?;
            if action == "open_editor" {
                let pid = crate::apps::launch(&engine, &[project.to_string_lossy().into_owned()])?;
                return Ok(format!("Opened {} in {} (process {pid}).", project.display(), engine.name));
            }
            let opts = crate::apps::UnrealOptions {
                target: s("target").map(String::from),
                configuration: s("configuration").unwrap_or("Development").to_string(),
                platform: s("platform").unwrap_or(if cfg!(windows) { "Win64" } else if cfg!(target_os = "macos") { "Mac" } else { "Linux" }).to_string(),
                compiler: s("compiler").map(String::from).or_else(|| crate::apps::preferred_compiler(&engine, &apps)),
            };
            let (program, cmd_args) = crate::apps::unreal_command(&engine, action, &project, &opts)?;
            let line = crate::apps::shell_line(&program, &cmd_args);
            start_build_task(state, conversation_id, &line, project.parent(), &format!("Unreal {action} with {}", engine.name)).await
        }
        "msbuild" => {
            let apps = crate::apps::detect().await;
            let path = outside_path(workspace, req("path")?)?;
            let (program, cmd_args) = crate::apps::msbuild_command(&apps, &path, s("configuration"), s("platform"), s("target"))?;
            let line = crate::apps::shell_line(&program, &cmd_args);
            start_build_task(state, conversation_id, &line, path.parent(), "MSBuild").await
        }
        "web_search" => {
            let cfg = SearchConfig::from_settings(&*state.settings.read().await);
            web_search(&state.http, &cfg, req("query")?).await
        }
        "web_fetch" => web_fetch(&state.http, req("url")?).await,
        "get_location" => {
            let saved = state.settings.read().await.location.trim().to_string();
            if !saved.is_empty() {
                return Ok(format!("The user's location (they set it in AlienLink's Settings): {saved}."));
            }
            Ok(crate::location::locate(&state.http, false).await?.describe())
        }
        _ => bail!("unknown tool `{name}`"),
    }
}

/// Resolves `rel` inside `root`, refusing anything (including symlinks) that escapes it.
fn resolve(root: &Path, rel: &str) -> anyhow::Result<PathBuf> {
    let root = dunce::canonicalize(root).context("workspace folder doesn't exist")?;
    let candidate = Path::new(rel);
    let joined = if candidate.is_absolute() { candidate.to_path_buf() } else { root.join(candidate) };
    let mut norm = PathBuf::new();
    for c in joined.components() {
        match c {
            Component::ParentDir => {
                norm.pop();
            }
            Component::CurDir => {}
            other => norm.push(other),
        }
    }
    if !norm.starts_with(&root) {
        bail!("path `{rel}` is outside the workspace");
    }
    // Follow symlinks on the deepest part that exists.
    let mut existing = norm.as_path();
    while !existing.exists() {
        existing = existing.parent().ok_or_else(|| anyhow!("bad path"))?;
    }
    if !dunce::canonicalize(existing)?.starts_with(&root) {
        bail!("path `{rel}` resolves outside the workspace");
    }
    Ok(norm)
}

fn list_directory(dir: &Path) -> anyhow::Result<String> {
    let mut rows: Vec<(bool, String, u64)> = std::fs::read_dir(dir)
        .with_context(|| format!("can't read {}", dir.display()))?
        .filter_map(Result::ok)
        .map(|e| {
            let md = e.metadata().ok();
            (md.as_ref().is_some_and(|m| m.is_dir()), e.file_name().to_string_lossy().to_string(), md.map(|m| m.len()).unwrap_or(0))
        })
        .collect();
    rows.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.to_lowercase().cmp(&b.1.to_lowercase())));
    if rows.is_empty() {
        return Ok("(empty directory)".into());
    }
    let text = rows
        .iter()
        .map(|(d, n, s)| if *d { format!("{n}/") } else { format!("{n}  ({s} bytes)") })
        .collect::<Vec<_>>()
        .join("\n");
    Ok(truncate(&text, MAX_OUTPUT))
}

fn read_file(path: &Path, offset: usize, limit: usize) -> anyhow::Result<String> {
    let bytes = std::fs::read(path).with_context(|| format!("can't read {}", path.display()))?;
    if bytes.iter().take(8000).any(|b| *b == 0) {
        bail!("this looks like a binary file");
    }
    let text = String::from_utf8_lossy(&bytes);
    let total = text.lines().count();
    let body: Vec<String> = text
        .lines()
        .enumerate()
        .skip(offset - 1)
        .take(limit)
        .map(|(i, l)| format!("{:>5}\t{l}", i + 1))
        .collect();
    let mut out = body.join("\n");
    if offset - 1 + limit < total {
        out.push_str(&format!("\n[... {} more lines; use offset to read further]", total - (offset - 1 + limit)));
    }
    Ok(truncate(&out, MAX_OUTPUT))
}

fn search_files(root: &Path, dir: &Path, pattern: &str) -> anyhow::Result<String> {
    let re = Regex::new(pattern).context("invalid regular expression")?;
    let root = dunce::canonicalize(root)?;
    let mut hits = Vec::new();
    let walker = walkdir::WalkDir::new(dir).into_iter().filter_entry(|e| {
        !(e.file_type().is_dir() && SKIP_DIRS.contains(&e.file_name().to_string_lossy().as_ref()))
    });
    'files: for e in walker.filter_map(Result::ok) {
        if !e.file_type().is_file() || e.metadata().map(|m| m.len() > 2_000_000).unwrap_or(true) {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(e.path()) else { continue };
        let rel = e.path().strip_prefix(&root).unwrap_or(e.path()).to_string_lossy().replace('\\', "/");
        for (i, line) in text.lines().enumerate() {
            if re.is_match(line) {
                hits.push(format!("{rel}:{}: {}", i + 1, line.trim().chars().take(200).collect::<String>()));
                if hits.len() >= 200 {
                    hits.push("[... stopped at 200 matches]".into());
                    break 'files;
                }
            }
        }
    }
    Ok(if hits.is_empty() { "No matches.".into() } else { truncate(&hits.join("\n"), MAX_OUTPUT) })
}

async fn run_command(command: &str, workspace: Option<&Path>) -> anyhow::Result<String> {
    let mut cmd = if cfg!(windows) {
        let mut c = tokio::process::Command::new("powershell.exe");
        c.args(["-NoProfile", "-NonInteractive", "-Command", command]);
        c
    } else {
        let mut c = tokio::process::Command::new("sh");
        c.args(["-c", command]);
        c
    };
    if let Some(ws) = workspace {
        cmd.current_dir(ws);
    }
    // On macOS the app itself only has /usr/bin:/bin:/usr/sbin:/sbin; without this, Homebrew
    // tools, npm, nvm and the like are "command not found".
    cmd.env("PATH", crate::util::augmented_path());
    crate::util::python_utf8(&mut cmd);
    cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).kill_on_drop(true);
    crate::util::hide_window(&mut cmd);
    crate::util::own_process_group(&mut cmd);
    let child = cmd.spawn().context("couldn't start the shell")?;
    let _tie = crate::util::tie_to_app(&child);
    let pid = child.id();
    let out = match tokio::time::timeout(Duration::from_secs(120), child.wait_with_output()).await {
        Ok(out) => out?,
        Err(_) => {
            // kill_on_drop only ends the shell; also end what it started.
            crate::util::end_process_group(pid);
            bail!("command timed out after 120 seconds");
        }
    };
    let mut text = format!("exit code: {}\n", out.status.code().map_or("killed".into(), |c| c.to_string()));
    let (so, se) = (String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    if !so.trim().is_empty() {
        text.push_str(&format!("stdout:\n{so}\n"));
    }
    if !se.trim().is_empty() {
        text.push_str(&format!("stderr:\n{se}\n"));
    }
    Ok(truncate(&text, MAX_OUTPUT))
}

static TAG_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"<[^>]+>").unwrap());

fn strip_tags(s: &str) -> String {
    TAG_RE
        .replace_all(s, "")
        .replace("&amp;", "&")
        .replace("&quot;", "\"")
        .replace("&#x27;", "'")
        .replace("&#39;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .trim()
        .to_string()
}

/// How long web_search stays paused after the search service refuses a request (403/429).
const SEARCH_PAUSE: Duration = Duration::from_secs(5 * 60);
/// When the search service last refused a request; searches pause for [`SEARCH_PAUSE`] after it.
static SEARCH_REFUSED_AT: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);

/// What the model is told while searches are paused: plainly, so it stops retrying the search.
fn search_paused_message(status: Option<reqwest::StatusCode>, left: Duration) -> String {
    let why = status.map_or_else(|| "refused recent requests".to_string(), |s| format!("refused the request ({s})"));
    format!(
        "Web search is unavailable right now: the search service {why}, usually because of too many searches. \
         Searching is paused for about {} min. Don't call web_search again until then; use web_fetch on a URL you \
         already know (from your notes or earlier results) instead.",
        left.as_secs().div_ceil(60).max(1)
    )
}

/// Which search service web_search uses (from Settings → Agents).
#[derive(Clone, Debug, Default)]
pub struct SearchConfig {
    pub provider: String,
    pub api_key: Option<String>,
    pub searxng_url: Option<String>,
}

impl SearchConfig {
    pub fn from_settings(s: &crate::settings::Settings) -> Self {
        Self { provider: s.search_provider.clone(), api_key: s.search_api_key.clone(), searxng_url: s.searxng_url.clone() }
    }
}

/// One search hit, whichever service it came from.
struct Hit {
    title: String,
    url: String,
    snippet: String,
}

fn format_hits(hits: Vec<Hit>) -> String {
    if hits.is_empty() {
        return "No results.".into();
    }
    hits.into_iter()
        .take(8)
        .enumerate()
        .map(|(i, h)| format!("{}. {}\n   {}\n   {}", i + 1, strip_tags(&h.title), h.url, strip_tags(&h.snippet)))
        .collect::<Vec<_>>()
        .join("\n\n")
}

/// Reads hits from a JSON array whose items have a title, a URL (`url` or `link`) and a snippet
/// under `snippet_key`.
fn json_hits(items: Option<&Value>, snippet_key: &str) -> Vec<Hit> {
    items
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|r| {
                    Some(Hit {
                        title: r.get("title")?.as_str()?.to_string(),
                        url: r.get("url").or_else(|| r.get("link"))?.as_str()?.to_string(),
                        snippet: r.get(snippet_key).and_then(|s| s.as_str()).unwrap_or("").to_string(),
                    })
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Turns an error status from a keyed search service into a message the model and user can act on.
fn provider_status(name: &str, resp: reqwest::Response) -> anyhow::Result<reqwest::Response> {
    let status = resp.status();
    if status == reqwest::StatusCode::UNAUTHORIZED || status == reqwest::StatusCode::FORBIDDEN {
        bail!("{name} rejected the API key ({status}). Check it in Settings → Agents → Web search.");
    }
    if status == reqwest::StatusCode::TOO_MANY_REQUESTS {
        bail!("{name} says the search limit for this key is used up for now ({status}). Wait before searching again.");
    }
    Ok(resp.error_for_status()?)
}

async fn search_brave(http: &reqwest::Client, key: &str, query: &str) -> anyhow::Result<Vec<Hit>> {
    let resp = http
        .get(format!("https://api.search.brave.com/res/v1/web/search?q={}&count=8", urlencoding::encode(query)))
        .header("Accept", "application/json")
        .header("X-Subscription-Token", key)
        .timeout(Duration::from_secs(20))
        .send()
        .await?;
    let body: Value = provider_status("Brave Search", resp)?.json().await?;
    Ok(json_hits(body.pointer("/web/results"), "description"))
}

/// Google's results through Serper (google.serper.dev), with the user's Serper API key.
async fn search_serper(http: &reqwest::Client, key: &str, query: &str) -> anyhow::Result<Vec<Hit>> {
    let resp = http
        .post("https://google.serper.dev/search")
        .header("X-API-KEY", key)
        .json(&json!({ "q": query, "num": 8 }))
        .timeout(Duration::from_secs(20))
        .send()
        .await?;
    let body: Value = provider_status("Serper (Google)", resp)?.json().await?;
    Ok(json_hits(body.get("organic"), "snippet"))
}

async fn search_tavily(http: &reqwest::Client, key: &str, query: &str) -> anyhow::Result<Vec<Hit>> {
    let resp = http
        .post("https://api.tavily.com/search")
        .bearer_auth(key)
        .json(&json!({ "query": query, "max_results": 8 }))
        .timeout(Duration::from_secs(30))
        .send()
        .await?;
    let body: Value = provider_status("Tavily", resp)?.json().await?;
    Ok(json_hits(body.get("results"), "content"))
}

async fn search_searxng(http: &reqwest::Client, base: &str, query: &str) -> anyhow::Result<Vec<Hit>> {
    let base = base.trim().trim_end_matches('/');
    if !(base.starts_with("http://") || base.starts_with("https://")) {
        bail!("The SearXNG address must start with http:// or https:// (Settings → Agents → Web search).");
    }
    let resp = http
        .get(format!("{base}/search?q={}&format=json", urlencoding::encode(query)))
        .header("Accept", "application/json")
        .timeout(Duration::from_secs(20))
        .send()
        .await?;
    if resp.status() == reqwest::StatusCode::FORBIDDEN {
        bail!("This SearXNG instance doesn't allow JSON results. Add \"json\" to search.formats in its settings.yml.");
    }
    let body: Value = resp.error_for_status()?.json().await?;
    Ok(json_hits(body.get("results"), "content"))
}

/// Searches with the configured service. A keyed service that's down or unreachable falls back to
/// DuckDuckGo (saying so); a rejected key or used-up limit is reported, since retrying won't help.
pub async fn web_search(http: &reqwest::Client, cfg: &SearchConfig, query: &str) -> anyhow::Result<String> {
    let key = cfg.api_key.as_deref().map(str::trim).filter(|k| !k.is_empty());
    let searx = cfg.searxng_url.as_deref().map(str::trim).filter(|u| !u.is_empty());
    let (name, result) = match (cfg.provider.as_str(), key, searx) {
        ("brave", Some(k), _) => ("Brave Search", search_brave(http, k, query).await),
        ("tavily", Some(k), _) => ("Tavily", search_tavily(http, k, query).await),
        ("serper", Some(k), _) => ("Serper (Google)", search_serper(http, k, query).await),
        ("searxng", _, Some(u)) => ("SearXNG", search_searxng(http, u, query).await),
        _ => return keyless_search(http, query).await,
    };
    match result {
        Ok(hits) => Ok(format_hits(hits)),
        Err(e) if e.downcast_ref::<reqwest::Error>().is_some() => {
            let fallback = keyless_search(http, query)
                .await
                .map_err(|dd| anyhow!("{name} couldn't be reached ({e}), and the free search didn't work either ({dd})."))?;
            Ok(format!("({name} couldn't be reached: {e}. These results are from the free search.)\n\n{fallback}"))
        }
        Err(e) => Err(e),
    }
}

/// Search without any key: DuckDuckGo, and Wikipedia's search when DuckDuckGo is blocked, down or
/// finds nothing (Wikipedia can't give live data, so the result points to the free data sources).
async fn keyless_search(http: &reqwest::Client, query: &str) -> anyhow::Result<String> {
    let ddg = duckduckgo(http, query).await;
    if let Ok(text) = &ddg {
        if !text.starts_with("No results") {
            return ddg;
        }
    }
    let why = match &ddg {
        Ok(_) => "found nothing".to_string(),
        Err(e) => format!("is unavailable ({})", crate::util::truncate(&format!("{e:#}"), 160)),
    };
    match wikipedia_search(http, query).await {
        Ok(hits) if !hits.is_empty() => Ok(format!(
            "(Web search {why}. These are Wikipedia results instead. For live data such as prices, rates or \
             weather, use a free data source with web_fetch; see web_fetch's description.)\n\n{}",
            format_hits(hits)
        )),
        Ok(_) => Ok(format!(
            "No results: web search {why} and Wikipedia found nothing. For live data, use a free data source \
             with web_fetch (see web_fetch's description)."
        )),
        Err(w) => match ddg {
            Ok(text) => Ok(text),
            Err(e) => Err(anyhow!("{e:#} Wikipedia search failed too ({w})."))
        },
    }
}

/// Wikipedia's free search API (no key). Wikimedia asks API clients to name themselves.
async fn wikipedia_search(http: &reqwest::Client, query: &str) -> anyhow::Result<Vec<Hit>> {
    let body: Value = http
        .get(format!(
            "https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch={}&format=json&srlimit=8",
            urlencoding::encode(query)
        ))
        .header("User-Agent", "AlienLink/1.0 (desktop app for local AI agents)")
        .timeout(Duration::from_secs(15))
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    Ok(wikipedia_hits(&body))
}

fn wikipedia_hits(body: &Value) -> Vec<Hit> {
    body.pointer("/query/search")
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|r| {
                    let title = r.get("title")?.as_str()?.to_string();
                    let url = format!("https://en.wikipedia.org/wiki/{}", urlencoding::encode(&title.replace(' ', "_")));
                    let snippet = r.get("snippet").and_then(|s| s.as_str()).unwrap_or("").to_string();
                    Some(Hit { title, url, snippet })
                })
                .collect()
        })
        .unwrap_or_default()
}

async fn duckduckgo(http: &reqwest::Client, query: &str) -> anyhow::Result<String> {
    static LINK: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r#"(?s)class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>"#).unwrap());
    static SNIP: LazyLock<Regex> = LazyLock::new(|| Regex::new(r#"(?s)class="result__snippet"[^>]*>(.*?)</a>"#).unwrap());
    // Respect a refusal: don't keep hitting the service while it's blocking us.
    if let Some(at) = *SEARCH_REFUSED_AT.lock().unwrap() {
        let since = at.elapsed();
        if since < SEARCH_PAUSE {
            bail!(search_paused_message(None, SEARCH_PAUSE - since));
        }
    }
    let resp = match http
        .get(format!("https://html.duckduckgo.com/html/?q={}", urlencoding::encode(query)))
        .header("User-Agent", "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AlienLink")
        .timeout(Duration::from_secs(10))
        .send()
        .await
    {
        Ok(resp) => resp,
        Err(e) => {
            // Unreachable or not answering (it can silently drop apps it blocks): don't wait on it
            // again for every search.
            if e.is_timeout() || e.is_connect() {
                *SEARCH_REFUSED_AT.lock().unwrap() = Some(std::time::Instant::now());
            }
            return Err(e.into());
        }
    };
    let status = resp.status();
    if status == reqwest::StatusCode::FORBIDDEN || status == reqwest::StatusCode::TOO_MANY_REQUESTS {
        *SEARCH_REFUSED_AT.lock().unwrap() = Some(std::time::Instant::now());
        bail!(search_paused_message(Some(status), SEARCH_PAUSE));
    }
    let html = resp.error_for_status()?.text().await?;
    let snippets: Vec<String> = SNIP.captures_iter(&html).map(|c| strip_tags(&c[1])).collect();
    let mut out = Vec::new();
    for (i, c) in LINK.captures_iter(&html).take(8).enumerate() {
        let mut url = c[1].replace("&amp;", "&");
        if let Some(pos) = url.find("uddg=") {
            let enc = url[pos + 5..].split('&').next().unwrap_or("");
            url = urlencoding::decode(enc).map(|s| s.into_owned()).unwrap_or(url.clone());
        }
        out.push(format!("{}. {}\n   {}\n   {}", i + 1, strip_tags(&c[2]), url, snippets.get(i).cloned().unwrap_or_default()));
    }
    Ok(if out.is_empty() { "No results (the search service may be rate-limiting).".into() } else { out.join("\n\n") })
}

async fn web_fetch(http: &reqwest::Client, url: &str) -> anyhow::Result<String> {
    if !(url.starts_with("http://") || url.starts_with("https://")) {
        bail!("only http(s) URLs can be fetched");
    }
    let resp = http
        .get(url)
        .header("User-Agent", "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AlienLink")
        .timeout(Duration::from_secs(30))
        .send()
        .await?;
    let status = resp.status();
    let ctype = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let bytes = resp.bytes().await?;
    let text = if ctype.contains("html") {
        html2text::config::plain().string_from_read(&bytes[..], 100).unwrap_or_else(|_| String::from_utf8_lossy(&bytes).to_string())
    } else {
        String::from_utf8_lossy(&bytes).to_string()
    };
    Ok(truncate(&format!("HTTP {status}\n\n{text}"), MAX_OUTPUT))
}

#[cfg(test)]
mod location_tests {
    use super::*;

    #[test]
    fn location_is_in_the_web_tools_and_read_only() {
        let names: Vec<String> = definitions(&["web".to_string()], false)
            .iter()
            .filter_map(|t| t.pointer("/function/name").and_then(Value::as_str).map(String::from))
            .collect();
        assert_eq!(names, ["web_search", "web_fetch", "get_location"]);
        assert!(is_read_only("get_location"));
        assert!(!needs_approval("get_location", "default"));
    }
}

#[cfg(test)]
mod plan_tests {
    use super::*;

    #[test]
    fn reads_plans_as_small_models_send_them() {
        let steps = parse_plan(&json!({ "steps": [
            { "step": "Read the code", "status": "completed" },
            { "content": "Fix the bug", "status": "In Progress" },
            "Run the tests",
        ]}))
        .unwrap();
        assert_eq!(
            steps,
            vec![
                PlanStep { step: "Read the code".into(), status: "done" },
                PlanStep { step: "Fix the bug".into(), status: "in_progress" },
                PlanStep { step: "Run the tests".into(), status: "pending" },
            ]
        );
        assert_eq!(plan_summary(&steps), "Plan updated: 1 of 3 done. Now: Fix the bug.");
    }

    #[test]
    fn explains_a_plan_it_cannot_read() {
        let err = |v: Value| parse_plan(&v).unwrap_err().to_string();
        assert!(err(json!({})).contains("missing `steps`"));
        assert!(err(json!({ "steps": [] })).contains("empty"));
        assert!(err(json!({ "steps": [{ "step": " ", "status": "pending" }] })).contains("step 1 has no text"));
        assert!(err(json!({ "steps": [{ "step": "a", "status": "maybe" }] })).contains("use pending, in_progress or done"));
        let many: Vec<Value> = (0..13).map(|i| json!({ "step": format!("s{i}"), "status": "pending" })).collect();
        assert!(err(json!({ "steps": many })).contains("too many"));
    }

    #[test]
    fn nudges_the_agent_to_keep_the_plan_right() {
        let s = |status: &'static str| PlanStep { step: "x".into(), status };
        assert!(plan_summary(&[s("done"), s("done")]).contains("give your final answer"));
        assert!(plan_summary(&[s("done"), s("pending")]).contains("No step is in_progress"));
        assert!(plan_summary(&[s("in_progress"), s("in_progress")]).contains("only one step"));
    }
}

#[cfg(test)]
mod search_tests {
    use super::*;

    #[test]
    fn reads_results_from_each_search_service() {
        let brave = json!({ "web": { "results": [
            { "title": "The <strong>Rust</strong> Language", "url": "https://www.rust-lang.org/", "description": "A <strong>fast</strong> language" }
        ]}});
        let text = format_hits(json_hits(brave.pointer("/web/results"), "description"));
        assert!(text.starts_with("1. The Rust Language\n   https://www.rust-lang.org/\n   A fast language"), "{text}");

        // Tavily and SearXNG both use results[] with title, url, content; items missing a URL are skipped.
        let tavily = json!({ "results": [
            { "title": "Rust", "url": "https://a.example", "content": "one" },
            { "title": "no url" },
            { "title": "Docs", "url": "https://b.example" }
        ]});
        let hits = json_hits(tavily.get("results"), "content");
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[1].snippet, "");
        assert_eq!(format_hits(Vec::new()), "No results.");

        // Serper (Google results) uses organic[] with title, link, snippet.
        let serper = json!({ "organic": [{ "title": "Unity Software Inc. (U)", "link": "https://g.example/u", "snippet": "NYSE: U" }] });
        let hits = json_hits(serper.get("organic"), "snippet");
        assert_eq!((hits[0].url.as_str(), hits[0].snippet.as_str()), ("https://g.example/u", "NYSE: U"));
    }

    #[test]
    fn reads_wikipedia_results_and_lists_free_sources() {
        let body = json!({ "query": { "search": [
            { "title": "Unity Technologies", "snippet": "<span class=\"searchmatch\">Unity</span> Software Inc." }
        ]}});
        let hits = wikipedia_hits(&body);
        assert_eq!(hits[0].url, "https://en.wikipedia.org/wiki/Unity_Technologies");
        assert!(format_hits(hits).contains("Unity Software Inc."));
        assert!(FETCH_DESCRIPTION.contains("query1.finance.yahoo.com/v8/finance/chart/SYMBOL"));
        assert!(FETCH_DESCRIPTION.contains("regularMarketPrice"));
    }

    #[test]
    fn notes_only_keep_sources_that_returned_data() {
        use crate::store::{Conversation, Message, ToolCall};
        let fetch = |id: &str, url: &str| Message {
            role: "assistant".into(),
            tool_calls: vec![ToolCall { id: id.into(), name: "web_fetch".into(), arguments: json!({ "url": url }).to_string(), ..Default::default() }],
            ..Default::default()
        };
        let result = |id: &str, status: &str, text: &str| Message {
            role: "tool".into(),
            tool_call_id: Some(id.into()),
            tool_status: Some(status.into()),
            content: text.into(),
            ..Default::default()
        };
        let conv = Conversation {
            messages: vec![
                fetch("1", "https://query1.finance.yahoo.com/v8/finance/chart/U?range=1d&interval=1d"),
                result("1", "ok", "HTTP 200 OK\n\n{\"chart\":{}}"),
                fetch("2", "https://options-api.com/v2/quotes?symbol=U"),
                result("2", "error", "Error: error sending request"),
            ],
            ..Default::default()
        };
        // The working source, even with another query string, is fine.
        let good = "- URL: https://query1.finance.yahoo.com/v8/finance/chart/U?range=5d&interval=1h\n- Price: meta.regularMarketPrice";
        assert!(unverified_sources(good, &conv).is_empty());
        // A source that never returned data (or was never fetched) is refused...
        let bad = "Data sources:\n- https://options-api.com/v2/quotes?symbol=U\n- https://made-up.example/api";
        assert_eq!(unverified_sources(bad, &conv), vec!["https://options-api.com/v2/quotes?symbol=U", "https://made-up.example/api"]);
        // ...unless the line records it as failed.
        assert!(unverified_sources("Tried https://options-api.com/v2/quotes: unreachable", &conv).is_empty());
    }

    #[test]
    fn says_plainly_that_search_is_paused() {
        let m = search_paused_message(Some(reqwest::StatusCode::FORBIDDEN), SEARCH_PAUSE);
        assert!(m.contains("403") && m.contains("about 5 min") && m.contains("web_fetch"), "{m}");
    }
}
