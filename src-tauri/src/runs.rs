//! Agent runs in progress and how recent ones ended, for the Agents control center.
//!
//! A run is one turn of the agent loop in a conversation: from the user's message until the
//! agent stops (it may take many steps and tool calls). The registry lives in the backend, so
//! runs keep going and stay visible when the window reloads or the chat isn't open. Every change
//! is broadcast to all windows as a `run-update` event.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use serde::Serialize;
use serde_json::Value;
use tauri::{AppHandle, Emitter};

use crate::store::RunRecord;
use crate::util::now_ms;

#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct RunApproval {
    pub call_id: String,
    pub name: String,
    pub arguments: String,
}

#[derive(Serialize, Clone, Debug, Default)]
#[serde(rename_all = "camelCase")]
pub struct RunInfo {
    pub conversation_id: String,
    pub agent_id: String,
    pub agent_name: String,
    pub title: String,
    pub workspace: Option<String>,
    /// "running" | "waiting" (for the user's approval) | "idle" (a repeating task between
    /// rounds) | "done" | "stopped" | "failed"
    pub status: String,
    /// What the agent is doing now, e.g. "Editing src/main.rs".
    pub activity: String,
    pub started_at: i64,
    pub ended_at: Option<i64>,
    pub steps: u32,
    pub tool_calls: u32,
    pub files_changed: u32,
    /// Tool calls waiting for the user's Allow/Deny.
    pub approvals: Vec<RunApproval>,
    /// Messages the user sent during the run that the agent hasn't picked up yet.
    pub queued: u32,
    /// The agent's final reply, shortened (when the run ended).
    pub summary: Option<String>,
    pub error: Option<String>,
    /// Repeating tasks: seconds between rounds.
    pub interval_secs: Option<u64>,
    /// Repeating tasks: rounds run so far.
    pub rounds: u32,
    /// Repeating tasks: when the next round starts (while idle).
    pub next_at: Option<i64>,
    /// Repeating tasks: the latest round's result, shortened.
    pub last_result: Option<String>,
    pub results_file: Option<String>,
    /// Repeating tasks: how long the last round took, in ms.
    pub round_ms: Option<u64>,
    /// Repeating tasks: the last round took the whole interval or more, so rounds now run back
    /// to back.
    pub behind: bool,
    /// Repeating tasks: when the task was started (ms since the epoch).
    pub task_started_at: Option<i64>,
    /// Repeating tasks: total time spent running rounds so far (not counting the current one), in ms.
    pub busy_ms: u64,
    /// Repeating tasks: total time spent idle between rounds (not counting the current wait), in ms.
    pub idle_ms: u64,
    /// Repeating tasks: when the current wait between rounds began.
    pub idle_since: Option<i64>,
}

impl RunInfo {
    /// Working with the model right now (not a repeating task between rounds).
    pub fn is_working(&self) -> bool {
        matches!(self.status.as_str(), "running" | "waiting")
    }

    pub fn record(&self) -> RunRecord {
        RunRecord {
            status: self.status.clone(),
            started_at: self.started_at,
            ended_at: self.ended_at.unwrap_or_else(now_ms),
            steps: self.steps,
            tool_calls: self.tool_calls,
            files_changed: self.files_changed,
            summary: self.summary.clone(),
            error: self.error.clone(),
        }
    }
}

#[derive(Default)]
pub struct Runs {
    map: Mutex<HashMap<String, RunInfo>>,
    app: OnceLock<AppHandle>,
}

impl Runs {
    pub fn set_app(&self, app: AppHandle) {
        let _ = self.app.set(app);
    }

    fn emit(&self, info: &RunInfo) {
        if let Some(app) = self.app.get() {
            let _ = app.emit("run-update", info);
        }
    }

    /// Records a new run (replacing the conversation's previous one). A repeating task's
    /// schedule, round count and latest result carry over from round to round.
    pub fn start(&self, mut info: RunInfo) {
        let mut map = self.map.lock().unwrap();
        if let Some(prev) = map.get(&info.conversation_id).filter(|p| p.interval_secs.is_some()) {
            info.interval_secs = info.interval_secs.or(prev.interval_secs);
            info.rounds = info.rounds.max(prev.rounds);
            info.last_result = info.last_result.take().or_else(|| prev.last_result.clone());
            info.results_file = info.results_file.take().or_else(|| prev.results_file.clone());
            info.round_ms = info.round_ms.or(prev.round_ms);
            info.behind = prev.behind;
        }
        self.emit(&info);
        map.insert(info.conversation_id.clone(), info);
    }

    /// Changes a run and tells the windows. Nothing happens for an unknown conversation.
    /// Sets the chat's status line from outside the agent loop (a tool at work: "Drawing on this
    /// computer…"), for the windows showing it now and any reloaded later.
    pub fn status(&self, conversation_id: &str, message: &str) {
        self.set_activity(conversation_id, message);
        if let Some(app) = self.app.get() {
            let event = serde_json::json!({ "conversationId": conversation_id, "event": { "type": "status", "message": message } });
            let _ = app.emit("agent-event", event);
        }
    }

    pub fn update(&self, conversation_id: &str, f: impl FnOnce(&mut RunInfo)) {
        let snapshot = {
            let mut map = self.map.lock().unwrap();
            let Some(run) = map.get_mut(conversation_id) else { return };
            f(run);
            run.clone()
        };
        self.emit(&snapshot);
    }

    /// Sets what the agent is doing, telling the windows only when it changed (text streams
    /// would otherwise send an update per token).
    pub fn set_activity(&self, conversation_id: &str, activity: &str) {
        let changed = self.map.lock().unwrap().get(conversation_id).is_some_and(|r| r.activity != activity);
        if changed {
            self.update(conversation_id, |r| r.activity = activity.to_string());
        }
    }

    pub fn get(&self, conversation_id: &str) -> Option<RunInfo> {
        self.map.lock().unwrap().get(conversation_id).cloned()
    }

    /// Runs of this session, newest first.
    pub fn list(&self) -> Vec<RunInfo> {
        let mut out: Vec<RunInfo> = self.map.lock().unwrap().values().cloned().collect();
        out.sort_by(|a, b| b.started_at.cmp(&a.started_at));
        out
    }

    /// Whether a run other than `conversation_id`'s is working with the model right now.
    pub fn others_active(&self, conversation_id: &str) -> bool {
        self.map.lock().unwrap().values().any(|r| r.conversation_id != conversation_id && r.is_working())
    }

    pub fn forget(&self, conversation_id: &str) {
        self.map.lock().unwrap().remove(conversation_id);
    }
}

/// A short, human description of a tool call, e.g. "Editing src/main.rs".
pub fn describe_tool(name: &str, args: &Value) -> String {
    let s = |k: &str| args.get(k).and_then(Value::as_str).unwrap_or("").trim().to_string();
    let short = |t: String, n: usize| if t.chars().count() > n { format!("{}…", t.chars().take(n).collect::<String>()) } else { t };
    match name {
        "list_directory" => format!("Looking in {}", if s("path").is_empty() { "the workspace".into() } else { s("path") }),
        "read_file" => format!("Reading {}", s("path")),
        "write_file" => format!("Writing {}", s("path")),
        "edit_file" => format!("Editing {}", s("path")),
        "search_files" => format!("Searching files for “{}”", short(s("pattern"), 40)),
        "run_command" => format!("Running: {}", short(s("command"), 60)),
        "read_task_output" => "Checking a background task".into(),
        "stop_task" => "Stopping a background task".into(),
        "web_search" => format!("Searching the web: {}", short(s("query"), 50)),
        "web_fetch" => format!("Reading {}", short(s("url"), 60)),
        "generate_image" => "Creating a picture".into(),
        "list_apps" => "Listing developer apps".into(),
        "open_app" => format!("Opening {}", s("app")),
        "unreal" => format!("Unreal: {}", s("action").replace('_', " ")),
        "msbuild" => format!("Building {}", s("path")),
        // The step it's starting, so the Agents page says what it's working on.
        "update_plan" => match crate::tools::parse_plan(args).ok().and_then(|p| p.into_iter().find(|s| s.status == "in_progress")) {
            Some(now) => format!("Plan: {}", short(now.step, 60)),
            None => "Updating its plan".into(),
        },
        other => match other.strip_prefix("mcp__").and_then(|rest| rest.split_once("__")) {
            Some((server, tool)) => format!("Using {tool} ({server})"),
            None => format!("Using {other}"),
        },
    }
}

/// The final reply, shortened for the run summary.
pub fn summarize(reply: &str) -> Option<String> {
    let t = reply.trim();
    if t.is_empty() {
        return None;
    }
    const MAX: usize = 600;
    if t.chars().count() <= MAX {
        return Some(t.to_string());
    }
    Some(format!("{}…", t.chars().take(MAX).collect::<String>().trim_end()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn describes_tool_calls_in_plain_words() {
        assert_eq!(describe_tool("edit_file", &json!({ "path": "src/main.rs" })), "Editing src/main.rs");
        assert_eq!(describe_tool("list_directory", &json!({})), "Looking in the workspace");
        assert_eq!(describe_tool("mcp__blender__create_cube", &json!({})), "Using create_cube (blender)");
        let long = "x".repeat(100);
        assert!(describe_tool("run_command", &json!({ "command": long })).ends_with('…'));
    }

    #[test]
    fn tracks_runs_and_which_are_active() {
        let runs = Runs::default();
        runs.start(RunInfo { conversation_id: "a".into(), status: "running".into(), started_at: 1, ..Default::default() });
        runs.start(RunInfo { conversation_id: "b".into(), status: "done".into(), started_at: 2, ..Default::default() });
        assert!(runs.others_active("b"));
        assert!(!runs.others_active("a"));
        runs.update("a", |r| r.status = "waiting".into());
        assert!(runs.others_active("b"), "waiting for approval still counts as active");
        runs.update("a", |r| r.status = "idle".into());
        assert!(!runs.others_active("b"), "a repeating task between rounds doesn't hold the model");
        runs.update("a", |r| r.status = "waiting".into());

        // A repeating task's round count and latest result carry over to its next round.
        runs.update("a", |r| {
            r.interval_secs = Some(10);
            r.rounds = 4;
            r.last_result = Some("CPU 37%".into());
        });
        runs.start(RunInfo { conversation_id: "a".into(), status: "running".into(), started_at: 3, ..Default::default() });
        let a = runs.get("a").unwrap();
        assert_eq!((a.interval_secs, a.rounds, a.last_result.as_deref()), (Some(10), 4, Some("CPU 37%")));
        runs.set_activity("a", "Editing x");
        assert_eq!(runs.get("a").unwrap().activity, "Editing x");
        assert_eq!(runs.list().first().unwrap().conversation_id, "a", "newest first");
        assert_eq!(summarize("  "), None);
        assert!(summarize(&"y".repeat(700)).unwrap().chars().count() <= 601);
    }
}
