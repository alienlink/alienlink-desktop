//! Repeating tasks: an agent that runs a round of its task every N seconds, saves each round's
//! result (in the conversation and a Markdown file), and keeps going until the user stops it,
//! the agent calls `task_complete`, or three rounds in a row fail.
//!
//! Between rounds the run is "idle" with the time of the next round. Messages the user sends
//! meanwhile wait in the inbox and reach the agent at the start of the next round. Active
//! schedules are saved on the conversation and resume when AlienLink starts.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use tauri::AppHandle;
use tokio::sync::Notify;
use tokio_util::sync::CancellationToken;

use crate::state::AppState;
use crate::store::{self, RoundResult};
use crate::util::now_ms;

/// Shortest allowed interval between rounds.
pub const MIN_INTERVAL_SECS: u64 = 5;
const MAX_FAILURES_IN_A_ROW: u32 = 3;

struct Handle {
    stop: CancellationToken,
    wake: Arc<Notify>,
}

#[derive(Default)]
pub struct Loops {
    map: Mutex<HashMap<String, Handle>>,
    /// Conversations whose agent called `task_complete` during the current round.
    completed: Mutex<HashSet<String>>,
    /// Mac: `caffeinate` keeping the Mac from idle sleep while repeating tasks run.
    awake: Mutex<Option<std::process::Child>>,
}

impl Loops {
    /// Mac: while any repeating task runs, keep the Mac from going to sleep when idle (it would
    /// stop every task). Uses Apple's `caffeinate -i`, tied to AlienLink's process with `-w`, so
    /// it ends with the app. Closing the lid or choosing Sleep still sleeps the Mac.
    fn update_keep_awake(&self) {
        if !cfg!(target_os = "macos") {
            return;
        }
        let wanted = !self.map.lock().unwrap().is_empty();
        let mut awake = self.awake.lock().unwrap();
        if wanted && awake.is_none() {
            *awake = std::process::Command::new("/usr/bin/caffeinate")
                .args(["-i", "-w", &std::process::id().to_string()])
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .spawn()
                .ok();
        } else if !wanted {
            if let Some(mut child) = awake.take() {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }
}

impl Loops {
    pub fn is_running(&self, conversation_id: &str) -> bool {
        self.map.lock().unwrap().contains_key(conversation_id)
    }

    /// Ends the loop after the current round (or right away while idle).
    pub fn stop(&self, conversation_id: &str) {
        if let Some(h) = self.map.lock().unwrap().get(conversation_id) {
            h.stop.cancel();
        }
    }

    /// Starts the next round now instead of waiting.
    pub fn run_now(&self, conversation_id: &str) {
        if let Some(h) = self.map.lock().unwrap().get(conversation_id) {
            h.wake.notify_one();
        }
    }

    pub fn mark_complete(&self, conversation_id: &str) {
        self.completed.lock().unwrap().insert(conversation_id.to_string());
    }

    fn take_complete(&self, conversation_id: &str) -> bool {
        self.completed.lock().unwrap().remove(conversation_id)
    }
}

/// Where a task's results are appended: `agent-results.md` in the workspace, or a file per
/// chat in the app's data folder when there's no workspace.
pub fn results_file(root: &std::path::Path, conversation_id: &str, workspace: Option<&str>) -> PathBuf {
    match workspace.map(PathBuf::from).filter(|w| w.is_dir()) {
        Some(ws) => ws.join("agent-results.md"),
        None => root.join("results").join(format!("{conversation_id}.md")),
    }
}

/// How long to wait after a round that took `took`, so rounds start every `interval`: the
/// rest of the interval, or nothing when the round took the whole interval or longer.
pub fn next_wait(interval: Duration, took: Duration) -> Duration {
    interval.saturating_sub(took)
}

/// The message that starts every round after the first.
pub fn round_prompt(round: u32) -> String {
    format!("Round {round}: {ROUND_PROMPT_TAIL}")
}
const ROUND_PROMPT_TAIL: &str = "do the task again now and report this round's result.";

/// Whether `text` is a round message written by [`round_prompt`] (not one from the user).
pub fn is_round_prompt(text: &str) -> bool {
    text.starts_with("Round ") && text.trim_end().ends_with(ROUND_PROMPT_TAIL)
}

/// Starts (or resumes) the round loop of a conversation whose schedule is active. `first` is
/// the task for round 1; None resumes with a normal round message.
pub fn start(state: Arc<AppState>, app: AppHandle, conversation_id: String, first: Option<String>) {
    let stop = CancellationToken::new();
    let wake = Arc::new(Notify::new());
    {
        let mut map = state.loops.map.lock().unwrap();
        if map.contains_key(&conversation_id) {
            return;
        }
        map.insert(conversation_id.clone(), Handle { stop: stop.clone(), wake: wake.clone() });
    }
    state.loops.update_keep_awake();
    tauri::async_runtime::spawn(async move {
        run_loop(&state, &app, &conversation_id, first, &stop, &wake).await;
        state.loops.map.lock().unwrap().remove(&conversation_id);
        state.loops.update_keep_awake();
    });
}

async fn run_loop(
    state: &Arc<AppState>,
    app: &AppHandle,
    conversation_id: &str,
    mut first: Option<String>,
    stop: &CancellationToken,
    wake: &Notify,
) {
    let dir = state.conversations_dir();
    let mut failures = 0;
    loop {
        if stop.is_cancelled() {
            return end(state, conversation_id, "stopped");
        }
        let Ok(mut conv) = store::load_conversation(&dir, conversation_id) else { return };
        let Some(mut sched) = conv.schedule.clone().filter(|s| s.active) else { return };
        let round = sched.rounds + 1;
        sched.rounds = round;
        if sched.started_at == 0 {
            sched.started_at = now_ms(); // a task from before start times were kept
        }
        conv.schedule = Some(sched.clone());
        let _ = store::save_conversation(&dir, &conv);

        let text = first.take().unwrap_or_else(|| round_prompt(round));
        let round_started = std::time::Instant::now();
        // A round always runs to the end (thinking, tool calls, result) before the next starts.
        let result = crate::agent::run_turn(state.clone(), app.clone(), conversation_id.to_string(), text, Vec::new(), Vec::new()).await;
        let took = round_started.elapsed();
        add_time(state, conversation_id, took, Duration::ZERO);

        let stopped = stop.is_cancelled() || state.runs.get(conversation_id).is_some_and(|r| r.status == "stopped");
        if stopped {
            return end(state, conversation_id, "stopped");
        }
        let completed = state.loops.take_complete(conversation_id);
        let (text, failed) = match &result {
            Ok(()) => {
                let reply = store::load_conversation(&dir, conversation_id).ok().and_then(|c| crate::agent::last_reply(&c));
                (reply.unwrap_or_else(|| "(The agent gave no result this round.)".into()), false)
            }
            Err(e) => (format!("{e:#}"), true),
        };
        record(state, conversation_id, round, &text, failed);

        failures = if failed { failures + 1 } else { 0 };
        if failures >= MAX_FAILURES_IN_A_ROW {
            return end(state, conversation_id, "failed");
        }
        if completed {
            return end(state, conversation_id, "done");
        }

        // Rounds start every `interval`, counted from the start of the previous round. A round
        // that took longer than that is followed right away (back to back), never overlapped.
        let interval = Duration::from_secs(sched.interval_secs.max(MIN_INTERVAL_SECS));
        let wait = next_wait(interval, took);
        let took_ms = took.as_millis() as u64;
        state.runs.update(conversation_id, |r| {
            r.rounds = round;
            r.round_ms = Some(took_ms);
            r.behind = wait.is_zero();
        });
        if wait.is_zero() {
            if stop.is_cancelled() {
                return end(state, conversation_id, "stopped");
            }
            continue;
        }
        let next_at = now_ms() + wait.as_millis() as i64;
        state.runs.update(conversation_id, |r| {
            r.status = "idle".into();
            r.activity = "Idle until the next round".into();
            r.next_at = Some(next_at);
            r.idle_since = Some(now_ms());
        });
        let idle_started = std::time::Instant::now();
        let stopped = tokio::select! {
            _ = stop.cancelled() => true,
            _ = wake.notified() => false,
            _ = tokio::time::sleep(wait) => false,
        };
        add_time(state, conversation_id, Duration::ZERO, idle_started.elapsed());
        state.runs.update(conversation_id, |r| {
            r.next_at = None;
            r.idle_since = None;
        });
        if stopped {
            return end(state, conversation_id, "stopped");
        }
    }
}

/// Adds to a task's total working and idle time, kept with its schedule so they survive restarts.
fn add_time(state: &AppState, conversation_id: &str, busy: Duration, idle: Duration) {
    let (busy, idle) = (busy.as_millis() as u64, idle.as_millis() as u64);
    let dir = state.conversations_dir();
    if let Ok(mut conv) = store::load_conversation(&dir, conversation_id) {
        if let Some(s) = conv.schedule.as_mut() {
            s.busy_ms += busy;
            s.idle_ms += idle;
            let _ = store::save_conversation(&dir, &conv);
        }
    }
    state.runs.update(conversation_id, |r| {
        r.busy_ms += busy;
        r.idle_ms += idle;
    });
}

/// Saves a round's result in the conversation and appends it to the results file.
fn record(state: &AppState, conversation_id: &str, round: u32, text: &str, failed: bool) {
    let dir = state.conversations_dir();
    let Ok(mut conv) = store::load_conversation(&dir, conversation_id) else { return };
    let at = now_ms();
    conv.results.push(RoundResult { round, at, text: text.to_string(), failed });
    if conv.results.len() > store::MAX_RESULTS {
        let extra = conv.results.len() - store::MAX_RESULTS;
        conv.results.drain(..extra);
    }
    let file = conv.schedule.as_ref().and_then(|s| s.results_file.clone());
    let _ = store::save_conversation(&dir, &conv);

    if let Some(file) = &file {
        let path = PathBuf::from(file);
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let when = chrono::Local::now().format("%Y-%m-%d %H:%M:%S");
        let title = if conv.title.is_empty() { "Agent task".to_string() } else { conv.title.clone() };
        let header = if path.exists() { String::new() } else { format!("# Results: {title}\n\n") };
        let mark = if failed { " (failed)" } else { "" };
        let entry = format!("{header}## Round {round}{mark} · {when}\n\n{}\n\n", text.trim());
        use std::io::Write;
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&path) {
            let _ = f.write_all(entry.as_bytes());
        }
    }
    let short = crate::runs::summarize(text);
    state.runs.update(conversation_id, |r| {
        r.rounds = round;
        r.last_result = short;
        r.results_file = file.clone();
    });
}

/// Marks the schedule ended and the run finished.
fn end(state: &AppState, conversation_id: &str, how: &str) {
    let dir = state.conversations_dir();
    if let Ok(mut conv) = store::load_conversation(&dir, conversation_id) {
        if let Some(s) = conv.schedule.as_mut() {
            s.active = false;
            s.ended = Some(how.to_string());
        }
        let _ = store::save_conversation(&dir, &conv);
    }
    state.runs.update(conversation_id, |r| {
        r.status = how.into();
        r.next_at = None;
        r.activity = match how {
            "done" => "Task complete".into(),
            "failed" => "Stopped after 3 failed rounds in a row".into(),
            _ => "Stopped".into(),
        };
        if r.ended_at.is_none() {
            r.ended_at = Some(now_ms());
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn results_go_to_the_workspace_or_the_app_folder() {
        let root = std::env::temp_dir();
        let ws = std::env::temp_dir().join(format!("alienlink-sched-{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&ws).unwrap();
        assert_eq!(results_file(&root, "c1", Some(&ws.to_string_lossy())), ws.join("agent-results.md"));
        assert_eq!(results_file(&root, "c1", None), root.join("results").join("c1.md"));
        // A workspace that no longer exists falls back to the app folder.
        assert_eq!(results_file(&root, "c1", Some("Z:/definitely/missing")), root.join("results").join("c1.md"));
        let _ = std::fs::remove_dir_all(ws);
        assert!(round_prompt(3).starts_with("Round 3:"));
        assert!(is_round_prompt(&round_prompt(12)));
        assert!(!is_round_prompt("Round 3 looked odd, check the logs"));
    }

    #[test]
    fn rounds_start_on_the_interval_or_back_to_back() {
        let s = Duration::from_secs;
        // A 2 s round every 5 s: wait the other 3 s.
        assert_eq!(next_wait(s(5), s(2)), s(3));
        // A 12 s round every 5 s: start the next one right away, no extra wait.
        assert_eq!(next_wait(s(5), s(12)), Duration::ZERO);
        assert_eq!(next_wait(s(5), s(5)), Duration::ZERO);
    }
}
