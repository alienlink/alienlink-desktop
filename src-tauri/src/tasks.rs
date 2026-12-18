//! Background tasks: long-running shell commands an agent starts and keeps working beside
//! (dev servers, builds, watchers). Output is kept in memory so the agent and the UI can read it.

use std::collections::HashMap;
use std::path::Path;
use std::process::Stdio;
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::{Context, anyhow, bail};
use serde::Serialize;
use tauri::{AppHandle, Emitter};
use tokio::io::AsyncReadExt;
use tokio_util::sync::CancellationToken;

use crate::util::now_ms;

/// Output kept per task; older output is dropped from the front.
const MAX_OUTPUT: usize = 200_000;

#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct TaskInfo {
    pub id: String,
    pub conversation_id: String,
    pub command: String,
    pub started_at: i64,
    pub ended_at: Option<i64>,
    /// "running" | "done" | "failed" | "stopped"
    pub status: String,
    pub exit_code: Option<i32>,
    pub output_bytes: usize,
}

struct Entry {
    info: TaskInfo,
    output: String,
    cancel: CancellationToken,
}

#[derive(Default)]
pub struct Tasks {
    entries: Arc<Mutex<HashMap<String, Entry>>>,
    app: OnceLock<AppHandle>,
}

impl Tasks {
    pub fn set_app(&self, app: AppHandle) {
        let _ = self.app.set(app);
    }

    fn emit(entries: &Mutex<HashMap<String, Entry>>, app: Option<&AppHandle>, id: &str) {
        let info = entries.lock().unwrap().get(id).map(|e| e.info.clone());
        if let (Some(app), Some(info)) = (app, info) {
            let _ = app.emit("task-update", info);
        }
    }

    /// Starts `command` in the shell and returns its task id right away.
    pub fn spawn(&self, conversation_id: &str, command: &str, cwd: Option<&Path>) -> anyhow::Result<String> {
        let mut cmd = if cfg!(windows) {
            let mut c = tokio::process::Command::new("powershell.exe");
            c.args(["-NoProfile", "-NonInteractive", "-Command", command]);
            c
        } else {
            let mut c = tokio::process::Command::new("sh");
            c.args(["-c", command]);
            c
        };
        if let Some(dir) = cwd {
            cmd.current_dir(dir);
        }
        crate::util::python_utf8(&mut cmd);
        cmd.env("PATH", crate::util::augmented_path())
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        crate::util::hide_window(&mut cmd);
        crate::util::own_process_group(&mut cmd);
        let mut child = cmd.spawn().context("couldn't start the shell")?;
        // Held by the waiter below until the task ends.
        let tie = crate::util::tie_to_app(&child);
        let pid = child.id();

        let id = uuid::Uuid::new_v4().simple().to_string()[..8].to_string();
        let cancel = CancellationToken::new();
        self.entries.lock().unwrap().insert(
            id.clone(),
            Entry {
                info: TaskInfo {
                    id: id.clone(),
                    conversation_id: conversation_id.into(),
                    command: command.into(),
                    started_at: now_ms(),
                    ended_at: None,
                    status: "running".into(),
                    exit_code: None,
                    output_bytes: 0,
                },
                output: String::new(),
                cancel: cancel.clone(),
            },
        );
        let app = self.app.get().cloned();
        Self::emit(&self.entries, app.as_ref(), &id);

        // Readers: append raw chunks (servers often print without trailing newlines).
        let mut readers = Vec::new();
        let pipes: [Option<Box<dyn tokio::io::AsyncRead + Unpin + Send>>; 2] = [
            child.stdout.take().map(|p| Box::new(p) as _),
            child.stderr.take().map(|p| Box::new(p) as _),
        ];
        for mut pipe in pipes.into_iter().flatten() {
            let entries = self.entries.clone();
            let id = id.clone();
            readers.push(tokio::spawn(async move {
                let mut buf = vec![0u8; 8192];
                while let Ok(n) = pipe.read(&mut buf).await {
                    if n == 0 {
                        break;
                    }
                    let text = String::from_utf8_lossy(&buf[..n]).to_string();
                    let mut map = entries.lock().unwrap();
                    if let Some(e) = map.get_mut(&id) {
                        e.output.push_str(&text);
                        if e.output.len() > MAX_OUTPUT {
                            let mut cut = e.output.len() - MAX_OUTPUT;
                            while !e.output.is_char_boundary(cut) {
                                cut += 1;
                            }
                            e.output.drain(..cut);
                        }
                        e.info.output_bytes = e.output.len();
                    }
                }
            }));
        }

        // Waiter: record how the task ended.
        let entries = self.entries.clone();
        let task_id = id.clone();
        tokio::spawn(async move {
            let status = tokio::select! {
                s = child.wait() => s.ok(),
                _ = cancel.cancelled() => {
                    let _ = child.start_kill();
                    // The shell alone isn't enough: `npm run dev` and the like leave their server running.
                    crate::util::end_process_group(pid);
                    let _ = child.wait().await;
                    None
                }
            };
            drop(tie);
            for r in readers {
                let _ = r.await;
            }
            {
                let mut map = entries.lock().unwrap();
                if let Some(e) = map.get_mut(&task_id) {
                    e.info.ended_at = Some(now_ms());
                    e.info.exit_code = status.and_then(|s| s.code());
                    e.info.status = match status {
                        None => "stopped",
                        Some(s) if s.success() => "done",
                        Some(_) => "failed",
                    }
                    .into();
                }
            }
            Self::emit(&entries, app.as_ref(), &task_id);
        });
        Ok(id)
    }

    pub fn list(&self, conversation_id: Option<&str>) -> Vec<TaskInfo> {
        let mut out: Vec<TaskInfo> = self
            .entries
            .lock()
            .unwrap()
            .values()
            .filter(|e| conversation_id.is_none_or(|c| e.info.conversation_id == c))
            .map(|e| e.info.clone())
            .collect();
        out.sort_by(|a, b| b.started_at.cmp(&a.started_at));
        out
    }

    pub fn info(&self, id: &str) -> Option<TaskInfo> {
        self.entries.lock().unwrap().get(id).map(|e| e.info.clone())
    }

    /// The last `max_chars` characters of a task's output.
    pub fn output(&self, id: &str, max_chars: usize) -> anyhow::Result<String> {
        let map = self.entries.lock().unwrap();
        let e = map.get(id).ok_or_else(|| anyhow!("no background task `{id}`"))?;
        let out = &e.output;
        if out.len() <= max_chars {
            return Ok(out.clone());
        }
        let mut start = out.len() - max_chars;
        while !out.is_char_boundary(start) {
            start += 1;
        }
        Ok(format!("[... earlier output omitted]\n{}", &out[start..]))
    }

    pub fn stop(&self, id: &str) -> anyhow::Result<()> {
        let map = self.entries.lock().unwrap();
        let e = map.get(id).ok_or_else(|| anyhow!("no background task `{id}`"))?;
        if e.info.status != "running" {
            bail!("task `{id}` already ended ({})", e.info.status);
        }
        e.cancel.cancel();
        Ok(())
    }

    /// Stops every task of a conversation (used when the chat is deleted).
    pub fn stop_conversation(&self, conversation_id: &str) {
        for e in self.entries.lock().unwrap().values() {
            if e.info.conversation_id == conversation_id && e.info.status == "running" {
                e.cancel.cancel();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    async fn wait_for_end(t: &Tasks, id: &str) -> TaskInfo {
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            let info = t.info(id).unwrap();
            if info.status != "running" || Instant::now() > deadline {
                return info;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }

    #[tokio::test]
    async fn captures_output_and_exit() {
        let t = Tasks::default();
        let id = t.spawn("chat1", "echo hello-from-task", None).unwrap();
        let info = wait_for_end(&t, &id).await;
        assert_eq!(info.status, "done");
        assert_eq!(info.exit_code, Some(0));
        assert!(t.output(&id, 1000).unwrap().contains("hello-from-task"));
        assert_eq!(t.list(Some("chat1")).len(), 1);
        assert!(t.list(Some("other")).is_empty());
    }

    #[tokio::test]
    async fn failing_command_is_marked_failed() {
        let t = Tasks::default();
        let id = t.spawn("chat1", "exit 3", None).unwrap();
        let info = wait_for_end(&t, &id).await;
        assert_eq!(info.status, "failed");
        assert_eq!(info.exit_code, Some(3));
    }

    #[tokio::test]
    async fn stop_ends_a_long_task() {
        let t = Tasks::default();
        let cmd = if cfg!(windows) { "Start-Sleep -Seconds 60" } else { "sleep 60" };
        let id = t.spawn("chat1", cmd, None).unwrap();
        tokio::time::sleep(Duration::from_millis(500)).await;
        t.stop(&id).unwrap();
        let info = wait_for_end(&t, &id).await;
        assert_eq!(info.status, "stopped");
        assert!(t.stop(&id).is_err(), "stopping twice should report it already ended");
    }
}
