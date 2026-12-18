//! The agent loop: stream a completion from llama-server, run any tool calls
//! (asking the user first where needed), feed results back, repeat until the model stops.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, LazyLock};

use anyhow::{Context, anyhow, bail};
use futures_util::StreamExt;
use regex::Regex;
use serde::Serialize;
use serde_json::{Value, json};
use tauri::{AppHandle, Emitter};
use tokio::sync::oneshot;
use tokio_util::sync::CancellationToken;

use crate::runs::{RunApproval, RunInfo};
use crate::state::AppState;
use crate::store::{self, Agent, Conversation, Message, Stats, ToolCall};
use crate::util::now_ms;

#[derive(Serialize, Clone, Debug)]
#[serde(tag = "type", rename_all = "camelCase")]
pub enum AgentEvent {
    /// Status line such as "Loading model…".
    Status { message: String },
    /// The conversation on disk changed; the UI should reload it and clear streamed text.
    Sync,
    TextDelta { text: String },
    ReasoningDelta { text: String },
    #[serde(rename_all = "camelCase")]
    ToolApproval { call_id: String, name: String, arguments: String },
    /// Queued user messages were added to the conversation.
    Injected { count: usize },
    Done,
    Error { message: String },
    /// The run is over and the chat is idle (always the last event of a run).
    Finished,
}

#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
struct EventPayload<'a> {
    conversation_id: &'a str,
    event: &'a AgentEvent,
}

/// Where a run's events go: every window, as `agent-event` with the conversation id, so a run
/// can work in the background and any window (including one reloaded later) can follow it.
/// The run registry is kept up to date from the same events.
pub struct Events {
    app: AppHandle,
    state: Arc<AppState>,
    conv: String,
}

impl Events {
    pub fn send(&self, e: AgentEvent) -> tauri::Result<()> {
        let runs = &self.state.runs;
        match &e {
            AgentEvent::Status { message } if !message.is_empty() => runs.set_activity(&self.conv, message),
            AgentEvent::TextDelta { .. } => runs.set_activity(&self.conv, "Writing a reply"),
            AgentEvent::ReasoningDelta { .. } => runs.set_activity(&self.conv, "Thinking…"),
            AgentEvent::Injected { count } => {
                let n = *count as u32;
                runs.update(&self.conv, |r| r.queued = r.queued.saturating_sub(n));
            }
            _ => {}
        }
        self.app.emit("agent-event", EventPayload { conversation_id: &self.conv, event: &e })
    }
}

/// A user message: text plus any images and text files (already saved to the conversation's
/// attachments).
#[derive(Default, Clone, Debug)]
pub struct UserInput {
    pub text: String,
    pub images: Vec<store::ImageRef>,
    pub files: Vec<store::FileRef>,
}

impl UserInput {
    fn is_empty(&self) -> bool {
        self.text.trim().is_empty() && self.images.is_empty() && self.files.is_empty()
    }
    fn into_message(self) -> Message {
        Message {
            role: "user".into(),
            content: self.text,
            images: self.images,
            files: self.files,
            created_at: now_ms(),
            ..Default::default()
        }
    }
}

/// Runs the agent on a conversation until it stops. `text`, `images` and `files` are the user's
/// new message; leave them empty to let the agent continue from the conversation as it is
/// (after an edit or retry). Events go to every window (see [`Events`]), so callers can start
/// this in the background.
pub async fn run_turn(
    state: Arc<AppState>,
    app: AppHandle,
    conversation_id: String,
    text: String,
    images: Vec<store::ImageInput>,
    files: Vec<store::FileInput>,
) -> anyhow::Result<()> {
    let events = Events { app: app.clone(), state: state.clone(), conv: conversation_id.clone() };
    let fail = |e: anyhow::Error| {
        let _ = events.send(AgentEvent::Error { message: format!("{e:#}") });
        let _ = events.send(AgentEvent::Finished);
        Err(e)
    };
    let images = match store::save_images(&state.root, &conversation_id, &images) {
        Ok(i) => i,
        Err(e) => return fail(e.context("Couldn't attach the image")),
    };
    let files = match store::save_files(&state.root, &conversation_id, &files) {
        Ok(f) => f,
        Err(e) => return fail(e.context("Couldn't attach the file")),
    };
    let dir = state.conversations_dir();
    let conv = match store::load_conversation(&dir, &conversation_id) {
        Ok(c) => c,
        Err(e) => return fail(e),
    };
    let cancel = CancellationToken::new();
    {
        let mut turns = state.turns.lock().unwrap();
        if turns.contains_key(&conversation_id) {
            drop(turns);
            return fail(anyhow!("This chat is already running. Stop it first."));
        }
        turns.insert(conversation_id.clone(), cancel.clone());
    }
    let agent = store::find_agent(&state.agents_file(), &conv.agent_id);
    let title = if !conv.title.is_empty() {
        conv.title.clone()
    } else if text.trim().is_empty() {
        files.first().map(|f| f.name.clone()).unwrap_or_default()
    } else {
        text.trim().chars().take(60).collect()
    };
    state.runs.start(RunInfo {
        conversation_id: conversation_id.clone(),
        agent_id: agent.id.clone(),
        agent_name: agent.name.clone(),
        title,
        workspace: conv.workspace.clone(),
        status: "running".into(),
        activity: "Thinking…".into(),
        started_at: now_ms(),
        files_changed: files_changed(&conv),
        interval_secs: conv.schedule.as_ref().filter(|s| s.active).map(|s| s.interval_secs),
        rounds: conv.schedule.as_ref().map_or(0, |s| s.rounds),
        results_file: conv.schedule.as_ref().and_then(|s| s.results_file.clone()),
        task_started_at: conv.schedule.as_ref().filter(|s| s.active && s.started_at > 0).map(|s| s.started_at),
        busy_ms: conv.schedule.as_ref().map_or(0, |s| s.busy_ms),
        idle_ms: conv.schedule.as_ref().map_or(0, |s| s.idle_ms),
        ..Default::default()
    });
    let mut input = UserInput { text, images, files };
    let (result, leftover) = loop {
        let result = run_inner(&state, &app, &conversation_id, std::mem::take(&mut input), &events, &cancel).await;
        // Check the inbox and end the turn under the same lock, so a message sent at the very
        // last moment is either answered by another pass here or makes the UI start a new turn.
        let mut turns = state.turns.lock().unwrap();
        let pending = state.inbox.lock().unwrap().get(&conversation_id).is_some_and(|q| !q.is_empty());
        if pending && result.is_ok() && !cancel.is_cancelled() {
            continue;
        }
        turns.remove(&conversation_id);
        let leftover = state.inbox.lock().unwrap().remove(&conversation_id).unwrap_or_default();
        break (result, leftover);
    };
    if !leftover.is_empty() {
        // The turn was stopped or failed with messages still queued: keep them in the chat.
        if let Ok(mut conv) = store::load_conversation(&dir, &conversation_id) {
            let count = leftover.len();
            for q in leftover {
                conv.messages.push(q.into_message());
            }
            let _ = persist(&dir, &mut conv, &events);
            let _ = events.send(AgentEvent::Injected { count });
        }
    }
    let status = if cancel.is_cancelled() {
        "stopped"
    } else if result.is_err() {
        "failed"
    } else {
        "done"
    };
    finish_run(&state, &conversation_id, status, result.as_ref().err().map(|e| format!("{e:#}")));
    match &result {
        Ok(()) => {
            let _ = events.send(AgentEvent::Done);
        }
        Err(e) => {
            let _ = events.send(AgentEvent::Error { message: format!("{e:#}") });
        }
    }
    let _ = events.send(AgentEvent::Sync);
    let _ = events.send(AgentEvent::Finished);
    result
}

/// The agent's last non-empty reply since the user's last message.
pub fn last_reply(conv: &Conversation) -> Option<String> {
    conv.messages
        .iter()
        .rev()
        .take_while(|m| m.role != "user")
        .find(|m| m.role == "assistant" && !m.content.trim().is_empty())
        .map(|m| m.content.trim().to_string())
}

/// Distinct files the agent created or edited in this chat that haven't been reverted.
fn files_changed(conv: &Conversation) -> u32 {
    let paths: std::collections::HashSet<&str> = conv.changes.iter().filter(|c| !c.reverted).map(|c| c.path.as_str()).collect();
    paths.len() as u32
}

/// Marks the run ended, with the agent's final reply as its summary, and keeps that record on
/// the conversation so the control center can show it after a restart.
fn finish_run(state: &AppState, conversation_id: &str, status: &str, error: Option<String>) {
    // Never keep a key in a run's record.
    let error = error.map(|e| crate::cloud::hide_keys(&e));
    let dir = state.conversations_dir();
    let mut conv = store::load_conversation(&dir, conversation_id).ok();
    let summary = conv.as_ref().and_then(last_reply).and_then(|r| crate::runs::summarize(&r));
    let files = conv.as_ref().map(files_changed).unwrap_or(0);
    state.runs.update(conversation_id, |r| {
        r.status = status.into();
        r.activity = match status {
            "done" => "Finished".into(),
            "stopped" => "Stopped".into(),
            _ => "Failed".into(),
        };
        r.ended_at = Some(now_ms());
        r.summary = summary;
        r.error = error;
        r.files_changed = files;
        r.approvals.clear();
        r.queued = 0;
        if let Some(c) = conv.as_ref().filter(|c| !c.title.is_empty()) {
            r.title = c.title.clone();
        }
    });
    if let (Some(c), Some(run)) = (conv.as_mut(), state.runs.get(conversation_id)) {
        c.last_run = Some(run.record());
        let _ = store::save_conversation(&dir, c);
    }
}

/// Waits while another agent is working with a different model, instead of swapping the
/// model out from under it (there's one llama-server, so loading a model stops the other).
async fn wait_for_model(state: &AppState, conversation_id: &str, wanted: &Option<String>, events: &Events, cancel: &CancellationToken) {
    loop {
        let loaded = state.engine.loaded_model();
        let conflict = match (wanted, &loaded) {
            (Some(w), Some(l)) => w != l && state.engine.base_url().is_some(),
            _ => false,
        };
        if !conflict || !state.runs.others_active(conversation_id) || cancel.is_cancelled() {
            return;
        }
        let name = loaded.as_deref().and_then(|l| l.rsplit('/').next()).unwrap_or("its model").trim_end_matches(".gguf").to_string();
        let _ = events.send(AgentEvent::Status { message: format!("Waiting: another agent is using {name}…") });
        tokio::time::sleep(std::time::Duration::from_millis(1000)).await;
    }
}

/// Queues a message for the running turn. Returns false when no turn is running (the caller
/// should start one).
pub fn queue_message(
    state: &AppState,
    conversation_id: &str,
    text: String,
    images: &[store::ImageInput],
    files: &[store::FileInput],
) -> anyhow::Result<bool> {
    // A repeating task between rounds also takes messages: they reach the agent next round.
    let busy = || state.turns.lock().unwrap().contains_key(conversation_id) || state.loops.is_running(conversation_id);
    if !busy() {
        return Ok(false);
    }
    let images = store::save_images(&state.root, conversation_id, images)?;
    let files = store::save_files(&state.root, conversation_id, files)?;
    let turns = state.turns.lock().unwrap();
    if !turns.contains_key(conversation_id) && !state.loops.is_running(conversation_id) {
        return Ok(false); // the turn ended while the attachments were being saved
    }
    state.inbox.lock().unwrap().entry(conversation_id.to_string()).or_default().push(UserInput { text, images, files });
    state.runs.update(conversation_id, |r| r.queued += 1);
    Ok(true)
}

/// Moves queued messages into the conversation. Returns how many were added.
fn drain_inbox(state: &AppState, conv: &mut Conversation) -> usize {
    let queued = state.inbox.lock().unwrap().remove(&conv.id).unwrap_or_default();
    let count = queued.len();
    for q in queued {
        conv.messages.push(q.into_message());
    }
    count
}

/// Stops the agent: the running turn, and a repeating task's loop.
pub fn cancel_turn(state: &AppState, conversation_id: &str) {
    state.loops.stop(conversation_id);
    if let Some(t) = state.turns.lock().unwrap().get(conversation_id) {
        t.cancel();
    }
}

async fn run_inner(
    state: &AppState,
    app: &AppHandle,
    conversation_id: &str,
    input: UserInput,
    events: &Events,
    cancel: &CancellationToken,
) -> anyhow::Result<()> {
    let dir = state.conversations_dir();
    let mut conv = store::load_conversation(&dir, conversation_id)?;
    let agent = store::find_agent(&state.agents_file(), &conv.agent_id);
    if input.is_empty() && !conv.messages.iter().any(|m| m.role == "user") {
        bail!("There's nothing to answer yet. Send a message first.");
    }

    if !input.is_empty() {
        if conv.title.is_empty() {
            let t = input.text.trim();
            conv.title = if t.is_empty() {
                "Image".into()
            } else {
                t.chars().take(60).collect::<String>().lines().next().unwrap_or("").to_string()
            };
        }
        conv.messages.push(input.into_message());
        persist(&dir, &mut conv, events)?;
    }

    let workspace = conv.workspace.as_ref().map(PathBuf::from).filter(|p| p.is_dir());
    let max_steps = state.settings.read().await.max_agent_steps.max(1);
    // Small models can get stuck sending the exact same tool call step after step. Repeats aren't
    // run again; after a few, the next step goes without tools so the model has to answer.
    let mut repeats = RepeatGuard::default();
    // Plans made from here on belong to this turn. A model that answers with its plan still open
    // (small models often forget to update it) is asked once to bring the plan up to date.
    let turn_start = conv.messages.len();
    let mut plan_reminder: Option<String> = None;
    let mut reminded = false;
    // A model that answers "I can't access real-time information" while it has web tools is told
    // once to look it up, and its give-up answer is replaced by the real one.
    let mut lookup_note: Option<&str> = None;
    let mut nudged_lookup = false;
    // Where the user said they are (Settings); without it agents find out with get_location.
    let saved_location = state.settings.read().await.location.trim().to_string();

    for step in 0..max_steps {
        if cancel.is_cancelled() {
            return Ok(());
        }
        // This step only asks the agent to update its plan (it has answered already).
        let reminding = plan_reminder.is_some();
        // Saved with the reply, so the chat can show how long the step took.
        let step_started = now_ms();
        // Follow what the user changed meanwhile: mode, model, instructions, reverted files.
        if let Ok(disk) = store::load_conversation(&dir, conversation_id) {
            store::merge_user_settings(&mut conv, &disk);
        }
        state.runs.update(conversation_id, |r| r.steps += 1);
        let tools = request_tools(state, &agent, &conv, workspace.is_some());
        // With an external engine, the chat's or agent's local model choice doesn't apply: the
        // other engine serves its own model.
        let external = state.engine.external().is_some();
        let wanted_model = if external { None } else { conv.model_id.clone().or(agent.model_id.clone()) };

        let injected = drain_inbox(state, &mut conv);
        if injected > 0 {
            persist(&dir, &mut conv, events)?;
            let _ = events.send(AgentEvent::Injected { count: injected });
        }
        wait_for_model(state, conversation_id, &wanted_model, events, cancel).await;
        if cancel.is_cancelled() {
            return Ok(());
        }
        let loaded = state.engine.loaded_model();
        if state.engine.base_url().is_none() || (wanted_model.is_some() && wanted_model != loaded) {
            let message = if external { "Connecting to the external engine…" } else { "Loading model…" };
            let _ = events.send(AgentEvent::Status { message: message.into() });
        }
        // The service this chat goes to first (message box), when cloud services are on.
        let service = conv.service.clone().filter(|_| state.engine.external().is_some_and(|e| e.provider.is_some()));
        // This computer's own model, chosen for this chat: loaded (and kept) instead of connecting.
        let mut base = if service.as_deref() == Some(THIS_COMPUTER) {
            crate::engine::ensure_local_backup(state, app).await?
        } else {
            crate::engine::ensure_model(state, app, wanted_model.clone()).await?
        };
        // The model is ready; until its first words arrive it reads the prompt, which takes a while
        // for a chat's first message (instructions and tools aren't cached yet). Say so instead of
        // showing nothing; the first reply text clears it.
        let _ = events.send(AgentEvent::Status { message: "Thinking…".into() });

        let mut body = build_request_with(&agent, &conv, &state.root, workspace.as_deref(), &tools, &saved_location);
        // An external engine needs its model's name (llama-server takes any).
        if let Some(model) = state.engine.request_model() {
            body["model"] = json!(model);
        }
        // Reply style (Settings): temperature and the rest, possibly as the loaded model recommends.
        let sampling = state.settings.read().await.sampling.clone();
        // A local model's recommended values only when it answers (not a cloud service next to it).
        let answers_here = state.engine.external().is_none() || service.as_deref() == Some(THIS_COMPUTER);
        let recommended = match state.engine.loaded_model().filter(|_| answers_here) {
            Some(id) => crate::fit::read_header(&state.models_dir().await.join(id)).sampling,
            None => None,
        };
        apply_sampling(&mut body, &sampling, agent.temperature, recommended);
        let force_answer = repeats.stuck();
        if force_answer {
            // Same prompt (so the cache still applies), no tool calls this time, and a plain
            // instruction at the end (only in this request; not saved in the chat).
            body["tool_choice"] = json!("none");
            if let Some(msgs) = body["messages"].as_array_mut() {
                msgs.push(json!({
                    "role": "user",
                    "content": "Stop calling tools now: you were repeating the same call. Using the tool results above, \
                                write your answer (for a repeating task: this round's result) as plain text."
                }));
            }
            let _ = events.send(AgentEvent::Status { message: "The agent kept repeating the same step. Asking it to answer…".into() });
        } else if let Some(note) = plan_reminder.take() {
            // Only in this request, like the note above: the chat keeps the agent's own messages.
            if let Some(msgs) = body["messages"].as_array_mut() {
                msgs.push(json!({ "role": "user", "content": note }));
            }
            let _ = events.send(AgentEvent::Status { message: "Updating the plan…".into() });
        } else if let Some(note) = lookup_note.take() {
            // Only in this request: the chat shows the question and, next, the answer it looked up.
            if let Some(msgs) = body["messages"].as_array_mut() {
                msgs.push(json!({ "role": "user", "content": note }));
            }
            let _ = events.send(AgentEvent::Status { message: "Looking it up…".into() });
        }
        if state.engine.vision() == Some(false) {
            drop_tool_images(&mut body);
        }
        if state.engine.vision() == Some(false) && request_has_images(&body) {
            bail!(
                "The loaded model can't see images: it has no vision projector (mmproj). Use \"Download vision support\" \
                 in the message box, or pick a model that supports images."
            );
        }
        // Only used if llama-server didn't report its context; 0 means Auto, so assume the fallback.
        let default_ctx = match state.settings.read().await.ctx_size {
            0 => crate::fit::FALLBACK_CTX,
            n => n,
        };
        let mut n_ctx = state.engine.n_ctx().unwrap_or(default_ctx).max(2048) as usize;
        let mut budget = n_ctx;
        let mut attempt = 0;
        let repeating = conv.schedule.as_ref().is_some_and(|s| s.active);
        let (mut reply, fitted, trimmed) = loop {
            let (mut fitted, trimmed) = fit_to_context(body.clone(), budget);
            fitted["max_tokens"] = json!(reply_limit(n_ctx, estimate_tokens(&fitted), repeating));
            if trimmed {
                let _ = events.send(AgentEvent::Status {
                    message: "Older messages were shortened to fit the model's context window…".into(),
                });
            }
            match stream_with_backups(state, app, &base, &fitted, events, cancel, conversation_id, service.clone()).await {
                // The GPU failed (on a Mac: Metal out of memory, or a GPU job stopped by macOS).
                // Reload the model with safer settings and send the same request again.
                Err(e) if format!("{e:#}").contains("Compute error") => match state.engine.back_off() {
                    Some(what) => {
                        let _ = events.send(AgentEvent::Status { message: format!("The GPU failed. Reloading the model {what}…") });
                        let model = state.engine.loaded_model().or(wanted_model.clone());
                        state.engine.stop();
                        base = crate::engine::ensure_model(state, app, model).await?;
                        // Reloaded: it reads the whole prompt again before answering.
                        let _ = events.send(AgentEvent::Status { message: "Thinking…".into() });
                        n_ctx = state.engine.n_ctx().unwrap_or(default_ctx).max(2048) as usize;
                        budget = n_ctx;
                    }
                    None => return Err(explain_model_error(state, n_ctx, e)),
                },
                Err(e) if attempt < 3 => match context_overflow(&format!("{e:#}")) {
                    // The server counted more tokens than we estimated: shrink proportionally and retry.
                    Some((requested, available)) => {
                        attempt += 1;
                        budget = ((budget as f64) * (available as f64 / requested as f64) * 0.9) as usize;
                    }
                    // The context filled up while the model worked: send less history and retry.
                    None if context_full(&format!("{e:#}")) => {
                        attempt += 1;
                        budget = budget * 6 / 10;
                        let _ = events.send(AgentEvent::Status {
                            message: "The context window filled up. Shortening older messages and trying again…".into(),
                        });
                    }
                    None => return Err(explain_model_error(state, n_ctx, e)),
                },
                r => break (r.map_err(|e| explain_model_error(state, n_ctx, e))?, fitted, trimmed),
            }
        };
        // Only thinking, no answer (it looped, ran out of room, or stopped): ask once more with
        // thinking off, so the user (and a repeating task's round) always gets a result.
        if reply.no_answer && !cancel.is_cancelled() {
            let _ = events.send(AgentEvent::Status { message: "The model didn't get to an answer. Asking it to answer directly…".into() });
            let mut direct = fitted.clone();
            direct["chat_template_kwargs"] = json!({ "enable_thinking": false, "reasoning_effort": "low" });
            direct["reasoning_budget_tokens"] = json!(0);
            if let Ok(again) = stream_with_backups(state, app, &base, &direct, events, cancel, conversation_id, service.clone()).await {
                if !again.no_answer {
                    // The answer that counts is this one; the first attempt's blocks aren't sent back.
                    let thought = std::mem::take(&mut reply.reasoning);
                    reply = again;
                    if reply.reasoning.is_empty() {
                        reply.reasoning = thought;
                    }
                }
            }
            if reply.no_answer {
                reply.content = "_[The model didn't produce an answer this time: it kept thinking without finishing. \
                                 Try again, turn thinking off for this chat, or use a larger model.]_"
                    .into();
            }
        }
        if force_answer {
            // It still asked for a tool, as a real call or written out as text: end here rather
            // than loop again, keeping only the plain-text part of its answer.
            reply.tool_calls.clear();
            // Claude's blocks would still hold the calls (sent back without results): rebuild instead.
            reply.provider_content = None;
            reply.content = strip_tool_markup(&reply.content);
            if reply.content.trim().is_empty() {
                reply.content = REPEAT_NOTE.into();
            }
        }
        conv.context = Some(context_stats(&fitted, n_ctx as u64, reply.prompt_total, reply.stats.completion_tokens, trimmed));

        let mut msg = Message {
            role: "assistant".into(),
            content: reply.content,
            reasoning: (!reply.reasoning.is_empty()).then_some(reply.reasoning),
            tool_calls: reply.tool_calls,
            provider_content: reply.provider_content,
            warnings: reply.warnings,
            created_at: now_ms(),
            stats: Some(Stats {
                // Who answered: a backup or this computer (named), the cloud service's model, else
                // the local model (a model loaded here next to a cloud service didn't answer).
                model: reply.served_by.clone().or_else(|| state.engine.request_model()).or_else(|| state.engine.loaded_model()),
                started_at: Some(step_started),
                ..reply.stats
            }),
            ..Default::default()
        };
        // An agent without web tools that says it can't look something up: tell the user how to fix it.
        if msg.tool_calls.is_empty() && !offers(&tools, "web_search") && gave_up(&msg.content) {
            msg.content.push_str(NO_WEB_NOTE);
        }
        for (i, c) in msg.tool_calls.iter_mut().enumerate() {
            if c.id.is_empty() {
                c.id = format!("call_{}_{}", now_ms(), i);
            }
        }
        let calls = msg.tool_calls.clone();
        conv.messages.push(msg);
        persist(&dir, &mut conv, events)?;

        if cancel.is_cancelled() {
            return Ok(());
        }
        if calls.is_empty() {
            // The model finished, but the user may have added something while it was writing.
            if state.inbox.lock().unwrap().get(&conv.id).is_some_and(|q| !q.is_empty()) {
                continue;
            }
            // It said it can't get the information, but it has the tools and didn't try: once per
            // turn, drop that answer and ask it to look the information up.
            let answer = conv.messages.last().map(|m| m.content.as_str()).unwrap_or("");
            if !nudged_lookup
                && !force_answer
                && step + 1 < max_steps
                && offers(&tools, "web_search")
                && gave_up(answer)
                && !looked_up(&conv.messages[turn_start.min(conv.messages.len())..])
            {
                nudged_lookup = true;
                lookup_note = Some(LOOKUP_NOTE);
                conv.messages.pop();
                persist(&dir, &mut conv, events)?;
                continue;
            }
            if !reminded && !force_answer && step + 1 < max_steps && tools.iter().any(|t| t.pointer("/function/name").and_then(Value::as_str) == Some("update_plan")) {
                if let Some(note) = open_plan_reminder(&conv.messages[turn_start.min(conv.messages.len())..]) {
                    reminded = true;
                    plan_reminder = Some(note);
                    continue;
                }
            }
            return Ok(());
        }

        // After the reminder, a step that only updates the plan ends the turn once it's accepted:
        // the answer is already there, and asking again would only repeat it.
        let only_plan = reminding && calls.iter().all(|c| c.name == "update_plan");
        for call in calls {
            // Snapshot files before an edit so the Changes pane can diff and revert.
            let snapshot = if crate::tools::is_edit(&call.name) {
                workspace.as_deref().and_then(|ws| {
                    let args: Value = serde_json::from_str(&call.arguments).ok()?;
                    crate::tools::edit_target(ws, &args)
                })
            } else {
                None
            };
            let (content, status, images, warnings) = match repeats.check(&call) {
                Some(note) => (note, "error".to_string(), Vec::new(), Vec::new()),
                None => run_tool(state, &conv.id, &conv.mode, workspace.as_deref(), &call, events, cancel).await,
            };
            repeats.ran(&call, &status);
            if let (Some((path, rel, before)), "ok") = (snapshot, status.as_str()) {
                if let Ok(after) = std::fs::read_to_string(&path) {
                    conv.changes.push(store::FileChange {
                        id: uuid::Uuid::new_v4().to_string(),
                        path: rel,
                        before,
                        after,
                        tool_call_id: call.id.clone(),
                        created_at: now_ms(),
                        reverted: false,
                    });
                    let n = files_changed(&conv);
                    state.runs.update(conversation_id, |r| r.files_changed = n);
                }
            }
            conv.messages.push(Message {
                role: "tool".into(),
                content,
                tool_call_id: Some(call.id.clone()),
                name: Some(call.name.clone()),
                tool_status: Some(status),
                // Pictures a tool made (generate_image), shown to the user; never sent to the model.
                images,
                warnings,
                created_at: now_ms(),
                ..Default::default()
            });
            persist(&dir, &mut conv, events)?;
            if cancel.is_cancelled() {
                return Ok(());
            }
        }
        if only_plan && conv.messages.last().and_then(|m| m.tool_status.as_deref()) == Some("ok") {
            return Ok(());
        }
    }
    bail!("Stopped after {max_steps} steps. Send a message to let the agent continue.")
}

/// The tools a request offers: the agent's tool groups (file tools only with a workspace), its
/// MCP tools, only read-only ones in plan mode, and the repeating-task or plan tools.
fn request_tools(state: &AppState, agent: &Agent, conv: &Conversation, has_workspace: bool) -> Vec<Value> {
    let mcp = if agent.tools.iter().any(|t| t == "mcp") { state.mcp.tool_definitions(agent.mcp_servers.as_deref()) } else { Vec::new() };
    tools_for(agent, conv, has_workspace, mcp)
}

/// `request_tools` given the connectors' tools.
fn tools_for(agent: &Agent, conv: &Conversation, has_workspace: bool, mcp: Vec<Value>) -> Vec<Value> {
    let mut tools = crate::tools::definitions(&agent.tools, has_workspace);
    tools.extend(mcp);
    if conv.mode == "plan" {
        tools.retain(|t| t.pointer("/function/name").and_then(Value::as_str).is_some_and(crate::tools::is_read_only));
    }
    if conv.schedule.as_ref().is_some_and(|s| s.active) && conv.mode != "plan" {
        tools.push(crate::tools::save_notes_definition());
        tools.push(crate::tools::task_complete_definition());
    } else if !tools.is_empty() && conv.mode != "plan" {
        // A checklist for multi-step work, shown above the message box. Not in plan mode (the
        // reply is the plan) or repeating tasks (each round is one short job).
        tools.push(crate::tools::update_plan_definition());
    }
    tools
}

/// Prepares llama-server for the next chat after a model loads: it reads the agent's instructions
/// and tool descriptions (the start of every request, the same in every chat of that agent; see
/// `build_request`) and keeps them in its cache, so the chat's first reply starts that much sooner
/// (30-40 s on a laptop without a graphics card). Set up like the most recent chat: its agent,
/// mode and effort, with or without a workspace. Runs in the background; a chat that starts
/// meanwhile waits for it, then reuses what it read.
pub async fn warm_up(state: &AppState) {
    // An external engine keeps its own cache its own way; don't send it requests nobody asked for.
    if state.engine.external().is_some() {
        return;
    }
    let Some(base) = state.engine.base_url() else { return };
    let dir = state.conversations_dir();
    let latest = store::list_conversations(&dir).into_iter().next().and_then(|c| store::load_conversation(&dir, &c.id).ok());
    let mut conv = latest.unwrap_or_default();
    let agent_id = if conv.agent_id.is_empty() { "assistant".to_string() } else { conv.agent_id.clone() };
    let agent = store::find_agent(&state.agents_file(), &agent_id);
    // Its first message is the only part that differs: the context note and a placeholder.
    conv.messages = vec![Message { role: "user".into(), content: ".".into(), ..Default::default() }];
    conv.schedule = None;
    conv.instructions.clear();
    let has_workspace = conv.workspace.is_some() || agent.tools.iter().any(|t| t == "files");
    let tools = request_tools(state, &agent, &conv, has_workspace);
    let location = state.settings.read().await.location.trim().to_string();
    let mut body = build_request_with(&agent, &conv, &state.root, None, &tools, &location);
    body["stream"] = json!(false);
    body["max_tokens"] = json!(1);
    if let Some(o) = body.as_object_mut() {
        o.remove("stream_options");
    }
    let started = std::time::Instant::now();
    let result = state
        .http
        .post(format!("{base}/v1/chat/completions"))
        .bearer_auth(state.engine.api_key())
        .json(&body)
        .timeout(std::time::Duration::from_secs(600))
        .send()
        .await;
    match result {
        Ok(r) if r.status().is_success() => {
            eprintln!("warm-up for {} read its instructions and tools in {:.0} s", agent.name, started.elapsed().as_secs_f32())
        }
        Ok(r) => eprintln!("warm-up failed: {}", r.status()),
        Err(e) => eprintln!("warm-up failed: {e}"),
    }
}

/// When the agent's latest plan in `turn` (the messages of this turn) still has steps that aren't
/// done, the note that asks it to bring the plan up to date before it stops.
fn open_plan_reminder(turn: &[Message]) -> Option<String> {
    let steps = turn.iter().rev().flat_map(|m| m.tool_calls.iter().rev()).find_map(|c| {
        if c.name != "update_plan" {
            return None;
        }
        // A call the tool refused doesn't count.
        let refused = turn.iter().any(|m| m.tool_call_id.as_deref() == Some(c.id.as_str()) && m.tool_status.as_deref() != Some("ok"));
        if refused {
            return None;
        }
        crate::tools::parse_plan(&serde_json::from_str(&c.arguments).ok()?).ok()
    })?;
    let open: Vec<&str> = steps.iter().filter(|s| s.status != "done").map(|s| s.step.as_str()).collect();
    if open.is_empty() {
        return None;
    }
    Some(format!(
        "Before you finish: your plan still shows {} of {} steps not done ({}). Call update_plan now with the whole \
         list: mark each step you finished as done. For a step you didn't do, keep it pending and say in one short \
         sentence why. Don't repeat your answer.",
        open.len(),
        steps.len(),
        open.join("; ")
    ))
}

/// Whether the request offers a tool by that name.
fn offers(tools: &[Value], name: &str) -> bool {
    tools.iter().any(|t| t.pointer("/function/name").and_then(Value::as_str) == Some(name))
}

/// For agents with web tools (in the system message, so it's the same in every chat): look up
/// what's missing instead of saying it can't be known. Small local models are trained to say
/// "I don't have access to real-time information" and do so even with the tools at hand.
const FIND_IT_YOURSELF: &str = "\n\nFIND WHAT YOU NEED YOURSELF: before answering, think about what you'd need to know \
    that you don't: where the user is, the time, the weather, news, prices, rates, software versions, or any fact you \
    aren't sure of or that may have changed since you were trained. Go and find it with your tools instead of guessing: \
    get_location tells you where the user is; web_search and web_fetch find everything else. When you don't know where \
    to look, search the web for it in plain words, as a person would google it. Try another search or source if the \
    first one doesn't work. You have internet access through these tools, so never answer that you can't access \
    real-time information, the internet or the user's location. Ask the user only when the tools have really failed, \
    and say where the information came from.";

/// Sent once (only in that request) when an agent with web tools gave up instead of using them.
const LOOKUP_NOTE: &str = "You answered that you can't get that information, but you can: use your tools now. \
    get_location tells you where the user is; web_search and web_fetch find current information (weather, news, prices, \
    facts). If you don't know where to look, search the web for it. Look up what's needed, then answer the question. \
    Don't mention that you couldn't before.";

/// Added to the answer of an agent without web tools that says it can't look something up.
const NO_WEB_NOTE: &str = "\n\n_[This agent has no web tools, so it can't look things up. Turn on **Web** for it on the \
    Agents page, or ask the Assistant or the Researcher.]_";

/// Whether an answer says the agent can't get information it could look up: real-time data, the
/// internet, the user's location, or anything after its training. First person only ("I can't…"),
/// so an answer about code that can't reach the internet doesn't count.
fn gave_up(answer: &str) -> bool {
    static GAVE_UP: LazyLock<Regex> = LazyLock::new(|| {
        let me = r"\bI(?:'m|\s+am)?\s+(?:(?:currently|really|unfortunately|actually|still|also|just|simply)\s+)?";
        let not = r"(?:don't|do\s+not|can't|cannot|can\s+not|unable\s+to|not\s+able\s+to|have\s+no)\s+";
        let reach = r"(?:have\s+(?:the\s+(?:ability|means)\s+to\s+(?:access|browse|search|check)\s+|(?:any\s+|direct\s+)?access\s+to\s+)?|access\s+|browse\s+|search\s+|surf\s+|check\s+|look\s+up\s+|retrieve\s+|fetch\s+|provide\s+|get\s+)(?:to\s+)?(?:the\s+)?";
        let live = r"(?:internet|web\b|online|real[- ]?time|live\s+\w+|current\s+(?:data|information|weather|news|prices|events|conditions|exchange)|up[- ]to[- ]date\s+information|today's\s+(?:weather|news|prices))";
        let place = r"(?:know|determine|access|see|detect|tell|find(?:\s+out)?|get|track|have(?:\s+access\s+to)?)\s+(?:where\s+you\s+are|your\s+(?:\w+\s+)?(?:location|whereabouts|city)\b)";
        let cutoff = r"\b(?:my|as\s+of\s+my)\s+(?:last\s+)?(?:knowledge|training)(?:\s+data)?\s+(?:cut-?off|update|only\s+goes|goes\s+up|ends)";
        Regex::new(&format!("(?i){me}{not}(?:{reach}{live}|{place})|{cutoff}")).unwrap()
    });
    GAVE_UP.is_match(&answer.replace(['\u{2019}', '\u{2018}'], "'"))
}

/// Whether the agent already tried to look something up this turn (then a "couldn't find it" is real).
fn looked_up(turn: &[Message]) -> bool {
    turn.iter().flat_map(|m| &m.tool_calls).any(|c| matches!(c.name.as_str(), "web_search" | "web_fetch" | "get_location"))
}

/// The local time a user message was sent, after its text, so the model knows the time without a
/// tool. Taken from the saved message, it stays the same from step to step (the cache still applies).
fn sent_stamp(m: &Message) -> String {
    use chrono::TimeZone;
    if m.role != "user" || m.created_at <= 0 {
        return String::new();
    }
    match chrono::Local.timestamp_millis_opt(m.created_at).single() {
        Some(t) => format!("\n\n[sent {}]", t.format("%a %-d %b %Y, %H:%M")),
        None => String::new(),
    }
}

/// Shown when the agent was stopped for repeating itself and wrote nothing.
const REPEAT_NOTE: &str = "_[The agent kept repeating the same step, so it was stopped for this message. Its results \
                           so far are above. A larger model, or turning thinking off for this chat, usually helps.]_";

/// Removes tool calls a model wrote out as text (`<tool_call>…</tool_call>`, `<function=…>…</function>`)
/// when it wasn't allowed to call tools, keeping the rest of its answer.
fn strip_tool_markup(text: &str) -> String {
    static MARKUP: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?s)<tool_call>.*?(?:</tool_call>|$)|<function=[^>]*>.*?(?:</function>|$)").unwrap()
    });
    MARKUP.replace_all(text, "").trim().to_string()
}

/// Catches the same tool call (same tool, same arguments) sent again within one turn.
#[derive(Default)]
struct RepeatGuard {
    /// Calls made since anything last changed (an edit, a command), by tool and arguments.
    seen: std::collections::HashSet<String>,
    /// Repeats refused so far this turn.
    refused: u32,
}

impl RepeatGuard {
    /// After this many refused repeats, the next step gets no tools.
    const LIMIT: u32 = 2;

    fn key(call: &ToolCall) -> String {
        // Parsed and re-serialized, so spacing and key order don't hide a repeat.
        let args = serde_json::from_str::<Value>(&call.arguments).map_or_else(|_| call.arguments.trim().to_string(), |v| v.to_string());
        format!("{}\u{0}{args}", call.name)
    }

    /// Calls that may rightly repeat with the same arguments: polling, and the task's own tools.
    fn exempt(name: &str) -> bool {
        matches!(name, "read_task_output" | "save_notes" | "task_complete")
    }

    /// A note to return instead of running `call`, if it repeats an earlier call unchanged.
    fn check(&mut self, call: &ToolCall) -> Option<String> {
        if Self::exempt(&call.name) || !self.seen.contains(&Self::key(call)) {
            return None;
        }
        self.refused += 1;
        Some(format!(
            "Not run again: you already called {} with exactly these arguments, and its result is above. Don't repeat \
             it. Use that result, or do something different. If you have what you need, write your answer now.",
            call.name
        ))
    }

    /// Records a call. Anything that may have changed things (not read-only) clears the record, since
    /// reading the same file or page again after a change is reasonable.
    fn ran(&mut self, call: &ToolCall, status: &str) {
        if Self::exempt(&call.name) {
            return;
        }
        // Updating the plan changes nothing a repeated read would see differently.
        if status == "ok" && !crate::tools::is_read_only(&call.name) && call.name != "update_plan" {
            self.seen.clear();
        }
        self.seen.insert(Self::key(call));
    }

    /// The model keeps repeating itself: time to make it answer.
    fn stuck(&self) -> bool {
        self.refused >= Self::LIMIT
    }
}

fn persist(dir: &std::path::Path, conv: &mut Conversation, events: &Events) -> anyhow::Result<()> {
    // Keep what the user changed while the agent worked instead of writing over it.
    if let Ok(disk) = store::load_conversation(dir, &conv.id) {
        store::merge_user_settings(conv, &disk);
    }
    conv.updated_at = now_ms();
    store::save_conversation(dir, conv)?;
    let _ = events.send(AgentEvent::Sync);
    Ok(())
}

async fn run_tool(
    state: &AppState,
    conversation_id: &str,
    mode: &str,
    workspace: Option<&std::path::Path>,
    call: &ToolCall,
    events: &Events,
    cancel: &CancellationToken,
) -> (String, String, Vec<store::ImageRef>, Vec<String>) {
    let args: Value = match serde_json::from_str(if call.arguments.trim().is_empty() { "{}" } else { &call.arguments }) {
        Ok(v) => v,
        Err(e) => return (format!("Error: arguments were not valid JSON ({e})"), "error".into(), Vec::new(), Vec::new()),
    };
    if mode == "plan" && !crate::tools::is_read_only(&call.name) {
        return (
            "Plan mode is on: this tool can't run. Describe the change in your plan instead.".into(),
            "denied".into(),
            Vec::new(),
            Vec::new(),
        );
    }

    let doing = crate::runs::describe_tool(&call.name, &args);
    if crate::tools::needs_approval(&call.name, mode) {
        let (tx, rx) = oneshot::channel();
        state.approvals.lock().unwrap().insert(call.id.clone(), tx);
        state.runs.update(conversation_id, |r| {
            r.status = "waiting".into();
            r.activity = format!("Waiting for your approval: {doing}");
            r.approvals.push(RunApproval { call_id: call.id.clone(), name: call.name.clone(), arguments: call.arguments.clone() });
        });
        let _ = events.send(AgentEvent::ToolApproval {
            call_id: call.id.clone(),
            name: call.name.clone(),
            arguments: call.arguments.clone(),
        });
        let (approved, reason) = tokio::select! {
            r = rx => r.unwrap_or((false, None)),
            _ = cancel.cancelled() => (false, None),
        };
        state.approvals.lock().unwrap().remove(&call.id);
        state.runs.update(conversation_id, |r| {
            r.approvals.retain(|a| a.call_id != call.id);
            if r.approvals.is_empty() {
                r.status = "running".into();
            }
        });
        if !approved {
            let text = match reason.as_deref().map(str::trim).filter(|r| !r.is_empty()) {
                Some(why) => format!("The user declined this tool call. Their reason: {why}"),
                None => "The user declined this tool call.".to_string(),
            };
            return (text, "denied".into(), Vec::new(), Vec::new());
        }
    }
    state.runs.update(conversation_id, |r| {
        r.tool_calls += 1;
        r.activity = doing.clone();
    });

    let result = tokio::select! {
        r = crate::tools::execute_with_images(state, conversation_id, workspace, &call.name, &args) => r,
        _ = cancel.cancelled() => Err(anyhow!("cancelled")),
    };
    match result {
        Ok(out) => (out.text, "ok".into(), out.images, out.warnings),
        Err(e) => (format!("Error: {e:#}"), "error".into(), Vec::new(), Vec::new()),
    }
}

/// How many of the most recent user messages with images send their images to the model.
/// Older images become a short note, since every image costs hundreds of tokens per request.
const IMAGE_TURNS_SENT: usize = 2;

/// How many of the most recent tool results with pictures (renders, screenshots) show them to
/// the model. Older ones keep only their text, where "[image 1]" marks each picture.
const TOOL_IMAGES_SENT: usize = 2;

/// Starts the message that carries the pictures tools returned. A chat template can't put images
/// in a tool result, so they follow the tool results as a message of their own.
const TOOL_IMAGES_NOTE: &str = "[Images returned by the tools above";

/// Puts each run of tool results' pictures in one message right after the run. `found` holds
/// (position in `messages`, tool name, images) per tool result.
fn insert_tool_images(messages: &mut Vec<Value>, root: &std::path::Path, conversation_id: &str, found: Vec<(usize, String, Vec<store::ImageRef>)>) {
    // Group by the end of each run of tool results; insert from the back so positions hold.
    let mut runs: Vec<(usize, Vec<String>, Vec<store::ImageRef>)> = Vec::new();
    for (pos, name, images) in found {
        let mut end = pos;
        while messages.get(end + 1).is_some_and(|m| m["role"] == "tool") {
            end += 1;
        }
        match runs.last_mut() {
            Some(run) if run.0 == end => {
                run.1.push(name);
                run.2.extend(images);
            }
            _ => runs.push((end, vec![name], images)),
        }
    }
    for (end, names, images) in runs.into_iter().rev() {
        let mut parts: Vec<Value> = images
            .iter()
            .filter_map(|img| store::image_data_url(root, conversation_id, &img.file).ok())
            .map(|url| json!({ "type": "image_url", "image_url": { "url": url } }))
            .collect();
        if parts.is_empty() {
            continue;
        }
        let mut names = names;
        names.dedup();
        let text = format!(
            "{TOOL_IMAGES_NOTE} ({}), in order. They show what those calls returned; this isn't a message from the user.]",
            names.join(", ")
        );
        parts.insert(0, json!({ "type": "text", "text": text }));
        messages.insert(end + 1, json!({ "role": "user", "content": parts }));
    }
}

/// True for the message `insert_tool_images` adds (with or without its pictures).
fn is_tool_images(m: &Value) -> bool {
    let text = match &m["content"] {
        Value::String(s) => s.as_str(),
        Value::Array(parts) => parts.first().and_then(|p| p["text"].as_str()).unwrap_or(""),
        _ => "",
    };
    m["role"] == "user" && text.starts_with(TOOL_IMAGES_NOTE)
}

/// For a model that can't see images: the tools' pictures become a note, so the request works
/// and the model knows to go by the text.
fn drop_tool_images(body: &mut Value) {
    let Some(msgs) = body["messages"].as_array_mut() else { return };
    for m in msgs.iter_mut().filter(|m| is_tool_images(m)) {
        m["content"] = json!(format!(
            "{TOOL_IMAGES_NOTE} weren't shown: the loaded model can't see images. Go by the tools' text; to check \
             the result visually, ask the user to look, or to load a model with vision.]"
        ));
    }
}

/// Marks the note on this chat's context (date, folder, instructions) at the start of its first
/// message. See `build_request`.
const CONTEXT_OPEN: &str = "<context>";
const CONTEXT_CLOSE: &str = "</context>";

#[cfg(test)]
fn build_request(
    agent: &Agent,
    conv: &Conversation,
    root: &std::path::Path,
    workspace: Option<&std::path::Path>,
    tools: &[Value],
) -> Value {
    build_request_with(agent, conv, root, workspace, tools, "")
}

/// The request for the next step. `location` is where the user said they are (Settings), or empty.
fn build_request_with(
    agent: &Agent,
    conv: &Conversation,
    root: &std::path::Path,
    workspace: Option<&std::path::Path>,
    tools: &[Value],
    location: &str,
) -> Value {
    let image_turns: Vec<usize> = conv
        .messages
        .iter()
        .enumerate()
        .filter(|(_, m)| m.role == "user" && !m.images.is_empty())
        .map(|(i, _)| i)
        .collect();
    let send_images_from = image_turns.len().saturating_sub(IMAGE_TURNS_SENT);
    let sends_images = |i: usize| image_turns[send_images_from..].contains(&i);
    // Tool results with pictures (a Blender render, a screenshot): the most recent ones are shown.
    let image_tools: Vec<usize> = conv
        .messages
        .iter()
        .enumerate()
        .filter(|(_, m)| m.role == "tool" && !m.images.is_empty())
        .map(|(i, _)| i)
        .collect();
    let shows_tool_images = |i: usize| image_tools[image_tools.len().saturating_sub(TOOL_IMAGES_SENT)..].contains(&i);
    // (position in `messages`, tool name, images) for each tool result whose pictures are shown.
    let mut tool_images: Vec<(usize, String, Vec<store::ImageRef>)> = Vec::new();
    // The system message holds only what's the same for every chat of this agent (in this mode).
    // llama-server reads it and the tool descriptions after it once, then reuses them from its
    // cache for the next chat: thousands of tokens, half a minute on a laptop without a graphics
    // card. What differs from chat to chat (date, folder, project and chat instructions) goes in
    // a note at the start of the chat's first message instead (see `CONTEXT_OPEN`).
    let mut system = agent.system_prompt.clone();
    let now = chrono::Local::now();
    let mut context = format!(
        "Today's date is {} (time zone UTC{}). The user's computer runs {}. Each of the user's messages ends with \
         the local time it was sent.",
        now.format("%A, %B %-d, %Y"),
        now.format("%:z"),
        if cfg!(target_os = "macos") { "macOS" } else if cfg!(windows) { "Windows" } else { "Linux" }
    );
    let location = location.trim();
    if !location.is_empty() {
        context.push_str(&format!("\nThe user's location: {location} (they set it in Settings)."));
    }
    if let Some(ws) = workspace {
        context.push_str(&format!("\nThe user's workspace folder is {}. File tool paths are relative to it.", ws.display()));
    }
    if agent.tools.iter().any(|t| t == "shell") && conv.mode != "plan" {
        system.push_str(if cfg!(windows) {
            "\n\nShell commands run in Windows PowerShell."
        } else {
            "\n\nShell commands run in sh."
        });
    }
    if offers(tools, "web_search") {
        system.push_str(FIND_IT_YOURSELF);
    }
    if tools.iter().any(|t| t.pointer("/function/name").and_then(Value::as_str) == Some("update_plan")) {
        system.push_str(
            "\n\nFor a task that takes several steps (3 or more), call update_plan before you start, listing your \
             steps, and keep it current as you go: one step in_progress at a time, each marked done when it's \
             finished. You can call it together with other tools. The user follows your progress on it. Don't use it \
             for questions or quick one-step tasks.",
        );
    }
    if conv.mode == "plan" {
        system.push_str(
            "\n\nPLAN MODE: Investigate with read-only tools, then reply with a clear, numbered implementation plan. \
             Do not write files or run commands; the user will switch modes when they want the plan carried out.",
        );
    }
    if let Some(s) = conv.schedule.as_ref().filter(|s| s.active) {
        let every = if s.interval_secs % 60 == 0 { format!("{} min", s.interval_secs / 60) } else { format!("{} s", s.interval_secs) };
        // Only agents that can run commands are told they may script a step; others (e.g. the
        // Researcher, with web tools only) would write programs they can never run.
        let has_shell = tools.iter().any(|t| t.pointer("/function/name").and_then(Value::as_str) == Some("run_command"));
        let script_hint = if has_shell {
            "- If a step repeats every round (e.g. fetching and parsing a page), you may write a small script once, \
             run it with run_command each round, and note how to run it.\n"
        } else {
            "- You can't run programs here, so don't write code for the task: use your tools and do the rest yourself.\n"
        };
        // No round number or results here: this text stays the same every round, so llama-server
        // can reuse the work it already did on the start of the prompt (system + tools).
        system.push_str(&format!(
            "\n\nREPEATING TASK: this task runs again every {every}; each round starts with a \"Round N\" message. \
             Don't start from scratch each round: build on your NOTES.\n\
             - First round(s): work out how to do the task (e.g. which site has the data, the exact URL, which tool call \
             returns it, how to read the value from the result). As soon as it works, call save_notes with that method. \
             If you haven't found a working source by the end of a round, still save what you tried and why it failed \
             (URLs, errors), so the next round tries something else instead of repeating it.\n\
             - Use only real data from your tool results. Never make up values, prices or sources. If you couldn't get the \
             data this round, say so plainly as the result. Notes record only sources that actually returned the data, \
             and values you actually read.\n\
             - If the task is pretend (paper) trading or bookkeeping with virtual money: do it yourself, every round. Keep \
             the balance, holdings and every trade in your notes, work out this round's numbers in your reply from the \
             real price, and save the new state. Don't write a program, script or simulator for it.\n\
             - Later rounds: follow your notes. Go straight to the saved source with the same tool call and read the \
             value the same way; don't search again. Only look for a new source if the saved one fails, then update the notes. \
             Fetch fresh data every round, since values change: never reuse an earlier round's numbers as this round's.\n\
             {script_hint}\
             - Keep the notes current with what later rounds need: recent values, positions, decisions and why. Update them \
             with save_notes when they change (it replaces the old notes, so include everything worth keeping).\n\
             - Then reply with this round's result: short, self-contained, with the numbers, findings and any decision. \
             Each reply is saved as the round's output. Be quick: the next round is due soon.\n\
             - When the whole task is finished and no more rounds are needed, call task_complete."
        ));
        let notes = conv.notes.trim();
        if notes.is_empty() {
            system.push_str("\n\nNOTES: none saved yet. Save how you get the data once you've found it, or what failed if you haven't.");
        } else {
            system.push_str(&format!("\n\nNOTES (yours, from earlier rounds; follow them):\n{notes}"));
        }
    }
    // The project's own instructions for agents, from the workspace.
    if let Some(ws) = workspace {
        for (name, text) in store::project_instructions(ws) {
            context.push_str(&format!("\n\nProject instructions from {name} (follow them):\n{text}"));
        }
    }
    // The user's standing instructions for this chat come last, so they take priority.
    let chat = conv.instructions.trim();
    if !chat.is_empty() {
        context.push_str(&format!(
            "\n\nInstructions from the user for this chat (follow them; they override any other instructions):\n{chat}"
        ));
    }

    // A repeating task keeps growing round after round. Send only its last two rounds in full;
    // the task, the instructions the user added along the way and the recent results go into
    // the system prompt instead, so every round's request stays about the same size.
    let start = repeating_task_window(conv);
    // Recent results change every round, so they go at the very end of the request (after the
    // current round's message), keeping everything before them reusable from the cache.
    let mut recent_note = String::new();
    if start > 0 {
        let is_round = |m: &Message| crate::schedule::is_round_prompt(&m.content);
        let users: Vec<&Message> = conv.messages[..start].iter().filter(|m| m.role == "user").collect();
        if let Some(task) = users.first() {
            system.push_str(&format!("\n\nTHE TASK (from the user, round 1):\n{}", task.content.trim()));
        }
        let added: Vec<&str> =
            users.iter().skip(1).filter(|m| !is_round(m)).map(|m| m.content.trim()).filter(|t| !t.is_empty()).collect();
        if !added.is_empty() {
            system.push_str("\n\nInstructions the user added during the task (they still apply):");
            for a in added {
                system.push_str(&format!("\n- {a}"));
            }
        }
        let recent: Vec<_> = conv.results.iter().rev().take(8).collect();
        if !recent.is_empty() {
            recent_note.push_str("\n\n[Results of recent rounds, newest last:");
            for r in recent.into_iter().rev() {
                let text: String = r.text.trim().chars().take(400).collect();
                recent_note.push_str(&format!("\nRound {}{}: {}", r.round, if r.failed { " (failed)" } else { "" }, text.replace('\n', " ")));
            }
            recent_note.push(']');
        }
    }

    let mut messages = vec![json!({ "role": "system", "content": system })];
    for (i, m) in conv.messages.iter().enumerate() {
        if i < start {
            continue;
        }
        if m.role == "user" && !m.files.is_empty() && m.images.is_empty() {
            messages.push(json!({ "role": "user", "content": format!("{}{}", user_text(root, &conv.id, m), sent_stamp(m)) }));
            continue;
        }
        if m.role == "user" && !m.images.is_empty() {
            let mut parts = Vec::new();
            let mut note = None;
            if sends_images(i) {
                for img in &m.images {
                    match store::image_data_url(root, &conv.id, &img.file) {
                        Ok(url) => parts.push(json!({ "type": "image_url", "image_url": { "url": url } })),
                        Err(_) => note = Some("[an attached image could not be loaded]".to_string()),
                    }
                }
            } else {
                note = Some(format!("[{} image(s) shared earlier, no longer shown]", m.images.len()));
            }
            let content = format!("{}{}", user_text(root, &conv.id, m), sent_stamp(m));
            let text = [content.trim_start(), note.as_deref().unwrap_or("")]
                .iter()
                .filter(|s| !s.is_empty())
                .copied()
                .collect::<Vec<_>>()
                .join("\n");
            if !text.is_empty() {
                parts.insert(0, json!({ "type": "text", "text": text }));
            }
            messages.push(json!({ "role": "user", "content": parts }));
            continue;
        }
        match m.role.as_str() {
            "assistant" => {
                let mut v = json!({ "role": "assistant", "content": m.content });
                if !m.tool_calls.is_empty() {
                    v["tool_calls"] = m
                        .tool_calls
                        .iter()
                        .map(|c| {
                            let mut call = json!({ "id": c.id, "type": "function", "function": { "name": c.name, "arguments": c.arguments } });
                            // Gemini's own signature (kept only in Gemini requests: `cloud::openai_body`).
                            if let Some(s) = &c.thought_signature {
                                call["extra_content"] = json!({ "google": { "thought_signature": s } });
                            }
                            call
                        })
                        .collect();
                }
                // Claude's own blocks, for a Claude request (removed before any other is sent).
                if let Some(raw) = &m.provider_content {
                    v["_raw"] = raw.clone();
                }
                messages.push(v);
            }
            "tool" => {
                messages.push(json!({
                    "role": "tool",
                    "tool_call_id": m.tool_call_id,
                    "name": m.name,
                    "content": m.content,
                }));
                if !m.images.is_empty() && shows_tool_images(i) {
                    tool_images.push((messages.len() - 1, m.name.clone().unwrap_or_default(), m.images.clone()));
                }
            }
            "user" => messages.push(json!({ "role": "user", "content": format!("{}{}", m.content, sent_stamp(m)) })),
            _ => messages.push(json!({ "role": m.role, "content": m.content })),
        }
    }
    // The chat's context leads its first message, so everything before it (system message and
    // tools) reads the same in every chat of this agent. No user message: it joins the system one.
    let block = format!("{CONTEXT_OPEN}\n{context}\n{CONTEXT_CLOSE}");
    // Moved in and out (not copied: messages can hold images as base64).
    let mut request = json!({});
    request["messages"] = Value::Array(messages);
    if !request["messages"].as_array().is_some_and(|m| m.iter().skip(1).any(|m| m["role"] == "user")) {
        request["messages"][0]["content"] = json!(format!("{system}\n\n{context}"));
    }
    put_context_note(&mut request, &block);
    let Value::Array(mut messages) = request["messages"].take() else { unreachable!() };
    // Repeating task: recent results ride on this round's own message. Everything before it is
    // the same as last round's request, and within a round it stays fixed from step to step.
    if !recent_note.is_empty() {
        if let Some(last_user) = messages.iter_mut().rev().find(|m| m["role"] == "user") {
            match &mut last_user["content"] {
                Value::String(s) => s.push_str(&recent_note),
                Value::Array(parts) => parts.push(json!({ "type": "text", "text": recent_note.trim() })),
                _ => {}
            }
        }
    }
    // Last, so the notes above still land on the user's own messages.
    insert_tool_images(&mut messages, root, &conv.id, tool_images);

    let mut body = json!({
        "model": "local",
        "messages": messages,
        "stream": true,
        // Ask for token usage in the final chunk; the Context panel uses it.
        "stream_options": { "include_usage": true },
        "temperature": agent.temperature,
    });
    if !tools.is_empty() {
        body["tools"] = Value::Array(tools.to_vec());
    }
    // Reasoning effort, passed to the model's chat template. Qwen-style templates read
    // `enable_thinking`; gpt-oss-style templates read `reasoning_effort`. Others ignore both.
    match conv.effort.as_str() {
        "off" => body["chat_template_kwargs"] = json!({ "enable_thinking": false, "reasoning_effort": "low" }),
        e @ ("low" | "medium" | "high") => {
            body["chat_template_kwargs"] = json!({ "enable_thinking": true, "reasoning_effort": e })
        }
        _ => {}
    }
    // A thinking budget: when it's used up, llama-server ends the thinking and the model has to
    // answer. Without it, small models sometimes think until the context is full and never answer.
    let repeating = conv.schedule.as_ref().is_some_and(|s| s.active);
    body["reasoning_budget_tokens"] = json!(thinking_budget(&conv.effort, repeating, measured_speed(conv)));
    body
}

/// A fixed Reply style's values: (temperature, top-p, top-k, min-p). Keep in step with
/// `REPLY_STYLES` in the Settings page.
pub fn preset_values(preset: &str) -> Option<(f32, f32, u32, f32)> {
    match preset {
        // Coding, facts and tool calls: steady and repeatable.
        "precise" => Some((0.2, 0.9, 20, 0.05)),
        // Everyday chat.
        "balanced" => Some((0.7, 0.95, 40, 0.05)),
        // Brainstorming and writing: more varied.
        "creative" => Some((1.0, 0.95, 64, 0.05)),
        _ => None,
    }
}

/// Puts the Reply style's sampling values into a request (each request sets them, so they apply
/// at once, without reloading the model). `recommended`: what the loaded model's maker recommends,
/// from its file. Values not set here are llama-server's defaults.
fn apply_sampling(body: &mut Value, s: &crate::settings::Sampling, agent_temperature: f32, recommended: Option<crate::fit::RecommendedSampling>) {
    let rec = recommended.unwrap_or_default();
    let mut put = |key: &str, v: Option<Value>| match v {
        Some(v) => body[key] = v,
        None => {
            if let Some(o) = body.as_object_mut() {
                o.remove(key);
            }
        }
    };
    let f = |x: f32| Some(json!((x as f64 * 1000.0).round() / 1000.0));
    match (s.preset.as_str(), preset_values(&s.preset)) {
        (_, Some((temp, top_p, top_k, min_p))) => {
            put("temperature", f(temp));
            put("top_p", f(top_p));
            put("top_k", Some(json!(top_k)));
            put("min_p", f(min_p));
        }
        ("custom", _) => {
            put("temperature", f(s.temperature));
            put("top_p", f(s.top_p));
            put("top_k", Some(json!(s.top_k)));
            put("min_p", f(s.min_p));
            put("repeat_penalty", f(s.repeat_penalty));
            put("presence_penalty", f(s.presence_penalty));
        }
        // The model's maker's values; a model without them keeps the agent's temperature.
        ("model", _) if recommended.is_some() => {
            put("temperature", rec.temperature.map_or(f(agent_temperature), f));
            put("top_p", rec.top_p.and_then(f));
            put("top_k", rec.top_k.map(|k| json!(k)));
            put("min_p", rec.min_p.and_then(f));
            put("repeat_penalty", rec.repeat_penalty.and_then(f));
        }
        // "agent": the agent's temperature, the rest as the model recommends.
        _ => {
            put("temperature", f(agent_temperature));
            put("top_p", rec.top_p.and_then(f));
            put("top_k", rec.top_k.map(|k| json!(k)));
            put("min_p", rec.min_p.and_then(f));
        }
    }
}

/// Most of one attached file put into a request. The model's context is the real limit (see
/// `fit_to_context`, which shortens what doesn't fit); this only keeps huge files out of it.
const MAX_FILE_CHARS_SENT: usize = 400_000;

/// A user message's text with its attached files after it, each in a fenced block named after
/// the file. The question comes first, so a file too long for the context is what gets cut.
fn user_text(root: &std::path::Path, conversation_id: &str, m: &Message) -> String {
    let mut out = m.content.trim().to_string();
    for f in &m.files {
        let block = match store::read_file_attachment(root, conversation_id, &f.file) {
            Ok(text) => file_block(&f.name, &text),
            Err(_) => format!("[the attached file {} could not be loaded]", f.name),
        };
        if !out.is_empty() {
            out.push_str("\n\n");
        }
        out.push_str(&block);
    }
    out
}

/// An attached file for the model: its name, line count, and text in a fence longer than any
/// run of backticks inside it (Markdown files often have their own).
fn file_block(name: &str, text: &str) -> String {
    let mut end = text.len().min(MAX_FILE_CHARS_SENT);
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    let shown = text[..end].trim_end_matches(['\n', '\r']);
    let longest_run = shown.split(|c| c != '`').map(str::len).max().unwrap_or(0);
    let fence = "`".repeat((longest_run + 1).max(3));
    let lang = name
        .rsplit_once('.')
        .map(|(_, ext)| ext.to_ascii_lowercase())
        .filter(|e| e.len() <= 10 && e.chars().all(|c| c.is_ascii_alphanumeric()))
        .unwrap_or_default();
    let lines = text.lines().count();
    let rest = if end < text.len() {
        format!("\n[... the rest of the file ({} more bytes) was left out]", text.len() - end)
    } else {
        String::new()
    };
    format!("Attached file: {name} ({lines} lines)\n{fence}{lang}\n{shown}\n{fence}{rest}")
}

/// Tokens the model may spend thinking before it must answer. With the default or medium effort
/// it's also kept to about `THINKING_SECONDS` at the writing speed this chat has measured
/// (`tokens_per_second`): on a laptop writing 7 tokens/s, Qwen3 8B thought 810 tokens (almost
/// 2 minutes) before searching the web for a city's coordinates. High effort thinks as long as
/// it needs.
fn thinking_budget(effort: &str, repeating: bool, tokens_per_second: Option<f64>) -> i64 {
    let by_effort = match (effort, repeating) {
        ("off", _) => 0,
        ("low", _) => 1024,
        ("high", false) => 12_000,
        ("high", true) => 6_000,
        // Model default / medium: plenty for a chat, less for a round that's due again soon.
        (_, false) => 6_000,
        (_, true) => 2_000,
    };
    match (effort, tokens_per_second.filter(|t| *t > 0.0)) {
        ("off" | "high", _) | (_, None) => by_effort,
        (_, Some(tps)) => by_effort.min(((tps * THINKING_SECONDS) as i64).max(MIN_THINKING)),
    }
}

/// About how long a step may think with the default or medium effort, in seconds.
const THINKING_SECONDS: f64 = 45.0;
/// Never less than this, so a slow model still gets to think a little.
const MIN_THINKING: i64 = 256;

/// The writing speed of the chat's latest reply that reported one.
fn measured_speed(conv: &Conversation) -> Option<f64> {
    conv.messages.iter().rev().filter_map(|m| m.stats.as_ref()?.tokens_per_second).next()
}

/// Room for the reply (thinking included): what's left of the context after the prompt, kept a
/// little short so the reply can't run into the end, and capped so a runaway reply stops early.
fn reply_limit(n_ctx: usize, prompt_tokens: usize, repeating: bool) -> usize {
    let room = n_ctx.saturating_sub(prompt_tokens + 256);
    let cap = if repeating { 6_000 } else { 16_000 };
    room.min(cap).max(256)
}

/// The model has fallen into a loop: the last stretch of text already appeared several times
/// just before. Checked while streaming, so the reply is stopped instead of filling the context.
fn is_repeating(text: &str) -> bool {
    const TAIL: usize = 120;
    const WINDOW: usize = 6_000;
    if text.len() < TAIL * 6 {
        return false;
    }
    let mut start = text.len() - TAIL;
    while !text.is_char_boundary(start) {
        start -= 1;
    }
    let tail = &text[start..];
    if tail.trim().len() < 20 {
        return false; // whitespace or a short line repeated isn't a loop worth stopping
    }
    let mut from = text.len().saturating_sub(WINDOW);
    while !text.is_char_boundary(from) {
        from += 1;
    }
    text[from..].matches(tail).count() >= 4
}

/// Cuts a looping text back to just after the first copy of its repeated part.
fn trim_repetition(text: &str) -> String {
    const TAIL: usize = 120;
    let mut start = text.len().saturating_sub(TAIL);
    while !text.is_char_boundary(start) {
        start -= 1;
    }
    let tail = &text[start..];
    match text.find(tail) {
        Some(first) if first + tail.len() < text.len() => text[..first + tail.len()].to_string(),
        _ => text.to_string(),
    }
}

/// Parses llama-server's "request (N tokens) exceeds the available context size (M tokens)".
/// llama-server only says "Compute error." when the GPU fails running the model. On a Mac that
/// is almost always Metal running out of memory: the model plus its context needs more than the
/// share of RAM macOS gives the GPU. Adds the engine's own error lines and what to try.
fn explain_model_error(state: &AppState, n_ctx: usize, e: anyhow::Error) -> anyhow::Error {
    let text = format!("{e:#}");
    if context_full(&text) {
        return anyhow!(
            "{text} The conversation doesn't fit in the model's {n_ctx}-token context, even after shortening older \
             messages. Start a new chat for a new topic, or choose a larger Context size (or Auto) in Settings."
        );
    }
    if context_overflow(&text).is_some() {
        // Shortening the conversation didn't help: the instructions and tools alone are too big.
        return anyhow!(
            "{text}. The agent's instructions and tools don't fit in the model's {n_ctx}-token context. Each connector's \
             tools go with every message (GIMP's alone are about 22,000 tokens). On the Agents page, pick only the \
             connectors this agent needs, or choose a larger Context size (or Auto) in Settings."
        );
    }
    if !text.contains("Compute error") {
        return e;
    }
    let logs = state.engine.logs();
    // Last few lines matching any of `keys`, in log order.
    let pick = |keys: &[&str], n: usize| -> Vec<String> {
        let mut v: Vec<String> = logs
            .iter()
            .rev()
            .filter(|l| {
                let l = l.to_lowercase();
                keys.iter().any(|k| l.contains(k))
            })
            .take(n)
            .cloned()
            .collect();
        v.reverse();
        v
    };
    // The GPU's own reason (Metal prints it a few lines before llama.cpp's generic ones).
    let errors = pick(&["error", "failed", "memory", "command buffer", "status"], 10);
    // What llama-server set aside when loading, so it's clear how much memory the model needs.
    let memory = pick(
        &["recommendedmaxworkingsetsize", "model buffer size", "kv buffer size", "compute buffer size", "free memory"],
        8,
    );

    let joined = errors.join("\n").to_lowercase();
    let advice = if state.engine.safety_level() >= 3 {
        "AlienLink already retried with smaller batches, a 4,096-token context and finally the CPU only, and it still failed, \
         so this isn't a GPU limit: the model file may be damaged or not supported by this llama.cpp build. \
         Try another model, or reinstall the engine on the Models page."
            .to_string()
    } else if joined.contains("interactivity") || joined.contains("timeout") || joined.contains("timed out") {
        "macOS stopped a GPU job that ran too long while the screen needed the GPU. Add `-ub 256` to Extra llama-server \
         arguments in Settings to process the prompt in smaller pieces, then load the model again."
            .to_string()
    } else {
        format!(
            "The GPU couldn't run this model, usually because the model and its {n_ctx}-token context don't fit in GPU memory. \
             Try a smaller model or quantization, or lower Context size in Settings, then load the model again. \
             Also quit anything else using a lot of memory."
        )
    };
    let mut out = format!("{text} {advice}");
    if !errors.is_empty() {
        out.push_str(&format!("\n\nEngine log:\n{}", errors.join("\n")));
    }
    if !memory.is_empty() {
        out.push_str(&format!("\n\nMemory at load:\n{}", memory.join("\n")));
    }
    anyhow!(out)
}

/// For a repeating task: index of the first message to send in full, the start of the
/// second-to-last round (0 = send everything). Always at a user message, so no tool result is
/// separated from the call it answers.
fn repeating_task_window(conv: &Conversation) -> usize {
    if !conv.schedule.as_ref().is_some_and(|s| s.active) {
        return 0;
    }
    let rounds: Vec<usize> = conv
        .messages
        .iter()
        .enumerate()
        .filter(|(_, m)| m.role == "user" && crate::schedule::is_round_prompt(&m.content))
        .map(|(i, _)| i)
        .collect();
    if rounds.len() < 2 { 0 } else { rounds[rounds.len() - 2] }
}

/// llama-server ran out of room in its KV cache while working ("Context size has been exceeded").
fn context_full(msg: &str) -> bool {
    msg.contains("Context size has been exceeded") || msg.contains("exceed_context_size")
}

fn context_overflow(msg: &str) -> Option<(u64, u64)> {
    static RE: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
        regex::Regex::new(r"\((\d+) tokens\) exceeds the available context size \((\d+) tokens\)").unwrap()
    });
    let c = RE.captures(msg)?;
    Some((c[1].parse().ok()?, c[2].parse().ok()?))
}

/// Rough token count for a request body: about 3 characters per token, which errs on the high
/// side for English and code so we trim a little early rather than overflow.
fn estimate_tokens(body: &Value) -> usize {
    approx_chars(body) / 3
}

/// Characters an image is counted as (about 1,000 tokens), instead of its base64 length.
const IMAGE_CHARS: usize = 3000;

/// JSON length of `v`, except that `data:image/...` URLs count as IMAGE_CHARS, since the model
/// sees an image as a fixed number of tokens, not as its base64 text.
fn approx_chars(v: &Value) -> usize {
    match v {
        Value::String(s) if s.starts_with("data:image/") => IMAGE_CHARS,
        Value::String(s) => s.len() + 2,
        Value::Array(a) => a.iter().map(approx_chars).sum::<usize>() + a.len() + 1,
        Value::Object(o) => o.iter().map(|(k, v)| k.len() + 3 + approx_chars(v)).sum::<usize>() + o.len() + 1,
        other => other.to_string().len(),
    }
}

/// True when the request includes at least one image.
fn request_has_images(body: &Value) -> bool {
    body["messages"].as_array().is_some_and(|msgs| {
        msgs.iter().any(|m| {
            m["content"].as_array().is_some_and(|parts| parts.iter().any(|p| p["type"] == "image_url"))
        })
    })
}

/// The context note leading a request's first user message (see `build_request`), if any.
fn context_note(body: &Value) -> Option<String> {
    let first = body["messages"].as_array()?.iter().skip(1).find(|m| m["role"] == "user")?;
    let text = match &first["content"] {
        Value::String(s) => s.as_str(),
        Value::Array(parts) => parts.first()?["text"].as_str()?,
        _ => return None,
    };
    let end = text.strip_prefix(CONTEXT_OPEN)?.find(CONTEXT_CLOSE)? + CONTEXT_OPEN.len() + CONTEXT_CLOSE.len();
    Some(text[..end].to_string())
}

/// Puts the context note at the start of the request's first user message, unless it's there.
/// A message with images gets it at the start of its text (its first part), or as a text part
/// of its own when it has no text.
fn put_context_note(body: &mut Value, note: &str) {
    let Some(first) = body["messages"].as_array_mut().and_then(|m| m.iter_mut().skip(1).find(|m| m["role"] == "user")) else {
        return;
    };
    let lead = |s: &str| if s.is_empty() { note.to_string() } else { format!("{note}\n\n{s}") };
    match &mut first["content"] {
        Value::String(s) if !s.starts_with(CONTEXT_OPEN) => *s = lead(s),
        Value::Array(parts) => match parts.first_mut().and_then(|p| p.get_mut("text")) {
            Some(Value::String(t)) if t.starts_with(CONTEXT_OPEN) => {}
            Some(Value::String(t)) => *t = lead(t),
            _ => parts.insert(0, json!({ "type": "text", "text": note })),
        },
        _ => {}
    }
}

/// A message's own text, after the chat's context note if one leads it.
fn after_context(text: &str) -> &str {
    match text.strip_prefix(CONTEXT_OPEN).and_then(|t| t.find(CONTEXT_CLOSE).map(|i| (t, i))) {
        Some((t, i)) => t[i + CONTEXT_CLOSE.len()..].trim_start_matches('\n'),
        None => text,
    }
}

/// Shrinks the request until it fits in `n_ctx` tokens, leaving room for the reply.
/// Only the request is changed; the saved conversation keeps everything.
/// 1. Shorten old tool outputs. 2. Drop the oldest whole turns. 3. Cut the largest remaining message.
fn fit_to_context(mut body: Value, n_ctx: usize) -> (Value, bool) {
    let reserve = (n_ctx / 4).clamp(1024, 8192);
    let limit = n_ctx.saturating_sub(reserve).max(512);
    if estimate_tokens(&body) <= limit {
        return (body, false);
    }
    const NOTE: &str = "\n[... shortened to fit the model's context window]";

    // 1. Old tool results (keep the last few messages intact).
    let len = body["messages"].as_array().map_or(0, Vec::len);
    for i in 1..len.saturating_sub(4) {
        if estimate_tokens(&body) <= limit {
            return (body, true);
        }
        let m = &mut body["messages"][i];
        if m["role"] == "tool" {
            if let Some(text) = m["content"].as_str().filter(|t| t.len() > 600) {
                let keep: String = text.chars().take(400).collect();
                m["content"] = Value::String(keep + NOTE);
            }
        }
    }

    // 2. Whole turns from the start, always cutting just before a user message so no tool result
    //    loses the assistant call it answers.
    let mut dropped = false;
    // The chat's context note leads the first message; it moves to whichever message comes first now.
    let note = context_note(&body);
    while estimate_tokens(&body) > limit {
        let msgs = body["messages"].as_array_mut().expect("messages");
        let Some(next_user) = msgs.iter().enumerate().skip(2).find(|(_, m)| m["role"] == "user" && !is_tool_images(m)).map(|(i, _)| i) else {
            break;
        };
        msgs.drain(1..next_user);
        dropped = true;
    }
    if let (true, Some(note)) = (dropped, &note) {
        put_context_note(&mut body, note);
    }
    if dropped {
        if let Some(sys) = body["messages"][0]["content"].as_str() {
            body["messages"][0]["content"] =
                Value::String(format!("{sys}\n\n[Earlier parts of this conversation were left out to fit the context window.]"));
        }
    }

    // 3. Still too big: cut the largest message down, from its end. Never into the chat's context note
    //    (step 2 can move it onto the newest message, and cutting the note's message to its first
    //    200 characters once left the model only "generate spla" of the user's request). The newest
    //    user message, the one to answer, is cut only when it's long, such as a pasted log or an
    //    attached file; a short request goes whole, and if even that doesn't fit, llama-server
    //    refuses it and `explain_model_error` says so.
    const MIN_KEEP: usize = 200;
    const SHORT_REQUEST: usize = 2000;
    for _ in 0..4 {
        let over = estimate_tokens(&body).saturating_sub(limit);
        if over == 0 {
            break;
        }
        let msgs = body["messages"].as_array_mut().expect("messages");
        let newest_user = msgs.iter().rposition(|m| m["role"] == "user" && !is_tool_images(m));
        // The largest text that can still shrink: a message's content, or the text part of one that
        // also has images. `start` is where its own text begins, after any context note.
        let Some((idx, part, start, own)) = msgs
            .iter()
            .enumerate()
            .skip(1)
            .filter_map(|(i, m)| {
                let (part, text) = match m["content"].as_str() {
                    Some(s) => (None, s),
                    None => m["content"].as_array()?.iter().enumerate().find_map(|(j, p)| p["text"].as_str().map(|s| (Some(j), s)))?,
                };
                let own = after_context(text).len();
                let floor = if Some(i) == newest_user { SHORT_REQUEST } else { MIN_KEEP + NOTE.len() };
                (own > floor).then_some((i, part, text.len() - own, own))
            })
            .max_by_key(|&(_, _, _, own)| own)
        else {
            break;
        };
        let slot = match part {
            Some(j) => &mut msgs[idx]["content"][j]["text"],
            None => &mut msgs[idx]["content"],
        };
        let keep = own.saturating_sub(over * 3 + NOTE.len()).max(MIN_KEEP);
        let text = slot.as_str().unwrap_or_default();
        let mut end = (start + keep).min(text.len());
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        *slot = Value::String(format!("{}{NOTE}", &text[..end]));
    }
    (body, true)
}

#[derive(Default)]
struct Reply {
    content: String,
    reasoning: String,
    tool_calls: Vec<ToolCall>,
    stats: Stats,
    /// Full prompt size in tokens, including cached tokens, when the server reports it.
    prompt_total: Option<u64>,
    /// The model stopped because the context window was full (finish_reason "length").
    truncated: bool,
    /// The model fell into a loop (repeating itself) and the reply was stopped.
    looped: bool,
    /// The model wrote no answer and called no tool (only thinking, or nothing at all).
    no_answer: bool,
    /// Claude's answer as its content blocks, saved with the message (see `Message::provider_content`).
    provider_content: Option<Value>,
    /// "model · service" when a backup cloud service answered instead of the main one.
    served_by: Option<String>,
    /// Services skipped or switched away from on the way, and why (saved with the message).
    warnings: Vec<String>,
}

const LOOP_NOTE: &str = "\n\n_[The model started repeating itself, so the reply was stopped.]_";

/// Added to a reply that ran into the end of the context window.
const CUT_OFF_NOTE: &str = "\n\n_[The reply was cut off: the model's context window is full. Older messages are \
    shortened on the next step; start a new chat if it keeps happening.]_";

/// A reply that hit the context limit: keeps what was written, drops tool calls whose
/// arguments were cut off mid-way (they'd fail), and says so in the reply.
fn handle_cut_off(reply: &mut Reply) {
    if reply.looped {
        reply.content = trim_repetition(&reply.content);
        reply.reasoning = trim_repetition(&reply.reasoning);
    }
    if reply.truncated || reply.looped {
        reply.tool_calls.retain(|c| {
            let args = if c.arguments.trim().is_empty() { "{}" } else { c.arguments.as_str() };
            serde_json::from_str::<Value>(args).is_ok()
        });
    }
    reply.no_answer = reply.content.trim().is_empty() && reply.tool_calls.is_empty();
    if reply.no_answer {
        return; // the caller asks again; a note alone isn't an answer
    }
    if reply.looped {
        reply.content.push_str(LOOP_NOTE);
    } else if reply.truncated {
        reply.content.push_str(CUT_OFF_NOTE);
    }
}

/// Splits the request's token use into parts for the Context panel. Each part is measured in
/// characters, then all parts are scaled so they sum to the prompt size the server reported.
fn context_stats(body: &Value, n_ctx: u64, prompt_total: Option<u64>, completion: Option<u64>, trimmed: bool) -> store::ContextStats {
    let chars = |v: &Value| approx_chars(v) as f64;
    let msgs = body["messages"].as_array().cloned().unwrap_or_default();
    let system = msgs.first().map(chars).unwrap_or(0.0);
    let history: f64 = msgs.iter().skip(1).map(chars).sum();
    let (mut mcp, mut builtin) = (0.0, 0.0);
    for t in body["tools"].as_array().into_iter().flatten() {
        let is_mcp = t.pointer("/function/name").and_then(Value::as_str).is_some_and(|n| n.starts_with("mcp__"));
        if is_mcp { mcp += chars(t) } else { builtin += chars(t) }
    }
    let total_chars = (system + history + mcp + builtin).max(1.0);
    let prompt = prompt_total.map(|p| p as f64).unwrap_or(total_chars / 3.0);
    let scale = prompt / total_chars;
    store::ContextStats {
        n_ctx,
        system_prompt: (system * scale).round() as u64,
        tools: (builtin * scale).round() as u64,
        mcp_tools: (mcp * scale).round() as u64,
        messages: (history * scale).round() as u64 + completion.unwrap_or(0),
        exact: prompt_total.is_some(),
        trimmed,
        updated_at: now_ms(),
    }
}

/// The request without Claude's saved blocks (`_raw`), for everything but Claude.
fn without_raw(body: &Value) -> Value {
    let mut body = body.clone();
    for m in body.get_mut("messages").and_then(Value::as_array_mut).into_iter().flatten() {
        if let Some(o) = m.as_object_mut() {
            o.remove("_raw");
        }
        // Gemini's signatures are for Gemini only.
        for c in m.get_mut("tool_calls").and_then(Value::as_array_mut).into_iter().flatten() {
            if let Some(o) = c.as_object_mut() {
                o.remove("extra_content");
            }
        }
    }
    body
}

/// The `Retry-After` header (seconds), when an answer has one.
fn retry_after(resp: &reqwest::Response) -> Option<String> {
    resp.headers().get(reqwest::header::RETRY_AFTER).and_then(|v| v.to_str().ok()).map(String::from)
}

/// A cloud service's "not now" answer (out of quota, rate-limited, overloaded) as an
/// [`crate::cloud::OutOfQuota`] error, so `stream_with_backups` can move on to the next service.
fn out_of_quota(target: &crate::engine::ChatTarget, status: reqwest::StatusCode, retry_after: Option<&str>, text: &str) -> anyhow::Result<()> {
    if let (Some(provider), Some(wait)) = (target.provider, crate::cloud::quota_wait(status.as_u16(), retry_after, text)) {
        let reason = crate::cloud::quota_reason(status.as_u16(), text);
        return Err(anyhow::Error::new(crate::cloud::OutOfQuota { provider, wait, reason, message: error_message(text) }));
    }
    Ok(())
}

/// Sends a chat step to the main engine or cloud service and, when a cloud service is out of
/// quota, rate-limiting or overloaded, to its backups in order (Settings › Engine): the one that
/// ran out is left out for as long as it asked (or a minute to an hour), and the chat says which
/// service took over. Other errors are returned as they are.
/// [`stream_chain`] for a chat step, switchable: when the chat is switched to another service in
/// the message box while the request waits (`AppState::switches`), that request is dropped and
/// the step goes to the newly chosen service at once.
#[allow(clippy::too_many_arguments)]
async fn stream_with_backups(
    state: &AppState,
    app: &AppHandle,
    base: &str,
    body: &Value,
    events: &Events,
    cancel: &CancellationToken,
    conversation_id: &str,
    mut prefer: Option<String>,
) -> anyhow::Result<Reply> {
    loop {
        let switch = cancel.child_token();
        state.switches.lock().unwrap().insert(conversation_id.to_string(), switch.clone());
        let result = stream_chain(state, app, base, body, events, &switch, prefer.as_deref()).await;
        state.switches.lock().unwrap().remove(conversation_id);
        if !switch.is_cancelled() || cancel.is_cancelled() {
            return result;
        }
        // Switched: the choice was saved before the signal.
        prefer = store::load_conversation(&state.conversations_dir(), conversation_id)?.service;
        let name = match prefer.as_deref() {
            Some(THIS_COMPUTER) => "this computer".to_string(),
            Some(id) => state.engine.chat_targets(base).into_iter().find(|t| t.id() == id).map_or_else(|| id.to_string(), |t| t.name),
            None => "the main service".to_string(),
        };
        let _ = events.send(AgentEvent::Status { message: format!("Switching to {name}…") });
    }
}

async fn stream_chain(
    state: &AppState,
    app: &AppHandle,
    base: &str,
    body: &Value,
    events: &Events,
    cancel: &CancellationToken,
    prefer: Option<&str>,
) -> anyhow::Result<Reply> {
    // This chat set to this computer's own model.
    if prefer == Some(THIS_COMPUTER) {
        return answer_on_this_computer(state, app, body, events, cancel).await;
    }
    let local_backup = state.engine.external().is_some_and(|e| e.local_backup && e.provider.is_some());
    let mut targets = state.engine.chat_targets(base);
    // The service this chat chose goes first, even while it's waiting; the rest follow as backups.
    let chosen = prefer.and_then(|p| targets.iter().position(|t| t.id() == p));
    if let Some(pos) = chosen {
        let t = targets.remove(pos);
        targets.insert(0, t);
    }
    // With this computer's model as the last backup, services still waiting aren't asked again:
    // the model here answers instead.
    // Shown with the reply: every service skipped or given up on, and why.
    let mut warnings: Vec<String> = Vec::new();
    if local_backup {
        let first = targets.first().map(|t| t.id());
        targets.retain(|t| {
            let keep = (chosen.is_some() && Some(t.id()) == first) || !state.engine.is_waiting(&t.id());
            if !keep {
                warnings.push(skipped_warning(state, t));
            }
            keep
        });
    }
    let mut why: Vec<String> = Vec::new();
    // Says what's happening when a backup takes over.
    let moving_on = |i: usize, what: String| {
        if let Some(next) = targets.get(i + 1) {
            let _ = events.send(AgentEvent::Status { message: format!("{what}. Switching to {}…", next.name) });
        }
    };
    for (i, target) in targets.iter().enumerate() {
        let mut body = body.clone();
        if target.backup {
            // Its own model: as set, else picked now from what it lists.
            match backup_model(state, target).await {
                Ok(model) => body["model"] = json!(model),
                Err(e) => {
                    let why_not = crate::cloud::hide_keys(&format!("{} isn't available: {e:#}", target.name));
                    state.engine.wait_for_because(&target.id(), std::time::Duration::from_secs(60), why_not.clone());
                    moving_on(i, format!("{} isn't available", target.name));
                    warnings.push(crate::util::truncate(&why_not, 240));
                    why.push(format!("{}: {e:#}", target.name));
                    continue;
                }
            }
            // A program on this computer holds less than a cloud model: fitted to its context.
            if let Some(ctx) = target.ctx {
                let ctx = ctx as usize;
                let (mut fitted, trimmed) = fit_to_context(body, ctx);
                fitted["max_tokens"] = json!(reply_limit(ctx, estimate_tokens(&fitted), false));
                if trimmed {
                    let _ = events.send(AgentEvent::Status { message: format!("Older messages were shortened to fit {}…", target.name) });
                }
                body = fitted;
            }
        }
        match stream_completion(&state.http, target, &body, events, cancel).await {
            Ok(mut reply) => {
                // Name what answered when it wasn't the main service.
                if target.backup {
                    let model = body["model"].as_str().unwrap_or_default();
                    reply.served_by = Some(format!("{model} · {}", target.name));
                }
                // The main service, put last while it waits after an earlier refusal, was passed over.
                for later in targets.iter().skip(i + 1).filter(|t| !t.backup && state.engine.is_waiting(&t.id())) {
                    warnings.insert(0, skipped_warning(state, later));
                }
                if !warnings.is_empty() && !cancel.is_cancelled() {
                    warnings.push(format!("Answered by {} instead.", target.name));
                }
                reply.warnings = warnings;
                return Ok(reply);
            }
            // A program on this computer that isn't running: left out for a minute.
            Err(e) if target.program.is_some() && cant_connect(&e) => {
                state.engine.wait_for_because(&target.id(), std::time::Duration::from_secs(60), format!("{} isn't running", target.name));
                moving_on(i, format!("{} isn't running", target.name));
                warnings.push(format!("{} isn't running, so it was skipped for a minute.", target.name));
                why.push(format!("{} isn't running", target.name));
            }
            Err(e) => match e.downcast::<crate::cloud::OutOfQuota>() {
                Ok(q) => {
                    state.engine.wait_for_because(&target.id(), q.wait, q.to_string());
                    let _ = app.emit("engine-status", state.engine.status());
                    moving_on(i, q.summary());
                    warnings.push(crate::util::truncate(&format!("{}: {}", q.summary(), q.message), 240));
                    why.push(q.to_string());
                }
                Err(e) => return Err(e),
            },
        }
    }
    if local_backup && !cancel.is_cancelled() {
        let mut reply = answer_on_this_computer(state, app, body, events, cancel).await?;
        warnings.push("Every cloud service was out of quota or busy, so the model on this computer answered.".into());
        reply.warnings = warnings;
        return Ok(reply);
    }
    bail!(
        "Every cloud service is out of quota or busy right now. Add a backup service in Settings › Engine, or try again \
         later.\n{}",
        why.join("\n")
    )
}

/// "Google Gemini was skipped: … back at 14:05", for a service left out because it's still
/// waiting after an earlier refusal.
fn skipped_warning(state: &AppState, target: &crate::engine::ChatTarget) -> String {
    let note = state.engine.waiting_note(&target.id()).unwrap_or_else(|| "it turned requests away a moment ago".into());
    crate::util::truncate(&format!("{} was skipped: {note}", target.name), 240)
}

/// A chat set to AlienLink's own model on this computer (`Conversation::service`).
pub const THIS_COMPUTER: &str = "this-computer";

/// The model a backup uses: the one set for it, else a cloud service's default or newest model
/// (`cloud::auto_model`), or the first a program on this computer lists. Fails when it can't be
/// reached or offers nothing.
async fn backup_model(state: &AppState, target: &crate::engine::ChatTarget) -> anyhow::Result<String> {
    if let Some(m) = &target.model {
        return Ok(m.clone());
    }
    let ext = crate::engine::External {
        url: target.program.clone().unwrap_or_default(),
        api_key: target.api_key.clone(),
        provider: target.provider,
        ..Default::default()
    };
    let (ids, _) = crate::engine::check_external(&state.http, &ext).await?;
    let picked = match target.provider {
        Some(p) => crate::cloud::auto_model(p, &ids),
        None => ids.into_iter().next(),
    };
    picked.ok_or_else(|| anyhow!("it lists no model to use; set one in Settings › Engine"))
}

/// Whether an error is "nothing answered at that address" (a program that isn't running).
fn cant_connect(e: &anyhow::Error) -> bool {
    e.chain().any(|c| c.downcast_ref::<reqwest::Error>().is_some_and(|r| r.is_connect() || r.is_timeout()))
}

/// The last backup: every cloud service is out of quota or busy, so AlienLink's own model answers
/// (loaded now if it isn't, and kept loaded until a cloud service can answer again). The
/// conversation is fitted to its context, usually much smaller than a cloud model's, and pictures
/// are left out when it can't see them.
async fn answer_on_this_computer(state: &AppState, app: &AppHandle, body: &Value, events: &Events, cancel: &CancellationToken) -> anyhow::Result<Reply> {
    let message = if state.engine.local_base_url().is_some() {
        "Every cloud service is out of quota or busy. Answering with the model on this computer…"
    } else {
        "Every cloud service is out of quota or busy. Loading the model on this computer…"
    };
    let _ = events.send(AgentEvent::Status { message: message.into() });
    let url = crate::engine::ensure_local_backup(state, app).await?;
    let _ = app.emit("engine-status", state.engine.status());
    let _ = events.send(AgentEvent::Status { message: "Thinking…".into() });
    let target = crate::engine::ChatTarget::local(format!("{url}/v1"), state.engine.local_api_key(), "this computer".into());
    let n_ctx = state.engine.local_ctx().unwrap_or(crate::fit::FALLBACK_CTX).max(2048) as usize;
    let (mut fitted, trimmed) = fit_to_context(body.clone(), n_ctx);
    if trimmed {
        let _ = events.send(AgentEvent::Status { message: "Older messages were shortened to fit this computer's model…".into() });
    }
    fitted["max_tokens"] = json!(reply_limit(n_ctx, estimate_tokens(&fitted), false));
    if state.engine.local_vision() == Some(false) {
        drop_tool_images(&mut fitted);
        if request_has_images(&fitted) {
            bail!("Every cloud service is out of quota, and the model on this computer can't see the pictures in this chat.");
        }
    }
    let mut reply = stream_completion(&state.http, &target, &fitted, events, cancel).await?;
    let model = state.engine.local_model().unwrap_or_default();
    let name = model.rsplit('/').next().unwrap_or(&model).trim_end_matches(".gguf");
    reply.served_by = Some(format!("{name} · this computer"));
    Ok(reply)
}

/// An error answer's message (OpenAI-style `{error: {message}}`, or Gemini's list of those).
fn error_message(text: &str) -> String {
    let message = serde_json::from_str::<Value>(text)
        .ok()
        .and_then(|v| ["/error/message", "/0/error/message"].iter().find_map(|p| v.pointer(p)?.as_str().map(String::from)))
        .unwrap_or_else(|| text.to_string());
    // A key pasted as a model name comes back in "the model `…` does not exist": never shown.
    crate::cloud::hide_keys(&message)
}

/// Waits before asking a briefly overloaded cloud service again (see `overloaded`).
const BUSY_RETRIES: [std::time::Duration; 2] = [std::time::Duration::from_secs(3), std::time::Duration::from_secs(8)];

/// A "too busy right now" answer worth asking again in a few seconds: 503 / 529 (overloaded,
/// "high demand"), or a 429 that isn't about quota, credit or a daily limit.
fn overloaded(status: u16, body: &str) -> bool {
    let l = body.to_lowercase();
    let lasting = ["quota", "credit", "billing", "balance", "per day", "daily", "free tier", "free_tier"].iter().any(|w| l.contains(w));
    match status {
        503 | 529 => !lasting,
        429 => !lasting && (l.contains("high demand") || l.contains("overloaded") || l.contains("try again")),
        _ => false,
    }
}

async fn stream_completion(
    http: &reqwest::Client,
    target: &crate::engine::ChatTarget,
    body: &Value,
    events: &Events,
    cancel: &CancellationToken,
) -> anyhow::Result<Reply> {
    use crate::engine::ChatApi;
    if target.api == ChatApi::Anthropic {
        return stream_anthropic(http, target, body, events, cancel).await;
    }
    let who = target.provider.map_or("the model engine", |p| p.name);
    let mut body = match (target.api, target.provider) {
        (ChatApi::OpenAiCloud, Some(p)) => crate::cloud::openai_body(body, p),
        _ => without_raw(body),
    };
    // From sending to the first word, and from there to the end: llama-server reports its own
    // times; a cloud service doesn't, so these are measured here (the message shows them).
    let sent_at = std::time::Instant::now();
    let mut first_token: Option<std::time::Instant> = None;
    // A cloud model that refuses an optional field (temperature on a reasoning model, say): send
    // the request again without it.
    let mut retries = 0;
    let mut busy_tries = 0;
    let resp = loop {
        // Waiting for the answer to begin can be long (a cloud model thinking): Stop, or a switch
        // to another service, ends the wait.
        let sending = http.post(&target.url).bearer_auth(&target.api_key).json(&body).send();
        let resp = tokio::select! {
            r = sending => r.with_context(|| format!("couldn't reach {who} at {}", target.url))?,
            _ = cancel.cancelled() => return Ok(Reply::default()),
        };
        if resp.status().is_success() {
            break resp;
        }
        let status = resp.status();
        let retry_after = retry_after(&resp);
        let text = resp.text().await.unwrap_or_default();
        if status == reqwest::StatusCode::BAD_REQUEST && target.api == ChatApi::OpenAiCloud && retries < 3 {
            if let Ok(v) = serde_json::from_str::<Value>(&text) {
                if crate::cloud::drop_rejected_field(&mut body, &v) || crate::cloud::flatten_if_text_only(&mut body, &v) {
                    retries += 1;
                    continue;
                }
            }
        }
        // Overloaded for a moment (Gemini's 503 "high demand", 529): asked again after a few
        // seconds, twice, before moving on to the next service. Stop ends the wait.
        if let Some(p) = target.provider.filter(|_| busy_tries < BUSY_RETRIES.len() && overloaded(status.as_u16(), &text)) {
            let wait = BUSY_RETRIES[busy_tries];
            busy_tries += 1;
            let _ = events.send(AgentEvent::Status { message: format!("{} is busy; asking again in {} s…", p.name, wait.as_secs()) });
            tokio::select! {
                _ = tokio::time::sleep(wait) => continue,
                _ = cancel.cancelled() => return Ok(Reply::default()),
            }
        }
        out_of_quota(target, status, retry_after.as_deref(), &text)?;
        let who = target.provider.map_or_else(|| "the model engine".to_string(), |p| p.name.to_string());
        bail!("{who} returned {status}: {}", error_message(&text));
    };

    let mut reply = Reply::default();
    let mut calls: BTreeMap<u64, ToolCall> = BTreeMap::new();
    let mut stream = resp.bytes_stream();
    let mut buf: Vec<u8> = Vec::new();
    // Text length when the loop check last ran (checking every few hundred characters is enough).
    let mut checked = 0usize;

    'outer: loop {
        let chunk = tokio::select! {
            c = stream.next() => c,
            _ = cancel.cancelled() => break,
        };
        let Some(chunk) = chunk else { break };
        buf.extend_from_slice(&chunk?);
        while let Some(pos) = buf.iter().position(|b| *b == b'\n') {
            let line: Vec<u8> = buf.drain(..=pos).collect();
            let line = String::from_utf8_lossy(&line);
            let Some(data) = line.trim().strip_prefix("data:") else { continue };
            let data = data.trim();
            if data == "[DONE]" {
                break 'outer;
            }
            let Ok(v) = serde_json::from_str::<Value>(data) else { continue };
            if let Some(err) = v.get("error") {
                bail!("model error: {}", err.get("message").and_then(Value::as_str).unwrap_or("unknown"));
            }
            if let Some(t) = v.get("timings") {
                reply.stats.tokens_per_second = t.get("predicted_per_second").and_then(Value::as_f64);
                reply.stats.prompt_tokens = t.get("prompt_n").and_then(Value::as_u64);
                reply.stats.completion_tokens = t.get("predicted_n").and_then(Value::as_u64);
                reply.stats.prompt_ms = t.get("prompt_ms").and_then(Value::as_f64);
                reply.stats.gen_ms = t.get("predicted_ms").and_then(Value::as_f64);
                // prompt_n only counts tokens not served from the cache; cache_n holds the rest.
                if reply.prompt_total.is_none() {
                    if let (Some(p), Some(c)) = (t.get("prompt_n").and_then(Value::as_u64), t.get("cache_n").and_then(Value::as_u64)) {
                        reply.prompt_total = Some(p + c);
                    }
                }
            }
            if let Some(p) = v.pointer("/usage/prompt_tokens").and_then(Value::as_u64) {
                reply.prompt_total = Some(p);
            }
            if let Some(n) = v.pointer("/usage/completion_tokens").and_then(Value::as_u64) {
                reply.stats.completion_tokens.get_or_insert(n);
            }
            if v.pointer("/choices/0/finish_reason").and_then(Value::as_str) == Some("length") {
                reply.truncated = true;
            }
            let Some(delta) = v.pointer("/choices/0/delta") else { continue };
            if ["reasoning_content", "content", "tool_calls"].iter().any(|k| delta.get(*k).is_some_and(|x| !x.is_null() && x != "")) {
                first_token.get_or_insert_with(std::time::Instant::now);
            }
            if let Some(t) = delta.get("reasoning_content").and_then(Value::as_str).filter(|t| !t.is_empty()) {
                reply.reasoning.push_str(t);
                let _ = events.send(AgentEvent::ReasoningDelta { text: t.into() });
            }
            if let Some(t) = delta.get("content").and_then(Value::as_str).filter(|t| !t.is_empty()) {
                reply.content.push_str(t);
                let _ = events.send(AgentEvent::TextDelta { text: t.into() });
            }
            let written = reply.content.len() + reply.reasoning.len();
            if written >= checked + 400 {
                checked = written;
                if is_repeating(&reply.content) || is_repeating(&reply.reasoning) {
                    // Closing the stream makes llama-server stop generating.
                    reply.looped = true;
                    break 'outer;
                }
            }
            for tc in delta.get("tool_calls").and_then(Value::as_array).into_iter().flatten() {
                let idx = tc.get("index").and_then(Value::as_u64).unwrap_or(0);
                let entry = calls.entry(idx).or_default();
                if let Some(id) = tc.get("id").and_then(Value::as_str) {
                    entry.id = id.into();
                }
                if let Some(n) = tc.pointer("/function/name").and_then(Value::as_str) {
                    entry.name.push_str(n);
                }
                if let Some(a) = tc.pointer("/function/arguments").and_then(Value::as_str) {
                    entry.arguments.push_str(a);
                }
                // Gemini 3's signature for the call, sent back with it later.
                if let Some(s) = tc.pointer("/extra_content/google/thought_signature").and_then(Value::as_str) {
                    entry.thought_signature = Some(s.to_string());
                }
            }
        }
    }
    reply.tool_calls = calls.into_values().filter(|c| !c.name.is_empty()).collect();
    // Without llama-server's own times: measured here (see `cloud_timing`).
    if reply.stats.gen_ms.is_none() {
        cloud_timing(&mut reply.stats, sent_at, first_token);
        reply.stats.prompt_tokens = reply.stats.prompt_tokens.or(reply.prompt_total);
    }
    handle_cut_off(&mut reply);
    Ok(reply)
}

/// Times for an answer from a cloud service or another program, which don't report their own:
/// the wait before the first word ("read", which includes thinking it doesn't show) and the
/// writing after it. Many services send a short answer in one piece; then the split means
/// nothing ("wrote 53 in 0.0 s, 1610 tok/s"), so the whole request counts as writing.
/// Speed is the tokens written over the time they took.
fn cloud_timing(stats: &mut Stats, sent_at: std::time::Instant, first_token: Option<std::time::Instant>) {
    let total = sent_at.elapsed().as_secs_f64();
    let writing = first_token.map(|f| f.elapsed().as_secs_f64());
    match writing {
        Some(w) if w >= 0.3 => {
            stats.prompt_ms = Some((total - w) * 1000.0);
            stats.gen_ms = Some(w * 1000.0);
        }
        _ => {
            stats.prompt_ms = None;
            stats.gen_ms = Some(total * 1000.0);
        }
    }
    stats.tokens_per_second = match (stats.completion_tokens, stats.gen_ms) {
        (Some(n), Some(ms)) if ms > 0.0 && n > 0 => Some(n as f64 / (ms / 1000.0)),
        _ => None,
    };
}

/// Added to a turn Claude declined (and no fallback model answered).
const REFUSAL_NOTE: &str = "_[Claude declined this request. Rephrase it, or use another model.]_";

/// A chat step through Claude (Anthropic's Messages API): the request translated by
/// `cloud::anthropic_body`, the streamed answer shown as it arrives (text, and summarized thinking
/// in the reasoning panel), and its content blocks kept so the next request sends them back.
async fn stream_anthropic(
    http: &reqwest::Client,
    target: &crate::engine::ChatTarget,
    body: &Value,
    events: &Events,
    cancel: &CancellationToken,
) -> anyhow::Result<Reply> {
    let (request, betas) = crate::cloud::anthropic_body(body);
    let mut req = http
        .post(&target.url)
        .header("x-api-key", &target.api_key)
        .header("anthropic-version", crate::cloud::ANTHROPIC_VERSION)
        .json(&request);
    if !betas.is_empty() {
        req = req.header("anthropic-beta", betas.join(","));
    }
    let sent_at = std::time::Instant::now();
    let resp = tokio::select! {
        r = req.send() => r.context("couldn't reach Claude (Anthropic); check the internet connection")?,
        _ = cancel.cancelled() => return Ok(Reply::default()),
    };
    if !resp.status().is_success() {
        let status = resp.status();
        let retry_after = retry_after(&resp);
        let text = resp.text().await.unwrap_or_default();
        out_of_quota(target, status, retry_after.as_deref(), &text)?;
        bail!("Claude (Anthropic) returned {status}: {}", error_message(&text));
    }

    let mut reply = Reply::default();
    let mut parser = crate::cloud::AnthropicStream::default();
    let mut stream = resp.bytes_stream();
    let mut buf: Vec<u8> = Vec::new();
    let mut checked = 0usize;
    let mut first_token: Option<std::time::Instant> = None;
    'outer: loop {
        let chunk = tokio::select! {
            c = stream.next() => c,
            _ = cancel.cancelled() => break,
        };
        let Some(chunk) = chunk else { break };
        buf.extend_from_slice(&chunk?);
        while let Some(pos) = buf.iter().position(|b| *b == b'\n') {
            let line: Vec<u8> = buf.drain(..=pos).collect();
            let line = String::from_utf8_lossy(&line);
            let Some(data) = line.trim().strip_prefix("data:") else { continue };
            let Ok(v) = serde_json::from_str::<Value>(data.trim()) else { continue };
            let piece = parser.event(&v);
            if let Some(err) = &parser.error {
                bail!("Claude: {err}");
            }
            match piece {
                Some(crate::cloud::StreamPiece::Text(t)) => {
                    first_token.get_or_insert_with(std::time::Instant::now);
                    reply.content.push_str(&t);
                    let _ = events.send(AgentEvent::TextDelta { text: t });
                }
                Some(crate::cloud::StreamPiece::Thinking(t)) => {
                    first_token.get_or_insert_with(std::time::Instant::now);
                    reply.reasoning.push_str(&t);
                    let _ = events.send(AgentEvent::ReasoningDelta { text: t });
                }
                None => {}
            }
            let written = reply.content.len() + reply.reasoning.len();
            if written >= checked + 400 {
                checked = written;
                if is_repeating(&reply.content) || is_repeating(&reply.reasoning) {
                    reply.looped = true;
                    break 'outer;
                }
            }
        }
    }
    match parser.stop_reason.as_deref() {
        Some("max_tokens") => reply.truncated = true,
        Some("refusal") if reply.content.trim().is_empty() => reply.content = REFUSAL_NOTE.into(),
        _ => {}
    }
    reply.prompt_total = parser.input_tokens;
    reply.stats.prompt_tokens = parser.input_tokens;
    reply.stats.completion_tokens = parser.output_tokens;
    cloud_timing(&mut reply.stats, sent_at, first_token);
    let (blocks, calls) = parser.finish();
    reply.tool_calls = calls.into_iter().map(|(id, name, arguments)| ToolCall { id, name, arguments, ..Default::default() }).collect();
    // Saved to send back as it is, unless a tool call in it won't run (cut off): Claude's API
    // refuses a call without its result, so that turn is rebuilt from its text and calls instead.
    let boundary = blocks.iter().rposition(|b| b["type"] == "fallback").map_or(0, |i| i + 1);
    let all_run = blocks[boundary..]
        .iter()
        .filter(|b| b["type"] == "tool_use")
        .all(|b| reply.tool_calls.iter().any(|c| Some(c.id.as_str()) == b["id"].as_str()));
    if all_run && !reply.looped && !blocks.is_empty() {
        reply.provider_content = Some(Value::Array(blocks));
    }
    handle_cut_off(&mut reply);
    Ok(reply)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_busy_service_is_asked_again_but_not_one_out_of_quota() {
        let busy = r#"{"error":{"code":503,"message":"This model is currently experiencing high demand. Spikes in demand are usually temporary. Please try again later.","status":"UNAVAILABLE"}}"#;
        assert!(overloaded(503, busy));
        assert!(overloaded(529, r#"{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}"#));
        // Quota, credit or a daily limit lasts: moved on at once.
        assert!(!overloaded(429, r#"{"error":{"message":"You exceeded your current quota, please check your plan and billing details."}}"#));
        assert!(!overloaded(429, "You have used up your daily free allocation of 10,000 neurons."));
        assert!(!overloaded(429, "Rate limit reached for requests"));
        assert!(!overloaded(400, busy));
    }

    #[test]
    fn reminds_about_a_plan_left_open() {
        let plan = |id: &str, args: &str| Message {
            role: "assistant".into(),
            tool_calls: vec![crate::store::ToolCall { id: id.into(), name: "update_plan".into(), arguments: args.into(), ..Default::default() }],
            ..Default::default()
        };
        let result = |id: &str, status: &str| Message {
            role: "tool".into(),
            tool_call_id: Some(id.into()),
            tool_status: Some(status.into()),
            ..Default::default()
        };
        let answer = Message { role: "assistant".into(), content: "Image saved".into(), ..Default::default() };
        let open = r#"{"steps":[{"step":"Analyze","status":"in_progress"},{"step":"Design","status":"pending"},{"step":"Generate","status":"pending"}]}"#;
        let done = r#"{"steps":[{"step":"Analyze","status":"done"},{"step":"Design","status":"done"},{"step":"Generate","status":"done"}]}"#;

        // Answered with the plan still at its first step: reminded, naming the open steps.
        let turn = [plan("a", open), result("a", "ok"), answer.clone()];
        let note = open_plan_reminder(&turn).unwrap();
        assert!(note.contains("3 of 3 steps not done (Analyze; Design; Generate)"), "{note}");
        // Every step done: nothing to say.
        assert_eq!(open_plan_reminder(&[plan("a", open), result("a", "ok"), plan("b", done), result("b", "ok"), answer.clone()]), None);
        // A refused update doesn't count; the plan before it does.
        assert!(open_plan_reminder(&[plan("a", open), result("a", "ok"), plan("b", done), result("b", "error")]).is_some());
        // No plan in this turn.
        assert_eq!(open_plan_reminder(&[answer]), None);
    }

    fn body_with(turns: usize, tool_len: usize) -> Value {
        let mut msgs = vec![json!({ "role": "system", "content": "sys" })];
        for i in 0..turns {
            msgs.push(json!({ "role": "user", "content": format!("question {i}") }));
            msgs.push(json!({ "role": "assistant", "content": "", "tool_calls": [{ "id": format!("c{i}"), "type": "function", "function": { "name": "read_file", "arguments": "{}" } }] }));
            msgs.push(json!({ "role": "tool", "tool_call_id": format!("c{i}"), "content": "x".repeat(tool_len) }));
            msgs.push(json!({ "role": "assistant", "content": format!("answer {i}") }));
        }
        json!({ "messages": msgs })
    }

    fn limit(n_ctx: usize) -> usize {
        n_ctx - (n_ctx / 4).clamp(1024, 8192)
    }

    #[test]
    fn reply_style_sets_the_sampling_values() {
        use crate::fit::RecommendedSampling;
        use crate::settings::Sampling;
        let qwen = Some(RecommendedSampling { temperature: Some(1.0), top_p: Some(0.95), top_k: Some(20), ..Default::default() });
        let style = |preset: &str| Sampling { preset: preset.into(), ..Default::default() };
        let sent = |s: &Sampling, rec: Option<RecommendedSampling>| {
            let mut body = json!({ "messages": [], "temperature": 0.2 });
            apply_sampling(&mut body, s, 0.2, rec);
            let pick = |k: &str| body.get(k).cloned().unwrap_or(Value::Null);
            (pick("temperature"), pick("top_p"), pick("top_k"), pick("min_p"), pick("repeat_penalty"))
        };
        // Default: the agent's temperature, the rest as the model recommends.
        assert_eq!(sent(&style("agent"), qwen), (json!(0.2), json!(0.95), json!(20), Value::Null, Value::Null));
        // The model's own values, temperature included.
        assert_eq!(sent(&style("model"), qwen), (json!(1.0), json!(0.95), json!(20), Value::Null, Value::Null));
        // A model that recommends nothing keeps the agent's temperature and llama-server's defaults.
        assert_eq!(sent(&style("model"), None), (json!(0.2), Value::Null, Value::Null, Value::Null, Value::Null));
        // A fixed style ignores both.
        assert_eq!(sent(&style("balanced"), qwen), (json!(0.7), json!(0.95), json!(40), json!(0.05), Value::Null));
        // Custom sends every value, penalties included.
        let custom = Sampling { preset: "custom".into(), temperature: 0.6, repeat_penalty: 1.05, ..Default::default() };
        assert_eq!(sent(&custom, qwen), (json!(0.6), json!(0.95), json!(40), json!(0.05), json!(1.05)));
    }

    #[test]
    fn small_request_is_untouched() {
        let b = body_with(2, 100);
        let (out, trimmed) = fit_to_context(b.clone(), 16384);
        assert!(!trimmed);
        assert_eq!(out, b);
    }

    #[test]
    fn big_history_fits_and_keeps_turns_whole() {
        // ~20 turns with 6 KB tool outputs is far beyond 16K tokens.
        let (out, trimmed) = fit_to_context(body_with(20, 6000), 16384);
        assert!(trimmed);
        assert!(estimate_tokens(&out) <= limit(16384), "still too big: {}", estimate_tokens(&out));
        let msgs = out["messages"].as_array().unwrap();
        assert_eq!(msgs[0]["role"], "system");
        assert_eq!(msgs[1]["role"], "user", "history must restart at a user message");
        // Every tool result still follows the assistant call it answers.
        for (i, m) in msgs.iter().enumerate() {
            if m["role"] == "tool" {
                assert_eq!(msgs[i - 1]["role"], "assistant");
            }
        }
        // The newest turn survives.
        assert!(msgs.iter().any(|m| m["content"] == "question 19"));
    }

    #[test]
    fn single_huge_message_is_cut() {
        let b = json!({ "messages": [
            { "role": "system", "content": "sys" },
            { "role": "user", "content": "y".repeat(200_000) },
        ]});
        let (out, trimmed) = fit_to_context(b, 8192);
        assert!(trimmed);
        assert!(estimate_tokens(&out) <= limit(8192));
    }

    #[test]
    fn a_short_request_is_never_cut() {
        // Big instructions and tools (here, the system message) leave little room. Step 2 drops the
        // first turn and moves the context note onto the newest message; that message must then
        // reach the model whole, not cut to its first 200 characters (the note and "generate spla").
        let note = format!("{CONTEXT_OPEN}\nToday is Friday, 18 December 2026.\nWorkspace: D:\\Projects\\Scene\nThe user's location: unknown.\nProject instructions: keep the scene tidy.\n{CONTEXT_CLOSE}");
        // As long as a real note: the old cut kept the first 200 characters, so only the note and the
        // request's first few words reached the model.
        assert!((150..200).contains(&note.len()), "{}", note.len());
        let request = "draw a cheerful cartoon character with a nice dress, a girl and a boy, both";
        let b = json!({ "messages": [
            { "role": "system", "content": "s".repeat(18_300) },
            { "role": "user", "content": format!("{note}\n\nhi") },
            { "role": "assistant", "content": "Hi! How can I help with your 3D scene today?" },
            { "role": "user", "content": request },
        ]});
        let (out, trimmed) = fit_to_context(b, 8192);
        assert!(trimmed);
        let msgs = out["messages"].as_array().unwrap();
        let last = msgs.last().unwrap()["content"].as_str().unwrap();
        assert!(last.starts_with(CONTEXT_OPEN), "the context note moves onto the newest message: {last}");
        assert_eq!(after_context(last), request);
    }

    #[test]
    fn parses_llama_server_overflow_error() {
        let msg = "llama-server returned 400 Bad Request: request (20989 tokens) exceeds the available context size (16384 tokens), try increasing it";
        assert_eq!(context_overflow(msg), Some((20989, 16384)));
        assert_eq!(context_overflow("some other error"), None);
    }
}

#[cfg(test)]
mod instruction_tests {
    use super::*;

    fn system_prompt(body: &Value) -> String {
        body["messages"][0]["content"].as_str().unwrap().to_string()
    }

    fn said(role: &str, text: &str) -> Message {
        Message { role: role.into(), content: text.into(), ..Default::default() }
    }

    #[test]
    fn chat_specifics_lead_the_first_message_so_the_start_is_shared() {
        let ws = std::env::temp_dir().join(format!("alienlink-ws-{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&ws).unwrap();
        std::fs::write(ws.join("AGENTS.md"), "Use tabs.").unwrap();
        let agent = Agent { system_prompt: "You are a coder.".into(), tools: vec!["shell".into()], ..Default::default() };
        let chat = |instructions: &str| Conversation {
            instructions: instructions.into(),
            messages: vec![said("user", "Fix the build"), said("assistant", "Done."), said("user", "Thanks")],
            ..Default::default()
        };
        let a = build_request(&agent, &chat("Answer in French."), &ws, Some(&ws), &[]);
        let b = build_request(&agent, &chat(""), &ws, None, &[]);
        // The same system message in both chats, so llama-server reuses it and the tools after it.
        assert_eq!(system_prompt(&a), system_prompt(&b));
        assert!(!system_prompt(&a).contains("Today's date") && system_prompt(&a).contains("PowerShell") == cfg!(windows));
        let first = a["messages"][1]["content"].as_str().unwrap();
        assert!(first.starts_with("<context>\nToday's date is"), "{first}");
        assert!(first.contains(&ws.display().to_string()));
        assert!(first.contains("Project instructions from AGENTS.md") && first.contains("Answer in French."));
        assert!(first.ends_with("</context>\n\nFix the build"));
        // Only the first message carries it.
        assert_eq!(a["messages"][3]["content"], "Thanks");
        let _ = std::fs::remove_dir_all(ws);
    }

    /// Writes two real requests for checking llama-server's prompt cache by hand: the warm-up,
    /// and the first message of a new Coder chat in a folder. Sent in that order, the second
    /// should only need its context note and message read. Run with
    /// `ALIENLINK_BODIES=<dir> cargo test --lib write_cache_check_requests -- --ignored`.
    #[test]
    #[ignore]
    fn write_cache_check_requests() {
        let dir = std::path::PathBuf::from(std::env::var("ALIENLINK_BODIES").expect("set ALIENLINK_BODIES"));
        let ws = dir.join("project");
        std::fs::create_dir_all(&ws).unwrap();
        std::fs::write(ws.join("AGENTS.md"), "Use tabs. Run `cargo test` before finishing.").unwrap();
        let agent = store::find_agent(&dir.join("no-agents.json"), "coder");
        assert_eq!(agent.id, "coder");
        let finish = |mut body: Value| {
            body["stream"] = json!(false);
            body["max_tokens"] = json!(1);
            body.as_object_mut().unwrap().remove("stream_options");
            serde_json::to_string_pretty(&body).unwrap()
        };
        // As `warm_up` builds it.
        let warm = Conversation { agent_id: "coder".into(), messages: vec![said("user", ".")], ..Default::default() };
        let body = build_request(&agent, &warm, &dir, None, &tools_for(&agent, &warm, true, Vec::new()));
        std::fs::write(dir.join("warm.json"), finish(body)).unwrap();
        // A new chat in a folder, as `run_inner` builds it.
        let chat = Conversation {
            agent_id: "coder".into(),
            workspace: Some(ws.display().to_string()),
            instructions: "Keep answers short.".into(),
            messages: vec![said("user", "The build fails with a missing semicolon in main.rs. Fix it.")],
            ..Default::default()
        };
        let body = build_request(&agent, &chat, &dir, Some(&ws), &tools_for(&agent, &chat, true, Vec::new()));
        std::fs::write(dir.join("chat.json"), finish(body)).unwrap();
    }

    #[test]
    fn shortening_a_long_chat_keeps_its_context() {
        let agent = Agent { system_prompt: "sys".into(), ..Default::default() };
        let mut conv = Conversation { instructions: "Answer in French.".into(), ..Default::default() };
        for i in 0..30 {
            conv.messages.push(said("user", &format!("question {i}")));
            conv.messages.push(said("assistant", &"answer ".repeat(400)));
        }
        let (fitted, trimmed) = fit_to_context(build_request(&agent, &conv, std::path::Path::new("."), None, &[]), 8192);
        assert!(trimmed);
        let msgs = fitted["messages"].as_array().unwrap();
        let first = msgs.iter().skip(1).find(|m| m["role"] == "user").unwrap()["content"].as_str().unwrap();
        // The oldest questions were left out, but the context moved to the new first message.
        assert!(!first.contains("question 0\n") && !first.ends_with("question 0"));
        assert!(first.starts_with("<context>") && first.contains("Answer in French."), "{first}");
    }

    #[test]
    fn project_files_and_chat_instructions_reach_the_model() {
        let ws = std::env::temp_dir().join(format!("alienlink-ws-{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&ws).unwrap();
        std::fs::write(ws.join("AGENTS.md"), "Use tabs. Run `cargo test` before finishing.").unwrap();
        std::fs::write(ws.join("CLAUDE.md"), "   ").unwrap(); // empty files are ignored
        let agent = Agent { system_prompt: "You are a coder.".into(), ..Default::default() };
        let conv = Conversation { instructions: "Answer in French.".into(), ..Default::default() };

        let sys = system_prompt(&build_request(&agent, &conv, &ws, Some(&ws), &[]));
        assert!(sys.starts_with("You are a coder."));
        assert!(sys.contains("Project instructions from AGENTS.md"));
        assert!(sys.contains("Run `cargo test` before finishing."));
        assert!(!sys.contains("CLAUDE.md"));
        // The chat's own instructions come last, so they win.
        assert!(sys.trim_end().ends_with("Answer in French."));
        assert!(sys.find("AGENTS.md").unwrap() < sys.find("Answer in French.").unwrap());

        // No workspace and no chat instructions: neither section appears.
        let plain = system_prompt(&build_request(&agent, &Conversation::default(), &ws, None, &[]));
        assert!(!plain.contains("Project instructions") && !plain.contains("Instructions from the user"));
        let _ = std::fs::remove_dir_all(ws);
    }

    #[test]
    fn a_running_agent_follows_and_keeps_the_users_changes() {
        let change = |id: &str, reverted: bool| store::FileChange { id: id.into(), path: "a.txt".into(), reverted, ..Default::default() };
        // The agent's copy: an old mode, and a change it doesn't know was undone.
        let mut running = Conversation {
            mode: "ask".into(),
            title: "Fix the bug".into(),
            changes: vec![change("c1", false), change("c2", false)],
            messages: vec![Message { role: "assistant".into(), content: "working".into(), ..Default::default() }],
            ..Default::default()
        };
        // On disk, the user switched to plan mode, added instructions and reverted c1.
        let disk = Conversation {
            mode: "plan".into(),
            instructions: "Don't touch tests.".into(),
            changes: vec![change("c1", true)],
            ..Default::default()
        };
        store::merge_user_settings(&mut running, &disk);
        assert_eq!(running.mode, "plan");
        assert_eq!(running.instructions, "Don't touch tests.");
        assert!(running.changes[0].reverted && !running.changes[1].reverted);
        assert_eq!(running.title, "Fix the bug", "an empty title on disk doesn't erase the agent's");
        assert_eq!(running.messages.len(), 1, "the agent's messages are kept");
    }
}

#[cfg(test)]
mod context_limit_tests {
    use super::*;

    fn msg(role: &str, content: &str) -> Message {
        Message { role: role.into(), content: content.into(), ..Default::default() }
    }

    fn call(name: &str, args: &str) -> ToolCall {
        ToolCall { id: String::new(), name: name.into(), arguments: args.into(), ..Default::default() }
    }

    #[test]
    fn tool_calls_written_as_text_are_removed() {
        let raw = "<tool_call> <function=web_fetch> <parameter=url> https://q.example/U </parameter> </function> </tool_call>";
        assert_eq!(strip_tool_markup(raw), "");
        assert_eq!(strip_tool_markup("CB:$1000, TBC:0\n<tool_call><function=web_fetch>"), "CB:$1000, TBC:0");
        assert_eq!(strip_tool_markup("Price $50.00, hold."), "Price $50.00, hold.");
    }

    #[test]
    fn the_same_tool_call_isnt_run_over_and_over() {
        let mut g = RepeatGuard::default();
        let fetch = call("web_fetch", r#"{"url":"https://q.example/U"}"#);
        assert!(g.check(&fetch).is_none());
        g.ran(&fetch, "ok");
        // The same call again, even spaced differently, is refused with a note.
        let again = call("web_fetch", r#"{ "url": "https://q.example/U" }"#);
        assert!(g.check(&again).is_some_and(|n| n.contains("already called web_fetch")));
        g.ran(&again, "error");
        assert!(!g.stuck());
        // A different call runs; polling a task's output is never refused.
        assert!(g.check(&call("web_fetch", r#"{"url":"https://q.example/AAPL"}"#)).is_none());
        let poll = call("read_task_output", r#"{"id":"1"}"#);
        g.ran(&poll, "ok");
        assert!(g.check(&poll).is_none());
        // Reading a file again after an edit is fine.
        let read = call("read_file", r#"{"path":"a.txt"}"#);
        g.ran(&read, "ok");
        g.ran(&call("edit_file", r#"{"path":"a.txt"}"#), "ok");
        assert!(g.check(&read).is_none());
        // A second refused repeat: the next step must answer without tools.
        assert!(g.check(&call("edit_file", r#"{"path":"a.txt"}"#)).is_some());
        assert!(g.stuck());
    }

    #[test]
    fn repeating_task_sends_only_recent_rounds_but_keeps_task_and_instructions() {
        let mut messages = vec![msg("user", "Check the CPU every round."), msg("assistant", "Round 1: CPU 20%")];
        for r in 2..=6 {
            messages.push(msg("user", &crate::schedule::round_prompt(r)));
            if r == 3 {
                messages.push(msg("user", "Also report memory."));
            }
            messages.push(msg("assistant", &format!("Round {r}: CPU {}%", 20 + r)));
        }
        let conv = Conversation {
            schedule: Some(store::Schedule { interval_secs: 10, active: true, rounds: 6, ..Default::default() }),
            results: (1..=6).map(|r| store::RoundResult { round: r, text: format!("CPU {}%", 20 + r), ..Default::default() }).collect(),
            messages,
            ..Default::default()
        };
        let body = build_request(&Agent::default(), &conv, std::path::Path::new("."), None, &[]);
        let msgs = body["messages"].as_array().unwrap();
        let sys = msgs[0]["content"].as_str().unwrap();
        // Rounds 5 and 6 in full: 2 round prompts + 2 replies.
        assert_eq!(msgs.len(), 5, "{msgs:#?}");
        assert!(after_context(msgs[1]["content"].as_str().unwrap()).starts_with("Round 5:"));
        // The task and the added instruction survive in the system prompt…
        assert!(sys.contains("THE TASK (from the user, round 1):\nCheck the CPU every round."));
        assert!(sys.contains("- Also report memory."));
        assert!(!sys.contains("- Round 3:"), "round prompts aren't listed as user instructions");
        // …and the recent results ride on this round's message, at the end.
        assert!(!sys.contains("CPU 24%"), "results stay out of the system prompt so it can be cached");
        let current = msgs[3]["content"].as_str().unwrap();
        assert!(current.starts_with("Round 6:") && current.contains("Round 4: CPU 24%"));

        // The system prompt is the same from one round to the next (so llama-server reuses it).
        let mut next = conv.clone();
        next.messages.push(msg("user", &crate::schedule::round_prompt(7)));
        next.messages.push(msg("assistant", "Round 7: CPU 27%"));
        next.results.push(store::RoundResult { round: 7, text: "CPU 27%".into(), ..Default::default() });
        let next_body = build_request(&Agent::default(), &next, std::path::Path::new("."), None, &[]);
        assert_eq!(next_body["messages"][0]["content"], body["messages"][0]["content"]);

        // Without notes the agent is told to save its method; with notes, every round starts from them.
        assert!(sys.contains("NOTES: none saved yet"));
        let mut with_notes = conv.clone();
        with_notes.notes = "Source: web_fetch https://example.com/quote/U; price is on the line starting \"Last\".".into();
        let noted = build_request(&Agent::default(), &with_notes, std::path::Path::new("."), None, &[]);
        let noted_sys = noted["messages"][0]["content"].as_str().unwrap();
        assert!(noted_sys.contains("NOTES (yours, from earlier rounds; follow them):\nSource: web_fetch https://example.com/quote/U"));
        assert!(noted_sys.contains("don't search again"));
        // A one-off chat is sent whole.
        let plain = Conversation { messages: conv.messages.clone(), ..Default::default() };
        assert_eq!(repeating_task_window(&plain), 0);
    }

    #[test]
    fn runaway_replies_are_caught() {
        // A thinking loop like the ones that filled the context in the stock-price chats.
        let mut thinking = String::from("Let me check the price of Unity. ");
        for _ in 0..60 {
            thinking.push_str("I need to search for the current Unity3d stock price and compare it with the last round's value. ");
        }
        assert!(is_repeating(&thinking));
        let trimmed = trim_repetition(&thinking);
        assert!(trimmed.len() < 400, "cut back to the first copy, not {} chars", trimmed.len());
        // Ordinary long prose isn't a loop.
        let prose: String = (0..200).map(|i| format!("Sentence number {i} says something different. ")).collect();
        assert!(!is_repeating(&prose));

        // Only thinking, no answer: flagged so the agent asks again, with no note added.
        let mut r = Reply { reasoning: thinking.clone(), looped: true, ..Default::default() };
        handle_cut_off(&mut r);
        assert!(r.no_answer && r.content.is_empty());
        // A looping answer keeps its first copy and says it was stopped.
        let mut r = Reply { content: thinking, looped: true, ..Default::default() };
        handle_cut_off(&mut r);
        assert!(!r.no_answer && r.content.ends_with("the reply was stopped.]_"));

        // Thinking budgets and reply caps.
        assert_eq!(thinking_budget("off", true, None), 0);
        assert!(thinking_budget("default", true, None) < thinking_budget("default", false, None));
        // At 7.2 tokens/s (Qwen3 8B on the laptop) the default thinks about 45 s, not 6,000 tokens.
        assert_eq!(thinking_budget("default", false, Some(7.2)), 324);
        assert_eq!(thinking_budget("medium", false, Some(1.0)), 256, "never less than 256");
        // A fast GPU keeps the token budget; High always does.
        assert_eq!(thinking_budget("default", false, Some(200.0)), 6_000);
        assert_eq!(thinking_budget("high", false, Some(7.2)), 12_000);
        assert_eq!(reply_limit(16_384, 1_600, true), 6_000);
        assert_eq!(reply_limit(16_384, 12_000, false), 16_384 - 12_000 - 256);
    }

    #[test]
    fn a_cut_off_reply_keeps_its_text_and_drops_broken_tool_calls() {
        let mut reply = Reply {
            content: "Here is the analys".into(),
            tool_calls: vec![
                ToolCall { id: "1".into(), name: "read_file".into(), arguments: r#"{"path":"a.txt"}"#.into(), ..Default::default() },
                ToolCall { id: "2".into(), name: "write_file".into(), arguments: r#"{"path":"b.txt","content":"hal"#.into(), ..Default::default() },
            ],
            truncated: true,
            ..Default::default()
        };
        handle_cut_off(&mut reply);
        assert_eq!(reply.tool_calls.len(), 1);
        assert!(reply.content.starts_with("Here is the analys") && reply.content.contains("cut off"));
        assert!(context_full("model error: Context size has been exceeded."));
        assert!(!context_full("model error: Compute error."));
    }
}

#[cfg(test)]
mod context_tests {
    use super::*;

    #[test]
    fn context_parts_add_up_to_reported_prompt() {
        let body = json!({
            "messages": [
                { "role": "system", "content": "s".repeat(3000) },
                { "role": "user", "content": "u".repeat(6000) },
            ],
            "tools": [
                { "type": "function", "function": { "name": "read_file", "description": "d".repeat(1000) } },
                { "type": "function", "function": { "name": "mcp__blender__render", "description": "m".repeat(2000) } },
            ]
        });
        let s = context_stats(&body, 16384, Some(4000), Some(250), false);
        let prompt = s.system_prompt + s.tools + s.mcp_tools + s.messages - 250;
        assert!((3995..=4005).contains(&prompt), "parts should sum to the reported prompt, got {prompt}");
        assert!(s.exact);
        assert!(s.messages > s.system_prompt && s.mcp_tools > s.tools);
        // Without a server count it falls back to an estimate.
        assert!(!context_stats(&body, 16384, None, None, false).exact);
    }
}

#[cfg(test)]
mod image_tests {
    use super::*;
    use base64::Engine as _;

    // 1x1 transparent PNG.
    const PNG: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII=";

    fn setup() -> (std::path::PathBuf, Conversation) {
        let root = std::env::temp_dir().join(format!("alienlink-test-{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&root).unwrap();
        let conv = Conversation { id: uuid::Uuid::new_v4().to_string(), ..Default::default() };
        (root, conv)
    }

    fn user_with_image(root: &std::path::Path, conv: &Conversation, text: &str) -> Message {
        let images = store::save_images(root, &conv.id, &[store::ImageInput { mime: "image/png".into(), data: PNG.into() }]).unwrap();
        Message { role: "user".into(), content: text.into(), images, ..Default::default() }
    }

    #[test]
    fn images_saved_and_read_back_as_data_url() {
        let (root, conv) = setup();
        let m = user_with_image(&root, &conv, "look");
        assert_eq!(m.images.len(), 1);
        let url = store::image_data_url(&root, &conv.id, &m.images[0].file).unwrap();
        assert!(url.starts_with("data:image/png;base64,"));
        let back = base64::engine::general_purpose::STANDARD.decode(url.split(',').nth(1).unwrap()).unwrap();
        assert_eq!(back, base64::engine::general_purpose::STANDARD.decode(PNG).unwrap());
        assert!(store::image_data_url(&root, &conv.id, "..\\..\\secret.png").is_err(), "path tricks are rejected");
        store::delete_attachments(&root, &conv.id);
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn only_recent_images_are_sent() {
        let (root, mut conv) = setup();
        for i in 0..3 {
            conv.messages.push(user_with_image(&root, &conv, &format!("pic {i}")));
            conv.messages.push(Message { role: "assistant".into(), content: "ok".into(), ..Default::default() });
        }
        let agent = Agent { system_prompt: "sys".into(), ..Default::default() };
        let body = build_request(&agent, &conv, &root, None, &[]);
        assert!(request_has_images(&body));
        let users: Vec<&Value> = body["messages"].as_array().unwrap().iter().filter(|m| m["role"] == "user").collect();
        let image_count = |m: &Value| m["content"].as_array().unwrap().iter().filter(|p| p["type"] == "image_url").count();
        assert_eq!(image_count(users[0]), 0, "oldest image is replaced by a note");
        assert!(users[0]["content"][0]["text"].as_str().unwrap().contains("shared earlier"));
        assert_eq!(image_count(users[1]), 1);
        assert_eq!(image_count(users[2]), 1);
        // Images count as a fixed allowance, not their base64 length.
        assert!(estimate_tokens(&body) < 5000, "estimate was {}", estimate_tokens(&body));
        store::delete_attachments(&root, &conv.id);
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn rejects_unsupported_image_types() {
        let (root, conv) = setup();
        let bad = store::save_images(&root, &conv.id, &[store::ImageInput { mime: "image/tiff".into(), data: PNG.into() }]);
        assert!(bad.is_err());
        let _ = std::fs::remove_dir_all(root);
    }

    fn user_with_file(root: &std::path::Path, conv: &Conversation, text: &str, name: &str, body: &str) -> Message {
        let files = store::save_files(root, &conv.id, &[store::FileInput { name: name.into(), text: body.into() }]).unwrap();
        Message { role: "user".into(), content: text.into(), files, ..Default::default() }
    }

    #[test]
    fn attached_files_go_to_the_model_after_the_question() {
        let (root, mut conv) = setup();
        let json = "{\n  \"name\": \"AlienLink\",\n  \"tags\": [\"a\", \"b\"]\n}\n";
        let m = user_with_file(&root, &conv, "What's the name?", "C:\\Users\\me\\data.json", json);
        assert_eq!(m.files[0].name, "data.json", "folders are dropped from the name");
        assert_eq!(m.files[0].size, json.len() as u64);
        assert_eq!(store::read_file_attachment(&root, &conv.id, &m.files[0].file).unwrap(), json);
        assert!(store::read_file_attachment(&root, &conv.id, "..\\secret.txt").is_err(), "path tricks are rejected");
        conv.messages.push(m);

        let agent = Agent { system_prompt: "sys".into(), ..Default::default() };
        let body = build_request(&agent, &conv, &root, None, &[]);
        let text = after_context(body["messages"][1]["content"].as_str().unwrap());
        assert_eq!(
            text,
            "What's the name?\n\nAttached file: data.json (4 lines)\n```json\n{\n  \"name\": \"AlienLink\",\n  \"tags\": [\"a\", \"b\"]\n}\n```"
        );

        // A file with its own code fences gets a longer fence; a file alone needs no question.
        let md = "# Notes\n```rust\nfn main() {}\n```\n";
        conv.messages.push(user_with_file(&root, &conv, "", "notes.md", md));
        let body = build_request(&agent, &conv, &root, None, &[]);
        let text = body["messages"][2]["content"].as_str().unwrap();
        assert!(text.starts_with("Attached file: notes.md (4 lines)\n````md\n# Notes"), "{text}");
        assert!(text.ends_with("```\n````"), "{text}");

        // With an image too, the file goes in the text part.
        let mut both = user_with_image(&root, &conv, "compare");
        both.files = store::save_files(&root, &conv.id, &[store::FileInput { name: "a.csv".into(), text: "x,y\n1,2\n".into() }]).unwrap();
        conv.messages.push(both);
        let body = build_request(&agent, &conv, &root, None, &[]);
        let parts = body["messages"][3]["content"].as_array().unwrap();
        assert!(parts[0]["text"].as_str().unwrap().contains("compare\n\nAttached file: a.csv (2 lines)\n```csv\nx,y\n1,2\n```"));
        store::delete_attachments(&root, &conv.id);
        let _ = std::fs::remove_dir_all(root);
    }

    /// An agent's tool call that returned pictures, like Blender's `look`.
    fn tool_result(root: &std::path::Path, conv: &Conversation, call: &str, name: &str, pictures: usize) -> Message {
        let images = (0..pictures)
            .flat_map(|_| store::save_images(root, &conv.id, &[store::ImageInput { mime: "image/png".into(), data: PNG.into() }]).unwrap())
            .collect();
        Message {
            role: "tool".into(),
            name: Some(name.into()),
            tool_call_id: Some(call.into()),
            content: (1..=pictures).map(|i| format!("[image {i}]")).collect::<Vec<_>>().join("\n"),
            images,
            ..Default::default()
        }
    }

    fn calls(ids: &[(&str, &str)]) -> Message {
        Message {
            role: "assistant".into(),
            tool_calls: ids.iter().map(|(id, name)| ToolCall { id: (*id).into(), name: (*name).into(), arguments: "{}".into(), ..Default::default() }).collect(),
            ..Default::default()
        }
    }

    #[test]
    fn recent_tool_pictures_reach_the_model_after_the_tool_results() {
        let (root, mut conv) = setup();
        conv.messages.push(Message { role: "user".into(), content: "Model a chair".into(), ..Default::default() });
        // Step 1: look (1 picture) and get_scene_info in one go. Step 2: look from 2 sides.
        // Step 3: look again.
        conv.messages.push(calls(&[("a", "mcp__blender__look"), ("b", "mcp__blender__get_scene_info")]));
        conv.messages.push(tool_result(&root, &conv, "a", "mcp__blender__look", 1));
        conv.messages.push(Message { role: "tool".into(), name: Some("mcp__blender__get_scene_info".into()), tool_call_id: Some("b".into()), content: "Chair at 0,0,0".into(), ..Default::default() });
        conv.messages.push(calls(&[("c", "mcp__blender__look")]));
        conv.messages.push(tool_result(&root, &conv, "c", "mcp__blender__look", 2));
        conv.messages.push(calls(&[("d", "mcp__blender__look")]));
        conv.messages.push(tool_result(&root, &conv, "d", "mcp__blender__look", 1));
        let agent = Agent { system_prompt: "sys".into(), ..Default::default() };
        let body = build_request(&agent, &conv, &root, None, &[]);
        let msgs = body["messages"].as_array().unwrap();
        let roles: Vec<&str> = msgs.iter().map(|m| m["role"].as_str().unwrap()).collect();
        // The oldest picture isn't shown; each of the 2 newest follows its tool result, and the
        // user's own message stays the only other user message.
        assert_eq!(roles, ["system", "user", "assistant", "tool", "tool", "assistant", "tool", "user", "assistant", "tool", "user"]);
        let images = |m: &Value| m["content"].as_array().unwrap().iter().filter(|p| p["type"] == "image_url").count();
        assert_eq!(images(&msgs[7]), 2);
        assert_eq!(images(&msgs[10]), 1);
        assert!(msgs[7]["content"][0]["text"].as_str().unwrap().starts_with("[Images returned by the tools above (mcp__blender__look)"));
        assert!(after_context(msgs[1]["content"].as_str().unwrap()).starts_with("Model a chair"), "the context note stays on the user's message");
        assert!(request_has_images(&body));

        // A model that can't see images gets a note instead, and the request has no images.
        let mut blind = body.clone();
        drop_tool_images(&mut blind);
        assert!(!request_has_images(&blind));
        assert!(blind["messages"][7]["content"].as_str().unwrap().contains("can't see images"));

        // Shortening the conversation never starts it at a picture message.
        let (fitted, _) = fit_to_context(body, 2048);
        let first_after_system = &fitted["messages"][1];
        assert!(!is_tool_images(first_after_system));
        store::delete_attachments(&root, &conv.id);
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn a_file_too_long_for_the_context_is_cut_not_the_question() {
        let (root, mut conv) = setup();
        let log: String = (0..20_000).map(|i| format!("line {i}: something happened\n")).collect();
        conv.messages.push(user_with_file(&root, &conv, "Why did it crash?", "app.log", &log));
        let agent = Agent { system_prompt: "sys".into(), ..Default::default() };
        let body = build_request(&agent, &conv, &root, None, &[]);
        let (fitted, trimmed) = fit_to_context(body, 8192);
        assert!(trimmed);
        let text = fitted["messages"][1]["content"].as_str().unwrap();
        assert!(after_context(text).starts_with("Why did it crash?\n\nAttached file: app.log (20000 lines)"));
        assert!(text.ends_with("[... shortened to fit the model's context window]"));
        assert!(estimate_tokens(&fitted) <= 8192);

        // The same with an image in the message: the text part is shortened.
        let mut both = user_with_image(&root, &conv, "Why?");
        both.files = store::save_files(&root, &conv.id, &[store::FileInput { name: "app.log".into(), text: log.clone() }]).unwrap();
        conv.messages = vec![both];
        let (fitted, trimmed) = fit_to_context(build_request(&agent, &conv, &root, None, &[]), 8192);
        assert!(trimmed);
        let text = fitted["messages"][1]["content"][0]["text"].as_str().unwrap();
        assert!(text.starts_with("<context>") && after_context(text).starts_with("Why?\n\nAttached file: app.log"), "{text}");
        assert!(estimate_tokens(&fitted) <= 8192);
        store::delete_attachments(&root, &conv.id);
        let _ = std::fs::remove_dir_all(root);
    }
}

#[cfg(test)]
mod lookup_tests {
    use super::*;

    #[test]
    fn notices_answers_that_give_up_instead_of_looking() {
        for answer in [
            "I'm sorry, but I don't have access to real-time information, so I can't tell you the weather.",
            "Unfortunately, I cannot browse the internet.",
            "I do not have the ability to browse the web.",
            "I don\u{2019}t have real-time data about stock prices.",
            "I am unable to access current weather data for your area.",
            "I don't know your location, so I can't say what's nearby.",
            "I can't determine where you are.",
            "I have no access to the internet.",
            "As of my last knowledge update in 2024, the latest version was 3.2.",
            "My knowledge cutoff means I may not know about recent events.",
            "I can't look up live prices.",
        ] {
            assert!(gave_up(answer), "should count as giving up: {answer}");
        }
    }

    #[test]
    fn leaves_ordinary_answers_alone() {
        for answer in [
            "It's 12°C and cloudy in Paris right now (wttr.in).",
            "I can't find config.json in your workspace.",
            "The tests can't access the internet, so I mocked the HTTP client.",
            "As an AI, I don't have feelings, but thanks for asking!",
            "I don't know the answer to that riddle, but here's a guess.",
            "I couldn't open the current file.",
            "The server doesn't have access to the internet in production.",
        ] {
            assert!(!gave_up(answer), "should not count as giving up: {answer}");
        }
    }

    #[test]
    fn a_turn_that_searched_already_looked_up() {
        let call = |name: &str| Message {
            role: "assistant".into(),
            tool_calls: vec![ToolCall { id: "c1".into(), name: name.into(), arguments: "{}".into(), ..Default::default() }],
            ..Default::default()
        };
        assert!(looked_up(&[call("web_search")]));
        assert!(looked_up(&[call("get_location")]));
        assert!(!looked_up(&[call("read_file")]));
        assert!(!looked_up(&[]));
    }

    #[test]
    fn web_agents_are_told_to_find_what_they_need() {
        let web = Agent { system_prompt: "sys".into(), tools: vec!["web".into()], ..Default::default() };
        let plain = Agent { system_prompt: "sys".into(), ..Default::default() };
        let conv = Conversation { messages: vec![Message { role: "user".into(), content: "hi".into(), ..Default::default() }], ..Default::default() };
        let tools = tools_for(&web, &conv, false, Vec::new());
        assert!(offers(&tools, "get_location"));
        let body = build_request(&web, &conv, std::path::Path::new("."), None, &tools);
        let system = body["messages"][0]["content"].as_str().unwrap();
        assert!(system.contains("FIND WHAT YOU NEED YOURSELF") && system.contains("google it"), "{system}");
        let body = build_request(&plain, &conv, std::path::Path::new("."), None, &[]);
        assert!(!body["messages"][0]["content"].as_str().unwrap().contains("FIND WHAT YOU NEED"));
    }

    #[test]
    fn context_gives_time_zone_os_and_saved_location() {
        let agent = Agent { system_prompt: "sys".into(), ..Default::default() };
        let sent = chrono::Local::now().timestamp_millis();
        let conv = Conversation {
            messages: vec![Message { role: "user".into(), content: "Weather?".into(), created_at: sent, ..Default::default() }],
            ..Default::default()
        };
        let body = build_request_with(&agent, &conv, std::path::Path::new("."), None, &[], " Chisinau, Moldova ");
        let first = body["messages"][1]["content"].as_str().unwrap();
        assert!(first.starts_with("<context>\nToday's date is") && first.contains("(time zone UTC"), "{first}");
        assert!(first.contains("The user's location: Chisinau, Moldova (they set it in Settings)."), "{first}");
        assert!(first.contains(if cfg!(windows) { "runs Windows" } else if cfg!(target_os = "macos") { "runs macOS" } else { "runs Linux" }));
        // The message ends with the time it was sent, taken from the message (the same every step).
        let year = chrono::Local::now().format("%Y").to_string();
        assert!(after_context(first).starts_with("Weather?\n\n[sent "), "{first}");
        assert!(first.contains(&year) && first.ends_with(']'), "{first}");
        let again = build_request_with(&agent, &conv, std::path::Path::new("."), None, &[], " Chisinau, Moldova ");
        assert_eq!(body["messages"], again["messages"]);
        // No location saved: nothing about it in the note (agents use get_location).
        let none = build_request(&agent, &conv, std::path::Path::new("."), None, &[]);
        assert!(!none["messages"][1]["content"].as_str().unwrap().contains("user's location"));
    }
}
