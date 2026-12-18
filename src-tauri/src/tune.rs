//! "Find the fastest settings" (Settings › Engine): measures how fast the default model reads a
//! prompt and writes on this computer each way llama.cpp can run it (on the GPU, or on the CPU
//! with all cores or all but two), then keeps the fastest.
//!
//! Each way is measured by loading the model in llama-server with the settings a chat uses, MTP
//! or drafter included, and generating real text. llama-bench can't use MTP, and MTP changes the
//! answer: on the Core Ultra 7 155U laptop the CPU wrote 14% faster than the integrated GPU
//! without it (1.40 vs 1.23 tokens/s), but with it the GPU was twice as fast (2.97 vs 1.48).

use std::path::Path;
use std::process::Stdio;
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, anyhow, bail};
use serde::Serialize;
use serde_json::{Value, json};
use tauri::{AppHandle, Emitter};
use tokio_util::sync::CancellationToken;

use crate::settings::Settings;
use crate::state::AppState;

/// Tokens written per test: enough for a steady speed (and for MTP's guesses to settle), short
/// enough that a slow laptop finishes in minutes.
const WRITE_TOKENS: u32 = 48;
/// The step the settings are chosen for: an agent reading a tool result, then writing a reply.
const STEP_READ: f64 = 2000.0;
const STEP_WRITE: f64 = 200.0;
/// Longest one load and test may take.
const RUN_LIMIT: Duration = Duration::from_secs(20 * 60);

/// One way of running the model and how fast it was.
#[derive(Serialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct TuneRun {
    /// e.g. "GPU" or "CPU, 10 threads".
    pub label: String,
    pub gpu: bool,
    pub threads: Option<u32>,
    /// Tokens per second reading a prompt.
    pub read_tps: Option<f64>,
    /// Tokens per second writing.
    pub write_tps: Option<f64>,
    /// The one kept.
    pub chosen: bool,
}

/// Where a "Find the fastest settings" run stands (also sent as `tune-progress` events).
#[derive(Serialize, Clone, Debug, Default)]
#[serde(rename_all = "camelCase")]
pub struct TuneStatus {
    pub running: bool,
    /// What it's doing now, or what it did.
    pub step: String,
    pub model: Option<String>,
    /// How the model was tested, e.g. "with MTP".
    pub with: Option<String>,
    pub runs: Vec<TuneRun>,
    /// What was changed in Settings, when it finished.
    pub applied: Option<String>,
    pub error: Option<String>,
}

static STATUS: LazyLock<Mutex<TuneStatus>> = LazyLock::new(|| Mutex::new(TuneStatus::default()));
static CANCEL: LazyLock<Mutex<Option<CancellationToken>>> = LazyLock::new(|| Mutex::new(None));

pub fn status() -> TuneStatus {
    STATUS.lock().unwrap().clone()
}

pub fn cancel() {
    if let Some(c) = CANCEL.lock().unwrap().as_ref() {
        c.cancel();
    }
}

fn update(app: &AppHandle, f: impl FnOnce(&mut TuneStatus)) {
    let snapshot = {
        let mut s = STATUS.lock().unwrap();
        f(&mut s);
        s.clone()
    };
    let _ = app.emit("tune-progress", &snapshot);
}

/// Starts measuring in the background. Fails at once if it can't run (no engine, no model, a
/// chat at work, already running).
pub async fn start(state: Arc<AppState>, app: AppHandle) -> anyhow::Result<()> {
    if STATUS.lock().unwrap().running {
        bail!("It's already running.");
    }
    let busy: Vec<String> = state.turns.lock().unwrap().keys().cloned().collect();
    if !busy.is_empty() {
        let dir = state.conversations_dir();
        let titles: Vec<String> = busy
            .iter()
            .map(|id| crate::store::load_conversation(&dir, id).map(|c| c.title).unwrap_or_default())
            .map(|t| if t.trim().is_empty() { "a new chat".to_string() } else { format!("\u{201c}{}\u{201d}", t.trim()) })
            .collect();
        bail!(
            "An agent is working in {}. Try again once it has finished (or stop it in that chat), since the test unloads \
             the model.",
            titles.join(", ")
        );
    }
    if state.engine.external().is_some() {
        bail!("AlienLink is using an external engine (Settings › Engine): this test measures AlienLink's own llama.cpp. Turn External engine off to run it.");
    }
    if state.engine.server_exe().is_none() {
        bail!("Install the llama.cpp engine first (Models page).");
    }
    let model_id = state
        .engine
        .loaded_model()
        .or(state.settings.read().await.default_model.clone())
        .ok_or_else(|| anyhow!("Choose a default model first (the star on the Models page): the test measures it."))?;
    let model = state.models_dir().await.join(&model_id);
    if !model.exists() {
        bail!("The model to test isn't on disk: {model_id}");
    }
    if crate::engine::streams_from_disk(crate::models::model_bytes(&model)) {
        bail!("This model is bigger than memory and runs from the SSD, so the test would take very long. Try a smaller model.");
    }
    let cancel = CancellationToken::new();
    *CANCEL.lock().unwrap() = Some(cancel.clone());
    update(&app, |s| {
        *s = TuneStatus { running: true, step: "Starting…".into(), model: Some(model_id.clone()), ..Default::default() };
    });
    tokio::spawn(async move {
        let was_loaded = state.engine.loaded_model();
        let result = measure(&state, &app, &model, &model_id, &cancel).await;
        match result {
            Ok(applied) => update(&app, |s| {
                s.running = false;
                s.step = "Done.".into();
                s.applied = Some(applied);
            }),
            Err(e) => update(&app, |s| {
                s.running = false;
                s.step = if cancel.is_cancelled() { "Stopped.".into() } else { "Failed.".into() };
                s.error = (!cancel.is_cancelled()).then(|| format!("{e:#}"));
            }),
        }
        *CANCEL.lock().unwrap() = None;
        // Back to work with the new settings: the model that was loaded loads again.
        if let Some(id) = was_loaded {
            if crate::engine::ensure_model(&state, &app, Some(id)).await.is_ok() {
                crate::agent::warm_up(&state).await;
            }
        }
    });
    Ok(())
}

/// Thread counts to try on the CPU: every core, and all but two (laptop chips have slower
/// low-power cores that can hold the rest back). Half the cores was clearly slower when tried.
fn thread_choices(cores: u32) -> Vec<u32> {
    let mut out: Vec<u32> = [cores, cores.saturating_sub(2)].into_iter().filter(|&t| t >= 2).collect();
    out.dedup();
    out
}

/// The llama-server arguments a chat would load the model with, besides where it runs.
fn chat_args(s: &Settings, speculative: &[String]) -> Vec<String> {
    let mut args: Vec<String> = speculative.to_vec();
    if s.kv_cache_q8 && s.flash_attn != "off" {
        args.extend(["-ctk", "q8_0", "-ctv", "q8_0"].map(String::from));
    }
    if matches!(s.flash_attn.as_str(), "on" | "off") {
        args.extend(["-fa".to_string(), s.flash_attn.clone()]);
    }
    if s.prompt_batch > 0 {
        args.extend(["-ub".to_string(), s.prompt_batch.to_string()]);
    }
    args
}

/// Runs the tests, keeps the fastest and saves it. Returns what changed, in words.
async fn measure(state: &AppState, app: &AppHandle, model: &Path, model_id: &str, cancel: &CancellationToken) -> anyhow::Result<String> {
    // The test needs the memory the model uses: unload the chat model and the image model, and
    // wait until both have really exited. No chat may load a model meanwhile (it would sit in
    // memory next to the test's copy), so chats wait until the test is over.
    let _no_loads = state.engine.start_lock.lock().await;
    update(app, |s| s.step = "Unloading the model to free its memory…".into());
    state.engine.stop();
    state.engine.wait_until_stopped().await;
    state.images.stop_and_wait().await;

    let exe = state.engine.server_exe().ok_or_else(|| anyhow!("the engine isn't installed"))?;
    let settings = state.settings.read().await.clone();
    let speculative = state.engine.speculative_args(model, model_id, &settings).await;
    let with = match speculative.iter().position(|a| a == "--spec-type") {
        Some(_) if speculative.contains(&"draft-mtp".to_string()) => Some("with MTP".to_string()),
        Some(_) => Some("with its drafter".to_string()),
        None => None,
    };
    update(app, |s| s.with = with.clone());
    let common = chat_args(&settings, &speculative);
    let cores = sysinfo::System::physical_core_count().unwrap_or(0) as u32;

    let mut plans: Vec<(TuneRun, Vec<String>)> = Vec::new();
    let blank = |label: String, gpu: bool, threads: Option<u32>| TuneRun { label, gpu, threads, read_tps: None, write_tps: None, chosen: false };
    if let Some((name, _)) = state.engine.gpu_device().await {
        plans.push((blank(format!("GPU ({name})"), true, None), vec!["-ngl".into(), "auto".into()]));
    }
    for t in thread_choices(cores.max(2)) {
        plans.push((blank(format!("CPU, {t} threads"), false, Some(t)), vec!["-ngl".into(), "0".into(), "-t".into(), t.to_string()]));
    }

    let mut runs: Vec<TuneRun> = Vec::new();
    let total = plans.len();
    for (i, (mut run, place)) in plans.into_iter().enumerate() {
        update(app, |s| {
            s.step = format!("Testing {} ({} of {total}): loading the model, reading a prompt, writing…", run.label, i + 1)
        });
        let args: Vec<String> = place.into_iter().chain(common.iter().cloned()).collect();
        let (read, write) = server_test(&state.http, &exe, model, &args, cancel).await.with_context(|| run.label.clone())?;
        run.read_tps = Some(read);
        run.write_tps = Some(write);
        runs.push(run);
        update(app, |s| s.runs = runs.clone());
    }
    let best = choose(&mut runs).ok_or_else(|| anyhow!("no speeds were measured"))?;
    update(app, |s| s.runs = runs.clone());

    let mut s = state.settings.write().await;
    s.gpu_layers = if best.gpu { -1 } else { 0 };
    s.threads = if best.gpu { None } else { best.threads };
    crate::settings::save(&state.settings_file(), &s)?;
    Ok(match best.threads {
        Some(t) if !best.gpu => format!("Now running on the CPU with {t} threads (GPU layers 0, CPU threads {t})."),
        _ => "Now running on the GPU (GPU layers automatic, CPU threads automatic).".to_string(),
    })
}

/// A prompt of about 500 tokens: orders made up the same way every time, then a request to
/// write code about them, so reading and writing are measured on ordinary text.
fn test_prompt() -> String {
    let names = ["Ana", "Bogdan", "Chen", "Dalia", "Erik", "Fatima", "Goran", "Hana"];
    let mut x: u64 = 7;
    let mut lines = String::from("Orders exported from the shop, one per line (id, customer, amount in EUR, date):\n");
    for i in 0..18 {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let amount = (x >> 33) % 50_000;
        lines.push_str(&format!(
            "{}, {}, {}.{:02}, 2026-{:02}-{:02}\n",
            1000 + i,
            names[(x >> 20) as usize % names.len()],
            amount / 100,
            amount % 100,
            1 + (x >> 40) % 12,
            1 + (x >> 50) % 28
        ));
    }
    lines.push_str("\nWrite a Python function that reads these lines and returns the total amount per customer per month, sorted by month, with type hints and a docstring.\n\n```python\n");
    lines
}

/// Loads `model` in a llama-server of its own with `args`, has it read the test prompt and write
/// `WRITE_TOKENS` tokens, and returns (reading, writing) in tokens per second.
async fn server_test(http: &reqwest::Client, exe: &Path, model: &Path, args: &[String], cancel: &CancellationToken) -> anyhow::Result<(f64, f64)> {
    let port = crate::engine::free_port()?;
    let key = format!("{}{}", uuid::Uuid::new_v4().simple(), uuid::Uuid::new_v4().simple());
    let mut cmd = tokio::process::Command::new(exe);
    cmd.arg("-m")
        .arg(model)
        .args(["--host", "127.0.0.1", "--port", &port.to_string(), "--no-webui", "-c", "4096", "-np", "1"])
        .args(args)
        .env("LLAMA_API_KEY", &key)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    if let Some(dir) = exe.parent() {
        cmd.current_dir(dir);
    }
    crate::util::hide_window(&mut cmd);
    crate::util::own_process_group(&mut cmd);
    let mut child = cmd.spawn().with_context(|| format!("couldn't start {}", exe.display()))?;
    let _tie = crate::util::tie_to_app(&child);
    let base = format!("http://127.0.0.1:{port}");
    let started = Instant::now();
    let run = async {
        loop {
            if let Some(code) = child.try_wait()? {
                bail!("llama-server stopped while loading the model ({code})");
            }
            if http.get(format!("{base}/health")).timeout(Duration::from_secs(2)).send().await.is_ok_and(|r| r.status().is_success()) {
                break;
            }
            tokio::time::sleep(Duration::from_secs(1)).await;
        }
        let body = json!({ "prompt": test_prompt(), "n_predict": WRITE_TOKENS, "temperature": 0, "cache_prompt": false });
        let reply: Value = http
            .post(format!("{base}/completion"))
            .bearer_auth(&key)
            .json(&body)
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;
        speeds(&reply).ok_or_else(|| anyhow!("llama-server reported no timings"))
    };
    let result = tokio::select! {
        r = tokio::time::timeout(RUN_LIMIT.saturating_sub(started.elapsed()), run) => r.map_err(|_| anyhow!("took longer than 20 minutes"))?,
        _ = cancel.cancelled() => Err(anyhow!("stopped")),
    };
    let _ = child.start_kill();
    let _ = child.wait().await;
    result
}

/// (reading, writing) tokens per second from a llama-server reply's `timings`.
fn speeds(reply: &Value) -> Option<(f64, f64)> {
    let t = reply.get("timings")?;
    let read = t.get("prompt_per_second")?.as_f64().filter(|v| *v > 0.0)?;
    let write = t.get("predicted_per_second")?.as_f64().filter(|v| *v > 0.0)?;
    Some((read, write))
}

/// Seconds for a typical agent step (read a tool result, write a reply) at a run's speeds.
fn step_seconds(r: &TuneRun) -> Option<f64> {
    Some(STEP_READ / r.read_tps? + STEP_WRITE / r.write_tps?)
}

/// Marks and returns the fastest run for a typical agent step.
fn choose(runs: &mut [TuneRun]) -> Option<TuneRun> {
    let best = runs
        .iter()
        .enumerate()
        .filter_map(|(i, r)| step_seconds(r).map(|s| (i, s)))
        .min_by(|a, b| a.1.total_cmp(&b.1))?
        .0;
    runs[best].chosen = true;
    Some(runs[best].clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tries_all_cores_and_all_but_two() {
        assert_eq!(thread_choices(12), vec![12, 10]);
        assert_eq!(thread_choices(4), vec![4, 2]);
        assert_eq!(thread_choices(2), vec![2]);
    }

    #[test]
    fn keeps_the_fastest_step_as_measured_with_mtp() {
        let run = |label: &str, gpu: bool, threads: Option<u32>, read: f64, write: f64| TuneRun {
            label: label.into(),
            gpu,
            threads,
            read_tps: Some(read),
            write_tps: Some(write),
            chosen: false,
        };
        // The laptop with MTP: the GPU writes twice as fast; reading is about the same.
        let mut runs = vec![run("GPU", true, None, 14.0, 2.97), run("CPU, 12 threads", false, Some(12), 13.1, 1.5), run("CPU, 10 threads", false, Some(10), 12.8, 1.48)];
        assert!(choose(&mut runs).unwrap().gpu);
        assert_eq!(runs.iter().filter(|r| r.chosen).count(), 1);
        // Without MTP the CPU wrote faster there (1.40 vs 1.23), which is worth more than its slightly slower reading.
        let mut runs = vec![run("GPU", true, None, 14.0, 1.23), run("CPU, 10 threads", false, Some(10), 12.8, 1.40)];
        assert_eq!(choose(&mut runs).unwrap().threads, Some(10));
    }

    #[test]
    fn reads_speeds_from_llama_server_timings() {
        let reply = json!({ "content": "def", "timings": { "prompt_n": 480, "prompt_per_second": 13.9, "predicted_n": 48, "predicted_per_second": 2.9 } });
        assert_eq!(speeds(&reply), Some((13.9, 2.9)));
        assert_eq!(speeds(&json!({ "content": "" })), None);
    }

    #[test]
    fn the_test_prompt_is_the_same_every_time_and_about_500_tokens() {
        let p = test_prompt();
        assert_eq!(p, test_prompt());
        // Qwen-style tokenizers make every digit a token: about 25 tokens a line, 18 lines.
        assert_eq!(p.lines().filter(|l| l.contains(", 2026-")).count(), 18);
        assert!((600..1400).contains(&p.len()), "{} chars", p.len());
    }

    /// Measures the real model the way the button does, without the app. Close AlienLink first:
    /// two copies of a big model don't fit in memory.
    /// `ALIENLINK_TUNE_MODEL=<gguf> ALIENLINK_TUNE_SERVER=<llama-server> cargo test --lib tune_real -- --ignored --nocapture`
    #[tokio::test]
    #[ignore]
    async fn tune_real_model() {
        let model = std::path::PathBuf::from(std::env::var("ALIENLINK_TUNE_MODEL").unwrap());
        let exe = std::path::PathBuf::from(std::env::var("ALIENLINK_TUNE_SERVER").unwrap());
        let http = reqwest::Client::new();
        for (label, args) in [
            ("GPU with MTP", vec!["-ngl", "auto", "--spec-type", "draft-mtp"]),
            ("CPU 10 threads with MTP", vec!["-ngl", "0", "-t", "10", "--spec-type", "draft-mtp"]),
        ] {
            let args: Vec<String> = args.into_iter().map(String::from).collect();
            let (read, write) = server_test(&http, &exe, &model, &args, &CancellationToken::new()).await.unwrap();
            println!("{label}: reads {read:.1} tok/s, writes {write:.2} tok/s");
        }
    }
}
