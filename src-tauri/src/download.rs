use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use anyhow::{Context, bail};
use futures_util::StreamExt;
use serde::Serialize;
use tauri::{AppHandle, Emitter};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio_util::sync::CancellationToken;

#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct DownloadProgress {
    pub id: String,
    /// "model" | "engine"
    pub kind: String,
    pub label: String,
    pub received: u64,
    pub total: Option<u64>,
    /// Download speed over the last few seconds, in bytes per second. None until it's known.
    pub bytes_per_sec: Option<u64>,
    /// "downloading" | "extracting" | "done" | "error" | "cancelled"
    pub status: String,
    pub error: Option<String>,
    /// Every file of the download matches the SHA-256 its publisher lists.
    pub verified: bool,
}

struct Entry {
    progress: DownloadProgress,
    cancel: CancellationToken,
}

/// Tracks in-flight downloads and broadcasts their progress to the UI as `download-progress` events.
#[derive(Default)]
pub struct Downloads {
    entries: Mutex<HashMap<String, Entry>>,
}

impl Downloads {
    pub fn begin(&self, app: &AppHandle, id: &str, kind: &str, label: &str, total: Option<u64>) -> CancellationToken {
        let cancel = CancellationToken::new();
        let progress = DownloadProgress {
            id: id.into(),
            kind: kind.into(),
            label: label.into(),
            received: 0,
            total,
            bytes_per_sec: None,
            status: "downloading".into(),
            error: None,
            verified: false,
        };
        let _ = app.emit("download-progress", &progress);
        self.entries
            .lock()
            .unwrap()
            .insert(id.into(), Entry { progress, cancel: cancel.clone() });
        cancel
    }

    pub fn update(&self, app: &AppHandle, id: &str, f: impl FnOnce(&mut DownloadProgress)) {
        let snapshot = {
            let mut entries = self.entries.lock().unwrap();
            let Some(e) = entries.get_mut(id) else { return };
            f(&mut e.progress);
            e.progress.clone()
        };
        let _ = app.emit("download-progress", &snapshot);
    }

    /// Reports a download's progress: bytes received so far and, once known, its speed (a file
    /// that's just starting keeps the speed of the one before it).
    pub fn progress(&self, app: &AppHandle, id: &str, received: u64, bytes_per_sec: Option<u64>) {
        self.update(app, id, |p| {
            p.received = received;
            if bytes_per_sec.is_some() {
                p.bytes_per_sec = bytes_per_sec;
            }
        });
    }

    pub fn finish(&self, app: &AppHandle, id: &str, result: &anyhow::Result<()>) {
        let cancelled = self
            .entries
            .lock()
            .unwrap()
            .get(id)
            .map(|e| e.cancel.is_cancelled())
            .unwrap_or(false);
        self.update(app, id, |p| match result {
            Ok(()) => {
                p.status = "done".into();
                if let Some(t) = p.total {
                    p.received = t;
                }
            }
            Err(_) if cancelled => p.status = "cancelled".into(),
            Err(e) => {
                p.status = "error".into();
                p.error = Some(format!("{e:#}"));
            }
        });
    }

    pub fn cancel(&self, id: &str) {
        if let Some(e) = self.entries.lock().unwrap().get(id) {
            e.cancel.cancel();
        }
    }

    pub fn list(&self) -> Vec<DownloadProgress> {
        self.entries.lock().unwrap().values().map(|e| e.progress.clone()).collect()
    }

    pub fn clear_finished(&self) {
        self.entries
            .lock()
            .unwrap()
            .retain(|_, e| e.progress.status == "downloading" || e.progress.status == "extracting");
    }
}

/// Download speed over the last few seconds. It only sees bytes that arrive over the network, so
/// resuming a partial file or skipping one that's already there doesn't show as a burst of speed.
pub struct SpeedMeter {
    /// (when, bytes received so far), oldest first.
    samples: VecDeque<(Instant, u64)>,
}

impl SpeedMeter {
    /// How far back the speed looks: long enough to smooth out bursts, short enough to follow changes.
    const WINDOW: Duration = Duration::from_secs(5);
    /// No speed in the first second: it's too noisy to show.
    const WARMUP: Duration = Duration::from_secs(1);

    /// Starts measuring from `received` bytes (what a resumed file already has) at `now`.
    pub fn new(now: Instant, received: u64) -> Self {
        Self { samples: VecDeque::from([(now, received)]) }
    }

    /// Records the bytes received so far at `now`, and returns the speed in bytes per second once
    /// it's been measured for long enough.
    pub fn sample(&mut self, now: Instant, received: u64) -> Option<u64> {
        self.samples.push_back((now, received));
        // Keep one sample from before the window, so the speed covers the whole window.
        while self.samples.len() > 2 && now.duration_since(self.samples[1].0) >= Self::WINDOW {
            self.samples.pop_front();
        }
        let &(since, from) = self.samples.front()?;
        let secs = now.duration_since(since).as_secs_f64();
        (secs >= Self::WARMUP.as_secs_f64()).then(|| (received.saturating_sub(from) as f64 / secs) as u64)
    }
}

/// A SHA-256 being computed, with aws-lc-rs (the crypto library behind the app's HTTPS).
struct Sha256(aws_lc_rs::digest::Context);

impl Sha256 {
    fn new() -> Self {
        Self(aws_lc_rs::digest::Context::new(&aws_lc_rs::digest::SHA256))
    }

    fn update(&mut self, data: &[u8]) {
        self.0.update(data);
    }

    /// The checksum as 64 lowercase hex digits.
    fn hex(self) -> String {
        self.0.finish().as_ref().iter().map(|b| format!("{b:02x}")).collect()
    }
}

/// The checksum record kept next to `file`: `<file>.sha256`, holding the SHA-256 the file was
/// verified against. While a file downloads, its `.part` file has one too, with the checksum it's
/// being downloaded for.
pub fn checksum_record(file: &Path) -> PathBuf {
    file.with_file_name(format!("{}.sha256", file.file_name().and_then(|n| n.to_str()).unwrap_or("download")))
}

/// A SHA-256 as 64 lowercase hex digits, or None when `s` isn't one.
fn normalize_sha256(s: &str) -> Option<String> {
    let s = s.trim().to_ascii_lowercase();
    (s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())).then_some(s)
}

/// Before resuming `part`: when it was started for a different checksum (the file changed on the
/// server since), its bytes belong to another file, so it's deleted and the download starts over.
/// Then records the checksum this download is for.
async fn prepare_part(part: &Path, expected: &str) -> anyhow::Result<()> {
    let record = checksum_record(part);
    if let Ok(had) = tokio::fs::read_to_string(&record).await {
        if had.trim() != expected {
            let _ = tokio::fs::remove_file(part).await;
        }
    }
    tokio::fs::write(&record, expected).await?;
    Ok(())
}

/// Reads the file at `path` into `hasher`: the part of a resumed download that's already on disk.
async fn hash_file(path: &Path, hasher: &mut Sha256, cancel: &CancellationToken) -> anyhow::Result<()> {
    let mut file = tokio::fs::File::open(path).await?;
    let mut buf = vec![0u8; 8 << 20];
    loop {
        if cancel.is_cancelled() {
            bail!("cancelled");
        }
        let n = file.read(&mut buf).await?;
        if n == 0 {
            return Ok(());
        }
        hasher.update(&buf[..n]);
    }
}

/// Moves a finished `.part` file to `dest` once its SHA-256 matches `expected`, and keeps the
/// checksum next to it as `<dest>.sha256`. A file that doesn't match is deleted. Without a
/// checksum the file is moved unchecked. Returns whether it was verified.
async fn finish_part(part: &Path, dest: &Path, check: Option<(Sha256, &str)>) -> anyhow::Result<bool> {
    let record = checksum_record(part);
    let Some((hasher, expected)) = check else {
        tokio::fs::rename(part, dest).await?;
        return Ok(false);
    };
    let got = hasher.hex();
    if got != expected {
        let _ = tokio::fs::remove_file(part).await;
        let _ = tokio::fs::remove_file(&record).await;
        let name = dest.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        bail!(
            "{name} is damaged: its SHA-256 doesn't match the one its publisher lists, so it was deleted. \
             Download it again. (expected {expected}, got {got})"
        );
    }
    tokio::fs::rename(part, dest).await?;
    tokio::fs::write(checksum_record(dest), expected).await?;
    let _ = tokio::fs::remove_file(&record).await;
    Ok(true)
}

/// Streams `url` to `dest`, resuming from `dest.part` if a previous attempt was interrupted.
/// `on_progress` receives bytes written so far for this file (including resumed bytes) and, once
/// it's known, the download speed in bytes per second.
///
/// With `sha256` (the checksum its publisher lists), the file is hashed as it arrives and only
/// kept when it matches; see [`finish_part`]. Returns whether it was verified.
pub async fn fetch_to_file(
    client: &reqwest::Client,
    url: &str,
    dest: &Path,
    bearer: Option<&str>,
    sha256: Option<&str>,
    cancel: &CancellationToken,
    mut on_progress: impl FnMut(u64, Option<u64>),
) -> anyhow::Result<bool> {
    if let Some(parent) = dest.parent() {
        tokio::fs::create_dir_all(parent).await?;
    }
    let part = dest.with_file_name(format!(
        "{}.part",
        dest.file_name().and_then(|n| n.to_str()).unwrap_or("download")
    ));
    let expected = sha256.and_then(normalize_sha256);
    if let Some(expected) = &expected {
        prepare_part(&part, expected).await?;
    }
    let mut offset = tokio::fs::metadata(&part).await.map(|m| m.len()).unwrap_or(0);
    // The checksum covers the whole file, so a resumed download hashes what it already has first.
    let mut hasher = expected.as_ref().map(|_| Sha256::new());
    if let (Some(h), true) = (hasher.as_mut(), offset > 0) {
        on_progress(offset, None);
        hash_file(&part, h, cancel).await?;
    }
    let check = |hasher: Option<Sha256>| hasher.zip(expected.as_deref());

    let mut req = client.get(url);
    if let Some(token) = bearer.filter(|t| !t.is_empty()) {
        req = req.bearer_auth(token);
    }
    if offset > 0 {
        req = req.header(reqwest::header::RANGE, format!("bytes={offset}-"));
    }
    let resp = req.send().await.with_context(|| format!("request failed: {url}"))?;
    let status = resp.status();
    if status == reqwest::StatusCode::RANGE_NOT_SATISFIABLE && offset > 0 {
        // The partial file is already complete.
        return finish_part(&part, dest, check(hasher)).await;
    }
    if !status.is_success() {
        if status == reqwest::StatusCode::UNAUTHORIZED || status == reqwest::StatusCode::FORBIDDEN {
            bail!("HTTP {status}: this file needs access. Accept the model's license on Hugging Face and add a token in Settings.");
        }
        bail!("HTTP {status} downloading {url}");
    }
    if status != reqwest::StatusCode::PARTIAL_CONTENT {
        offset = 0; // server ignored the range; start over
        if let Some(h) = hasher.as_mut() {
            *h = Sha256::new();
        }
    }

    // Network chunks are small (~16 KB); writing each one is a separate trip to the blocking
    // thread pool. Collecting 8 MB per write keeps the disk from limiting the download.
    let mut file = tokio::io::BufWriter::with_capacity(
        8 << 20,
        tokio::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .append(offset > 0)
            .truncate(offset == 0)
            .open(&part)
            .await?,
    );

    let mut received = offset;
    on_progress(received, None);
    let mut last_emit = Instant::now();
    let mut speed = SpeedMeter::new(last_emit, received);
    let mut stream = resp.bytes_stream();
    loop {
        let chunk = tokio::select! {
            _ = cancel.cancelled() => {
                file.flush().await.ok();
                bail!("cancelled");
            }
            c = stream.next() => c,
            // Nothing arrived for a second: report it, so a stalled download shows its speed
            // falling instead of the last one frozen.
            _ = tokio::time::sleep(Duration::from_secs(1)) => {
                last_emit = Instant::now();
                on_progress(received, speed.sample(last_emit, received));
                continue;
            }
        };
        let Some(chunk) = chunk else { break };
        let chunk = chunk.context("connection dropped")?;
        file.write_all(&chunk).await?;
        if let Some(h) = hasher.as_mut() {
            h.update(&chunk);
        }
        received += chunk.len() as u64;
        if last_emit.elapsed() > Duration::from_millis(250) {
            last_emit = Instant::now();
            on_progress(received, speed.sample(last_emit, received));
        }
    }
    file.flush().await?;
    drop(file);
    on_progress(received, None);
    finish_part(&part, dest, check(hasher)).await
}

/// How long to wait before each new try after the network fails.
const RETRY_DELAYS: [Duration; 5] =
    [Duration::from_secs(2), Duration::from_secs(5), Duration::from_secs(15), Duration::from_secs(30), Duration::from_secs(60)];

/// Whether a download failed because of the network (a dropped connection, a timeout, no
/// connection), so trying again can work. A damaged file or an HTTP error like 404 isn't.
pub fn is_network_error(e: &anyhow::Error) -> bool {
    e.chain().any(|c| {
        c.downcast_ref::<reqwest::Error>()
            .is_some_and(|r| r.is_connect() || r.is_timeout() || r.is_request() || r.is_body() || r.is_decode())
    })
}

/// [`fetch_to_file`], tried again when the network fails, resuming each time from what's on disk.
/// A try that got further than the one before starts the count of tries again, so a long download
/// survives any number of short drops. `on_retry` gets a note to show while it waits, then None.
#[allow(clippy::too_many_arguments)]
pub async fn fetch_with_retries(
    client: &reqwest::Client,
    url: &str,
    dest: &Path,
    bearer: Option<&str>,
    sha256: Option<&str>,
    cancel: &CancellationToken,
    mut on_progress: impl FnMut(u64, Option<u64>),
    mut on_retry: impl FnMut(Option<String>),
) -> anyhow::Result<bool> {
    let mut failures = 0;
    let mut furthest = 0u64;
    loop {
        let mut reached = 0u64;
        let result = fetch_to_file(client, url, dest, bearer, sha256, cancel, |n, speed| {
            reached = n;
            on_progress(n, speed);
        })
        .await;
        let e = match result {
            Ok(verified) => return Ok(verified),
            Err(e) if cancel.is_cancelled() || !is_network_error(&e) => return Err(e),
            Err(e) => e,
        };
        if reached > furthest {
            furthest = reached;
            failures = 0;
        }
        let Some(&wait) = RETRY_DELAYS.get(failures) else { return Err(e) };
        failures += 1;
        eprintln!("download of {url} failed, trying again in {wait:?}: {e:#}");
        on_retry(Some(format!("Connection lost. Trying again in {} s…", wait.as_secs())));
        tokio::select! {
            _ = cancel.cancelled() => bail!("cancelled"),
            _ = tokio::time::sleep(wait) => {}
        }
        on_retry(None);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MB: u64 = 1_000_000;

    #[test]
    fn speed_waits_a_second_then_averages() {
        let t = Instant::now();
        let mut m = SpeedMeter::new(t, 0);
        assert_eq!(m.sample(t + Duration::from_millis(500), MB), None);
        assert_eq!(m.sample(t + Duration::from_secs(2), 4 * MB), Some(2 * MB));
    }

    #[test]
    fn resumed_bytes_are_not_counted_as_speed() {
        let t = Instant::now();
        // 900 MB were already on disk; 10 MB more arrive in 2 seconds.
        let mut m = SpeedMeter::new(t, 900 * MB);
        assert_eq!(m.sample(t + Duration::from_secs(2), 910 * MB), Some(5 * MB));
    }

    #[test]
    fn speed_follows_the_last_few_seconds() {
        let t = Instant::now();
        let mut m = SpeedMeter::new(t, 0);
        // 10 MB/s for 10 seconds, then the connection stalls.
        for s in 1..=10 {
            m.sample(t + Duration::from_secs(s), s * 10 * MB);
        }
        assert_eq!(m.sample(t + Duration::from_secs(11), 100 * MB), Some(8 * MB));
        assert_eq!(m.sample(t + Duration::from_secs(16), 100 * MB), Some(0));
    }

    /// SHA-256 of "hello".
    const HELLO: &str = "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824";

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("alienlink-dl-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn hashed(bytes: &[u8]) -> Sha256 {
        let mut h = Sha256::new();
        h.update(bytes);
        h
    }

    #[test]
    fn checksums_are_normalized() {
        assert_eq!(normalize_sha256(&format!(" {} ", HELLO.to_uppercase())).as_deref(), Some(HELLO));
        assert_eq!(normalize_sha256("abc"), None);
        assert_eq!(normalize_sha256(&"z".repeat(64)), None);
    }

    #[tokio::test]
    async fn a_matching_file_is_kept_with_its_checksum() {
        let dir = temp_dir("match");
        let (part, dest) = (dir.join("m.gguf.part"), dir.join("m.gguf"));
        std::fs::write(&part, b"hello").unwrap();
        std::fs::write(checksum_record(&part), HELLO).unwrap();
        assert!(finish_part(&part, &dest, Some((hashed(b"hello"), HELLO))).await.unwrap());
        assert_eq!(std::fs::read(&dest).unwrap(), b"hello");
        assert_eq!(std::fs::read_to_string(checksum_record(&dest)).unwrap(), HELLO);
        assert!(!part.exists() && !checksum_record(&part).exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn a_damaged_file_is_deleted() {
        let dir = temp_dir("damaged");
        let (part, dest) = (dir.join("m.gguf.part"), dir.join("m.gguf"));
        std::fs::write(&part, b"hellO").unwrap();
        let err = finish_part(&part, &dest, Some((hashed(b"hellO"), HELLO))).await.unwrap_err();
        assert!(err.to_string().contains("m.gguf is damaged"), "{err}");
        assert!(!part.exists() && !dest.exists() && !checksum_record(&dest).exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn without_a_checksum_the_file_is_kept_unverified() {
        let dir = temp_dir("unchecked");
        let (part, dest) = (dir.join("m.gguf.part"), dir.join("m.gguf"));
        std::fs::write(&part, b"anything").unwrap();
        assert!(!finish_part(&part, &dest, None).await.unwrap());
        assert!(dest.exists() && !checksum_record(&dest).exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn a_part_started_for_another_checksum_starts_over() {
        let dir = temp_dir("stale");
        let part = dir.join("m.gguf.part");
        std::fs::write(&part, b"old bytes").unwrap();
        std::fs::write(checksum_record(&part), "a".repeat(64)).unwrap();
        prepare_part(&part, HELLO).await.unwrap();
        assert!(!part.exists(), "a part of another version of the file must not be resumed");
        assert_eq!(std::fs::read_to_string(checksum_record(&part)).unwrap(), HELLO);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Downloads a 1 MB model from Hugging Face and checks it against the checksum its repo lists:
    /// whole, resumed half-way, and with a wrong checksum (refused and deleted).
    /// Run with: cargo test --lib download::tests::real -- --ignored
    #[tokio::test]
    #[ignore]
    async fn real_download_is_verified_whole_and_resumed() {
        const URL: &str = "https://huggingface.co/ggml-org/models/resolve/main/tinyllamas/stories260K.gguf";
        let client = reqwest::Client::new();
        let tree: Vec<serde_json::Value> = client
            .get("https://huggingface.co/api/models/ggml-org/models/tree/main?recursive=true")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let entry = tree.iter().find(|e| e["path"] == "tinyllamas/stories260K.gguf").unwrap();
        let sha = entry["lfs"]["oid"].as_str().unwrap().to_string();
        let dir = temp_dir("real");
        let (dest, part) = (dir.join("stories260K.gguf"), dir.join("stories260K.gguf.part"));
        let cancel = CancellationToken::new();

        assert!(fetch_to_file(&client, URL, &dest, None, Some(&sha), &cancel, |_, _| {}).await.unwrap());
        let bytes = std::fs::read(&dest).unwrap();

        std::fs::remove_file(&dest).unwrap();
        std::fs::write(&part, &bytes[..bytes.len() / 2]).unwrap();
        assert!(fetch_to_file(&client, URL, &dest, None, Some(&sha), &cancel, |_, _| {}).await.unwrap());
        assert_eq!(std::fs::read(&dest).unwrap(), bytes, "the resumed file must be the same file");

        std::fs::remove_file(&dest).unwrap();
        let wrong = "0".repeat(64);
        assert!(fetch_to_file(&client, URL, &dest, None, Some(&wrong), &cancel, |_, _| {}).await.is_err());
        assert!(!dest.exists() && !part.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn only_network_failures_are_tried_again() {
        // Nothing listens on port 1: a connection error, like a dropped network.
        let e = reqwest::Client::new().get("http://127.0.0.1:1/").send().await.unwrap_err();
        assert!(is_network_error(&anyhow::Error::from(e).context("request failed")));
        assert!(!is_network_error(&anyhow::anyhow!("HTTP 404 Not Found downloading x")));
        assert!(!is_network_error(&anyhow::anyhow!("m.gguf is damaged")));
    }

    #[tokio::test]
    async fn a_part_without_a_record_is_resumed() {
        // Started before downloads were checked: kept, and checked when it finishes.
        let dir = temp_dir("old-part");
        let part = dir.join("m.gguf.part");
        std::fs::write(&part, b"hel").unwrap();
        prepare_part(&part, HELLO).await.unwrap();
        assert_eq!(std::fs::read(&part).unwrap(), b"hel");
        let mut h = Sha256::new();
        hash_file(&part, &mut h, &CancellationToken::new()).await.unwrap();
        h.update(b"lo");
        assert_eq!(h.hex(), HELLO);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
