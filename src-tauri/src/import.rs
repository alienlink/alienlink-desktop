//! Adding GGUF model files from this computer (another folder, a USB drive, a file another app
//! downloaded) to the model library.
//!
//! Each model gets its own folder in the models folder, so its vision file can't be mixed up with
//! another model's. On the same drive the files are hard-linked: added at once, with no extra disk
//! space, and the original stays where it was. From another drive they are copied, with progress.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, bail};
use serde::Serialize;
use tauri::AppHandle;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio_util::sync::CancellationToken;

use crate::download::SpeedMeter;
use crate::fit::Header;
use crate::models::{QUANT_RE, SPLIT_RE};
use crate::state::AppState;

/// What adding the picked files started, and why any of them couldn't be added.
#[derive(Serialize, Debug, Default)]
#[serde(rename_all = "camelCase")]
pub struct ImportResult {
    /// One progress entry (kind "import") for each model being added.
    pub started: Vec<String>,
    /// A sentence for each file that wasn't added, saying why.
    pub problems: Vec<String>,
}

/// What adding one model brings into the library.
#[derive(Debug, PartialEq)]
struct Plan {
    /// Name to show, and the folder it gets in the models folder.
    name: String,
    /// The model's file, or every part of a split model, in order.
    model: Vec<PathBuf>,
    /// The vision file (mmproj) that goes with it, if any.
    vision: Option<PathBuf>,
}

impl Plan {
    fn files(&self) -> impl Iterator<Item = &PathBuf> {
        self.model.iter().chain(&self.vision)
    }
}

fn file_name(p: &Path) -> String {
    p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default()
}

fn is_projector(path: &Path, header: &Header) -> bool {
    file_name(path).to_lowercase().contains("mmproj") || header.is_projector()
}

/// The model a file is a build of, for comparing files in one folder: its name without the
/// quantization, the split-part suffix or `.gguf` ("Qwen3-8B-UD-Q4_K_XL.gguf" → "qwen3-8b").
fn model_base(name: &str) -> String {
    let stem = SPLIT_RE.captures(name).map(|c| c[1].to_string()).unwrap_or_else(|| {
        let lower = name.to_lowercase();
        if lower.ends_with(".gguf") { name[..name.len() - 5].to_string() } else { name.to_string() }
    });
    let without = QUANT_RE.replace(&stem, "");
    without.trim_matches(|c: char| c == '-' || c == '_' || c == '.' || c == ' ').to_lowercase()
}

/// The vision file next to `model`, when its folder holds builds of that one model only (like a
/// Hugging Face repo, or LM Studio's folders). In a mixed folder such as Downloads there's no
/// telling which model a vision file belongs to, and a wrong one stops the model from loading.
fn own_vision_file(model: &Path) -> Option<PathBuf> {
    let found = crate::engine::find_mmproj(model)?;
    let dir = model.parent()?;
    let base = model_base(&file_name(model));
    let others_match = std::fs::read_dir(dir).ok()?.filter_map(Result::ok).map(|e| e.path()).all(|p| {
        let name = file_name(&p);
        let lower = name.to_lowercase();
        if !p.is_file() || !lower.ends_with(".gguf") || lower.contains("mmproj") {
            return true;
        }
        model_base(&name) == base || crate::fit::read_header(&p).is_addon()
    });
    others_match.then_some(found)
}

/// Works out what to bring in for `source`: the model, every part of a split model, and its
/// vision file (`vision` when one was picked with it). Fails with a sentence the user can act on
/// for files that aren't a model llama.cpp can load on its own.
fn plan(source: &Path, vision: Option<&Path>) -> anyhow::Result<Plan> {
    let name = file_name(source);
    if !source.is_file() {
        bail!("{name} wasn't found. It may have been moved or deleted.");
    }
    if !name.to_lowercase().ends_with(".gguf") {
        bail!(
            "{name} isn't a GGUF file. AlienLink runs GGUF models, the format llama.cpp uses: look for a \
             version of this model whose file ends in .gguf, for example on Hugging Face."
        );
    }
    let header = crate::fit::read_header(source);
    if !header.gguf {
        bail!("{name} doesn't start like a GGUF file. It may be damaged, or only partly downloaded.");
    }
    if is_projector(source, &header) {
        bail!(
            "{name} is a vision file (mmproj): an add-on that lets a model read images, not a model on its own. \
             Pick it together with its model."
        );
    }
    if header.is_drafter() {
        bail!(
            "{name} is a speculative-decoding drafter ({}): an add-on that speeds up the bigger model it was made \
             for, not a model on its own.",
            header.arch.as_deref().unwrap_or_default()
        );
    }
    let model = match crate::models::split_set(source) {
        Some(set) => {
            if !set.missing.is_empty() {
                let list = set.missing.iter().map(u32::to_string).collect::<Vec<_>>().join(", ");
                bail!(
                    "{name} is one of {} parts of a split model, and part {list} isn't in the same folder. Put all \
                     its parts in one folder, then add it again.",
                    set.names.len()
                );
            }
            let mut files: Vec<PathBuf> = set.names.iter().filter(|p| p.exists()).cloned().collect();
            files.extend(set.loose.into_iter().map(|(_, p)| p));
            files
        }
        None => {
            if let Some(s) = header.split {
                bail!(
                    "{name} is part {} of {} of a split model, not a model on its own. Add its first part; the \
                     other parts in the same folder come with it.",
                    s.part,
                    s.count
                );
            }
            if crate::models::not_a_whole_model(&header, false) {
                bail!(
                    "{name} isn't a model llama.cpp can load: it's a patch or data file that another tool applies \
                     to a model."
                );
            }
            vec![source.to_path_buf()]
        }
    };
    let first = file_name(&model[0]);
    let shown = SPLIT_RE.captures(&first).map(|c| c[1].to_string()).unwrap_or_else(|| first[..first.len() - 5].to_string());
    let vision = match vision {
        Some(v) => Some(v.to_path_buf()),
        None => own_vision_file(&model[0]),
    };
    Ok(Plan { name: shown, model, vision })
}

/// The folder for a model in the models folder: named after it, or "name (2)" and so on when
/// that's taken. Fails when the same model is already there.
fn destination(root: &Path, plan: &Plan) -> anyhow::Result<PathBuf> {
    for n in 1..1000 {
        let folder = if n == 1 { plan.name.clone() } else { format!("{} ({n})", plan.name) };
        let dir = root.join(&folder);
        if !dir.exists() || only_leftovers(&dir) {
            return Ok(dir);
        }
        let same = |f: &PathBuf| {
            let (a, b) = (std::fs::metadata(f), std::fs::metadata(dir.join(file_name(f))));
            matches!((a, b), (Ok(a), Ok(b)) if a.len() == b.len())
        };
        if plan.model.iter().all(same) {
            bail!("{} is already in My models.", plan.name);
        }
    }
    bail!("couldn't find a free folder name for {} in the models folder", plan.name)
}

/// A folder holding nothing but unfinished copies (from an add that was cut off by a crash).
fn only_leftovers(dir: &Path) -> bool {
    std::fs::read_dir(dir).is_ok_and(|entries| {
        entries.filter_map(Result::ok).all(|e| e.file_name().to_string_lossy().ends_with(".part"))
    })
}

fn part_path(dest: &Path) -> PathBuf {
    let mut s = dest.as_os_str().to_owned();
    s.push(".part");
    PathBuf::from(s)
}

/// Copies `src` to `dest` through a `.part` file, reporting bytes copied and speed. The `.part`
/// file is removed when the copy fails or is cancelled.
async fn copy_file(
    src: &Path,
    dest: &Path,
    cancel: &CancellationToken,
    mut on_progress: impl FnMut(u64, Option<u64>),
) -> anyhow::Result<()> {
    let part = part_path(dest);
    let result = async {
        let mut from = tokio::fs::File::open(src).await.with_context(|| format!("couldn't open {}", src.display()))?;
        let expected = from.metadata().await?.len();
        let mut to = tokio::fs::File::create(&part).await.with_context(|| format!("couldn't create {}", part.display()))?;
        let mut buf = vec![0u8; 8 << 20];
        let mut copied = 0u64;
        let mut last_emit = Instant::now();
        let mut speed = SpeedMeter::new(last_emit, 0);
        loop {
            if cancel.is_cancelled() {
                bail!("cancelled");
            }
            let n = from.read(&mut buf).await.with_context(|| format!("couldn't read {}", src.display()))?;
            if n == 0 {
                break;
            }
            to.write_all(&buf[..n]).await.with_context(|| format!("couldn't write {}", part.display()))?;
            copied += n as u64;
            if last_emit.elapsed() > Duration::from_millis(250) {
                last_emit = Instant::now();
                on_progress(copied, speed.sample(last_emit, copied));
            }
        }
        to.flush().await?;
        drop(to);
        if copied != expected {
            bail!("{} changed while it was being copied. Try again once nothing is writing to it.", file_name(src));
        }
        on_progress(copied, None);
        tokio::fs::rename(&part, dest).await?;
        anyhow::Ok(())
    }
    .await;
    if result.is_err() {
        let _ = tokio::fs::remove_file(&part).await;
    }
    result
}

fn gigabytes(bytes: u64) -> String {
    format!("{:.1} GB", bytes as f64 / 1e9)
}

/// Fails when the drive of `dir` has less than `needed` bytes free (with 1 GB to spare).
fn check_space(dir: &Path, needed: u64) -> anyhow::Result<()> {
    let disks = sysinfo::Disks::new_with_refreshed_list().ok();
    let (Some(free), _) = crate::environment::disk_for(dir, disks.as_ref()) else { return Ok(()) };
    if free < needed + (1 << 30) {
        bail!(
            "Not enough free space to copy it into the models folder: it needs {} and the drive has {} free. \
             Free up space, or choose a models folder on another drive in Settings.",
            gigabytes(needed),
            gigabytes(free)
        );
    }
    Ok(())
}

/// Brings a plan's files into `dir`: a hard link where it can (same drive), a copy otherwise.
async fn bring(state: &AppState, app: &AppHandle, id: &str, plan: &Plan, dir: &Path, cancel: &CancellationToken) -> anyhow::Result<()> {
    tokio::fs::create_dir_all(dir).await.with_context(|| format!("couldn't create {}", dir.display()))?;
    let sizes: Vec<u64> = plan.files().map(|f| std::fs::metadata(f).map_or(0, |m| m.len())).collect();
    let mut done = 0u64;
    let mut space_checked = false;
    for (i, f) in plan.files().enumerate() {
        let dest = dir.join(file_name(f));
        if std::fs::hard_link(f, &dest).is_err() {
            if !space_checked {
                check_space(dir, sizes[i..].iter().sum())?;
                space_checked = true;
            }
            let base = done;
            copy_file(f, &dest, cancel, |n, speed| state.downloads.progress(app, id, base + n, speed)).await?;
        }
        done += sizes[i];
        state.downloads.progress(app, id, done, None);
    }
    Ok(())
}

/// Adds the picked files to the library in the background: each model with its split parts and
/// vision file. At most one vision file can be picked; it goes with the models picked with it.
pub async fn import(state: Arc<AppState>, app: AppHandle, paths: Vec<String>) -> ImportResult {
    let mut result = ImportResult::default();
    let paths: Vec<PathBuf> = paths.into_iter().map(PathBuf::from).collect();
    let (visions, models): (Vec<PathBuf>, Vec<PathBuf>) =
        paths.into_iter().partition(|p| is_projector(p, &crate::fit::read_header(p)));
    if models.is_empty() {
        if let Some(v) = visions.first() {
            result.problems.push(format!(
                "{} is a vision file (mmproj): an add-on that lets a model read images, not a model on its own. \
                 Pick it together with its model.",
                file_name(v)
            ));
        }
        return result;
    }
    if visions.len() > 1 {
        result.problems.push(
            "More than one vision file (mmproj) was picked, so none was added: pick one, together with its model."
                .to_string(),
        );
    }
    let vision = (visions.len() == 1).then(|| visions[0].as_path());

    let root = state.models_dir().await;
    let root_real = dunce::canonicalize(&root).unwrap_or_else(|_| root.clone());
    let mut plans: Vec<Plan> = Vec::new();
    for m in &models {
        if dunce::canonicalize(m).is_ok_and(|p| p.starts_with(&root_real)) {
            result.problems.push(format!("{} is already in the models folder, so it's in My models.", file_name(m)));
            continue;
        }
        match plan(m, vision) {
            // Two parts of one split model picked: add it once.
            Ok(p) if plans.iter().any(|q| q.model == p.model) => {}
            Ok(p) => plans.push(p),
            Err(e) => result.problems.push(format!("{e:#}")),
        }
    }
    for p in plans {
        match destination(&root, &p) {
            Ok(dir) => result.started.push(start(state.clone(), app.clone(), p, dir)),
            Err(e) => result.problems.push(format!("{e:#}")),
        }
    }
    result
}

/// Starts bringing one model in, shown with the downloads (kind "import"). Returns its id.
fn start(state: Arc<AppState>, app: AppHandle, plan: Plan, dir: PathBuf) -> String {
    let id = uuid::Uuid::new_v4().to_string();
    let total: u64 = plan.files().map(|f| std::fs::metadata(f).map_or(0, |m| m.len())).sum();
    let label = format!("{} · from this computer", plan.name);
    let cancel = state.downloads.begin(&app, &id, "import", &label, Some(total));
    let task_id = id.clone();
    tokio::spawn(async move {
        let id = task_id;
        let result = bring(&state, &app, &id, &plan, &dir, &cancel).await;
        if result.is_err() {
            // Half a model would show as an incomplete one: take back what was brought.
            for f in plan.files() {
                let dest = dir.join(file_name(f));
                let _ = tokio::fs::remove_file(&dest).await;
                let _ = tokio::fs::remove_file(part_path(&dest)).await;
            }
            let _ = tokio::fs::remove_dir(&dir).await;
        } else {
            make_default_if_first(&state, &plan, &dir).await;
        }
        state.downloads.finish(&app, &id, &result);
    });
    id
}

/// The first model in the library becomes the default, as it does for a download.
async fn make_default_if_first(state: &AppState, plan: &Plan, dir: &Path) {
    let first = dir.join(file_name(&plan.model[0]));
    let header = crate::fit::read_header(&first);
    if crate::models::unsupported_arch(state, &header, SPLIT_RE.is_match(&file_name(&first))).is_some() {
        return;
    }
    let root = state.models_dir().await;
    let Ok(rel) = first.strip_prefix(&root) else { return };
    let mut s = state.settings.write().await;
    if s.default_model.is_none() {
        s.default_model = Some(rel.to_string_lossy().replace('\\', "/"));
        if let Err(e) = crate::settings::save(&state.settings_file(), &s) {
            eprintln!("couldn't save the default model: {e:#}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A minimal GGUF file: the magic, version 3, no tensors, and the given string keys.
    fn gguf(path: &Path, keys: &[(&str, &str)], padding: usize) {
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        b.extend_from_slice(&(keys.len() as u64).to_le_bytes());
        for (k, v) in keys {
            b.extend_from_slice(&(k.len() as u64).to_le_bytes());
            b.extend_from_slice(k.as_bytes());
            b.extend_from_slice(&8u32.to_le_bytes());
            b.extend_from_slice(&(v.len() as u64).to_le_bytes());
            b.extend_from_slice(v.as_bytes());
        }
        b.resize(b.len() + padding, 0);
        std::fs::write(path, b).unwrap();
    }

    /// A folder for one test, removed when it ends.
    struct TempDir(PathBuf);

    impl TempDir {
        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn tempdir() -> TempDir {
        let dir = std::env::temp_dir().join(format!("alienlink-import-{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&dir).unwrap();
        TempDir(dir)
    }

    fn model(path: &Path) {
        gguf(path, &[("general.architecture", "qwen3")], 1000);
    }

    #[test]
    fn model_base_drops_quant_and_parts() {
        assert_eq!(model_base("Qwen3-8B-Q4_K_M.gguf"), "qwen3-8b");
        assert_eq!(model_base("Qwen3-8B-UD-Q4_K_XL.gguf"), "qwen3-8b");
        assert_eq!(model_base("Qwen3-8B-Q8_0.gguf"), "qwen3-8b");
        assert_eq!(model_base("Big-IQ1_S-00001-of-00002.gguf"), "big");
        assert_eq!(model_base("model.gguf"), "model");
        assert_ne!(model_base("gemma-3-4b-it-Q4_K_M.gguf"), model_base("Qwen3-8B-Q4_K_M.gguf"));
    }

    #[test]
    fn vision_file_comes_along_only_in_a_one_model_folder() {
        let t = tempdir();
        let repo = t.path().join("repo");
        std::fs::create_dir(&repo).unwrap();
        model(&repo.join("Qwen3-8B-Q4_K_M.gguf"));
        model(&repo.join("Qwen3-8B-Q8_0.gguf"));
        gguf(&repo.join("mmproj-F16.gguf"), &[("general.architecture", "clip")], 10);
        let p = plan(&repo.join("Qwen3-8B-Q4_K_M.gguf"), None).unwrap();
        assert_eq!(p.name, "Qwen3-8B-Q4_K_M");
        assert_eq!(p.vision, Some(repo.join("mmproj-F16.gguf")));

        // Downloads: two different models and one vision file. It isn't guessed.
        let mixed = t.path().join("Downloads");
        std::fs::create_dir(&mixed).unwrap();
        model(&mixed.join("Qwen3-8B-Q4_K_M.gguf"));
        model(&mixed.join("gemma-3-4b-it-Q4_K_M.gguf"));
        gguf(&mixed.join("mmproj-F16.gguf"), &[("general.architecture", "clip")], 10);
        assert_eq!(plan(&mixed.join("Qwen3-8B-Q4_K_M.gguf"), None).unwrap().vision, None);
        // Picked with it, it comes along.
        let picked = mixed.join("mmproj-F16.gguf");
        assert_eq!(plan(&mixed.join("Qwen3-8B-Q4_K_M.gguf"), Some(&picked)).unwrap().vision, Some(picked));
    }

    #[test]
    fn split_model_brings_every_part_or_says_which_is_missing() {
        let t = tempdir();
        for i in 1..=3 {
            model(&t.path().join(format!("Big-Q4_K_M-0000{i}-of-00003.gguf")));
        }
        // Picking any part brings all three, in order.
        let p = plan(&t.path().join("Big-Q4_K_M-00002-of-00003.gguf"), None).unwrap();
        assert_eq!(p.name, "Big-Q4_K_M");
        assert_eq!(p.model.len(), 3);
        assert!(file_name(&p.model[0]).contains("00001-of"));

        std::fs::remove_file(t.path().join("Big-Q4_K_M-00003-of-00003.gguf")).unwrap();
        let e = plan(&t.path().join("Big-Q4_K_M-00001-of-00003.gguf"), None).unwrap_err().to_string();
        assert!(e.contains("part 3 isn't in the same folder"), "{e}");
    }

    #[test]
    fn files_that_are_not_models_are_explained() {
        let t = tempdir();
        let st = t.path().join("model.safetensors");
        std::fs::write(&st, b"{}").unwrap();
        assert!(plan(&st, None).unwrap_err().to_string().contains("isn't a GGUF file"));

        let fake = t.path().join("fake.gguf");
        std::fs::write(&fake, b"not a model").unwrap();
        assert!(plan(&fake, None).unwrap_err().to_string().contains("doesn't start like a GGUF file"));

        let vision = t.path().join("encoder.gguf");
        gguf(&vision, &[("general.architecture", "clip")], 10);
        assert!(plan(&vision, None).unwrap_err().to_string().contains("vision file"));

        let drafter = t.path().join("drafter.gguf");
        gguf(&drafter, &[("general.architecture", "dflash")], 10);
        assert!(plan(&drafter, None).unwrap_err().to_string().contains("drafter"));

        let missing = t.path().join("gone.gguf");
        assert!(plan(&missing, None).unwrap_err().to_string().contains("wasn't found"));
    }

    #[test]
    fn destination_skips_taken_folders_and_spots_repeats() {
        let t = tempdir();
        let (src, root) = (t.path().join("src"), t.path().join("models"));
        std::fs::create_dir_all(&src).unwrap();
        std::fs::create_dir_all(root.join("Qwen3-8B-Q4_K_M")).unwrap();
        model(&src.join("Qwen3-8B-Q4_K_M.gguf"));
        let p = plan(&src.join("Qwen3-8B-Q4_K_M.gguf"), None).unwrap();
        // A folder by that name holding something else: the next name.
        std::fs::write(root.join("Qwen3-8B-Q4_K_M").join("notes.txt"), b"x").unwrap();
        assert_eq!(destination(&root, &p).unwrap(), root.join("Qwen3-8B-Q4_K_M (2)"));
        // A folder with only an unfinished copy left: reused.
        std::fs::create_dir_all(root.join("Qwen3-8B-Q4_K_M (2)")).unwrap();
        std::fs::write(root.join("Qwen3-8B-Q4_K_M (2)").join("Qwen3-8B-Q4_K_M.gguf.part"), b"x").unwrap();
        assert_eq!(destination(&root, &p).unwrap(), root.join("Qwen3-8B-Q4_K_M (2)"));
        // The same file already added.
        std::fs::copy(src.join("Qwen3-8B-Q4_K_M.gguf"), root.join("Qwen3-8B-Q4_K_M").join("Qwen3-8B-Q4_K_M.gguf")).unwrap();
        assert!(destination(&root, &p).unwrap_err().to_string().contains("already in My models"));
    }

    #[tokio::test]
    async fn copy_reports_progress_and_cancels_cleanly() {
        let t = tempdir();
        let src = t.path().join("a.gguf");
        std::fs::write(&src, vec![7u8; 20 << 20]).unwrap();
        let dest = t.path().join("b.gguf");
        let mut last = 0;
        copy_file(&src, &dest, &CancellationToken::new(), |n, _| last = n).await.unwrap();
        assert_eq!(last, 20 << 20);
        assert_eq!(std::fs::read(&dest).unwrap(), std::fs::read(&src).unwrap());
        assert!(!part_path(&dest).exists());

        let cancel = CancellationToken::new();
        cancel.cancel();
        let dest2 = t.path().join("c.gguf");
        assert!(copy_file(&src, &dest2, &cancel, |_, _| {}).await.is_err());
        assert!(!dest2.exists() && !part_path(&dest2).exists());
    }
}
