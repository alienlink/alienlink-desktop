//! Hugging Face GGUF discovery and downloads, plus the local model library.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock};

use anyhow::{Context, anyhow, bail};
use regex::Regex;
use serde::{Deserialize, Serialize};
use tauri::AppHandle;

use crate::fit::{Moe, SplitInfo};
use crate::state::AppState;

const HF: &str = "https://huggingface.co";

pub(crate) static SPLIT_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$").unwrap());
pub(crate) static QUANT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(UD-)?(IQ\d_[A-Z0-9_]+|Q\d_K(_[A-Z]+)?|Q\d_\d|Q\d_K_XL|MXFP4(_MOE)?|BF16|F16|F32)\b").unwrap()
});

#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct HfModel {
    pub id: String,
    pub downloads: u64,
    pub likes: u64,
    pub last_modified: Option<String>,
    pub pipeline_tag: Option<String>,
    /// `general.architecture` of its GGUF files, as Hugging Face reports it.
    pub arch: Option<String>,
    /// Parameter count, as Hugging Face reads it from the GGUF files.
    pub params: Option<u64>,
    /// `arch`, when the installed llama.cpp doesn't know it.
    pub unsupported: Option<String>,
}

#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct HfVariant {
    /// Display name, e.g. "Qwen3-8B-Q4_K_M".
    pub name: String,
    pub quant: Option<String>,
    /// Repo-relative paths; more than one for split GGUFs.
    pub files: Vec<String>,
    /// Size of each file in `files`.
    pub sizes: Vec<u64>,
    pub size: u64,
    /// Vision projector (mmproj) rather than a language model.
    pub is_projector: bool,
    pub downloaded: bool,
    /// Parts of a split model (1-based) that the repo doesn't have, so it can't run.
    pub missing: Vec<u32>,
    /// This file is one part of a split model, not a model on its own (from its header).
    pub part: Option<SplitInfo>,
    /// A speculative-decoding drafter (its header says so): an add-on that speeds up the model
    /// it was made for, not a model on its own.
    pub drafter: bool,
    /// The architecture in its header, when the installed llama.cpp doesn't know it (a newer
    /// engine may, or the file is made for another program).
    pub unsupported: Option<String>,
    /// Mixture of experts (from the header of its first file), when it is one.
    pub moe: Option<Moe>,
}

#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct LocalModel {
    /// Path relative to the models folder, with forward slashes. Used as the model's id.
    pub id: String,
    pub name: String,
    pub repo: Option<String>,
    pub quant: Option<String>,
    pub size: u64,
    /// A vision projector (mmproj) is downloaded next to it, so it can read images.
    pub vision: bool,
    pub path: String,
    /// Largest context that fits next to this model in GPU memory, when AlienLink knows the
    /// GPU's share of memory (Macs) and can read the model's header.
    pub fit_ctx: Option<u32>,
    /// Parts of this split model (1-based) that aren't on disk, so it can't load.
    pub missing: Vec<u32>,
    /// This file is one part of a split model (its header says so), not a model on its own. It
    /// loads together with that model's first part.
    pub part: Option<SplitInfo>,
    /// A speculative-decoding drafter: an add-on for a bigger model, not a model on its own.
    pub drafter: bool,
    /// A vision encoder whose name doesn't say so (files named "mmproj" aren't listed at all):
    /// an add-on, not a model on its own.
    pub projector: bool,
    /// The architecture in its header, when the installed llama.cpp doesn't know it.
    pub unsupported: Option<String>,
    /// Mixture of experts, when it is one: a model bigger than memory can still run from the SSD.
    pub moe: Option<Moe>,
    /// A drafter from the same repo is downloaded, so this model loads with it and replies faster.
    pub speculative: bool,
    /// Every file of it matched the SHA-256 its publisher lists when it was downloaded.
    pub verified: bool,
    /// It has built-in multi-token prediction layers, which make replies faster (Settings › Engine).
    pub mtp: bool,
    /// The sampling settings its maker recommends (Settings › Replies, "Model's recommended").
    pub sampling: Option<crate::fit::RecommendedSampling>,
}

/// Downloads the vision projector for a local model from its Hugging Face repo (F16 preferred).
/// Returns the download id. The model reloads with it automatically if it's the loaded one.
pub async fn download_vision(state: Arc<AppState>, app: AppHandle, model_id: &str) -> anyhow::Result<String> {
    let parts: Vec<&str> = model_id.split('/').collect();
    if parts.len() < 3 {
        bail!("This model wasn't downloaded from Hugging Face, so AlienLink can't find its vision file.");
    }
    let repo = format!("{}/{}", parts[0], parts[1]);
    let projectors: Vec<HfVariant> = repo_files(&state, &repo, true).await?.into_iter().filter(|v| v.is_projector).collect();
    let pick = projectors
        .iter()
        .find(|v| v.name.to_lowercase().contains("f16") && !v.name.to_lowercase().contains("bf16"))
        .or_else(|| projectors.first())
        .ok_or_else(|| anyhow::anyhow!("{repo} has no vision projector (mmproj) file, so this model can't read images."))?
        .clone();
    start_download(state, app, repo, pick.files, pick.sizes).await
}

fn auth(req: reqwest::RequestBuilder, token: Option<&str>) -> reqwest::RequestBuilder {
    match token.filter(|t| !t.trim().is_empty()) {
        Some(t) => req.bearer_auth(t.trim()),
        None => req,
    }
}

pub fn quant_of(name: &str) -> Option<String> {
    QUANT_RE.captures(name).map(|c| c[0].to_uppercase())
}

/// GGUF repos on Hugging Face matching `query`, most downloaded first. `task` narrows them to one
/// Hugging Face task (pipeline tag, e.g. "text-generation").
pub async fn search(state: &AppState, query: &str, task: Option<&str>) -> anyhow::Result<Vec<HfModel>> {
    #[derive(Deserialize)]
    #[serde(rename_all = "camelCase")]
    struct Raw {
        id: String,
        #[serde(default)]
        downloads: u64,
        #[serde(default)]
        likes: u64,
        last_modified: Option<String>,
        pipeline_tag: Option<String>,
        gguf: Option<Gguf>,
    }
    #[derive(Deserialize)]
    struct Gguf {
        total: Option<u64>,
        architecture: Option<String>,
    }
    let token = state.settings.read().await.hf_token.clone();
    // Asking for the GGUF summary replaces the default fields, so name those too.
    let mut url = format!(
        "{HF}/api/models?search={}&filter=gguf&sort=downloads&direction=-1&limit=40\
         &expand%5B%5D=downloads&expand%5B%5D=likes&expand%5B%5D=lastModified&expand%5B%5D=pipeline_tag&expand%5B%5D=gguf",
        urlencoding::encode(query.trim())
    );
    if let Some(task) = task.filter(|t| !t.is_empty()) {
        if !task.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-') {
            bail!("unknown task: {task}");
        }
        url.push_str(&format!("&pipeline_tag={task}"));
    }
    let raw: Vec<Raw> = auth(state.http.get(url), token.as_deref())
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    Ok(raw
        .into_iter()
        .map(|r| {
            let (params, arch) = r.gguf.map_or((None, None), |g| (g.total, g.architecture));
            let unsupported = arch.clone().filter(|a| state.engine.knows_arch(a) == Some(false));
            HfModel {
                id: r.id,
                downloads: r.downloads,
                likes: r.likes,
                last_modified: r.last_modified,
                pipeline_tag: r.pipeline_tag,
                arch,
                params,
                unsupported,
            }
        })
        .collect())
}

/// What a model can do, from the GGUF summary Hugging Face keeps for a repo (read from one of its
/// files) and its model card: shown before downloading.
#[derive(Serialize, Clone, Debug, Default)]
#[serde(rename_all = "camelCase")]
pub struct RepoAbilities {
    /// Hugging Face read a GGUF header in this repo; without it nothing below is known.
    pub known: bool,
    pub architecture: Option<String>,
    /// The architecture, when the installed llama.cpp doesn't know it.
    pub unsupported: Option<String>,
    /// The longest context the model was trained for, in tokens.
    pub context_length: Option<u64>,
    /// It has a chat template: it can hold a conversation (base models and encoders have none).
    pub chat: bool,
    /// Its chat template takes tool definitions: agents can use their tools with it.
    pub tools: bool,
    /// Its chat template has a thinking (reasoning) part.
    pub thinking: bool,
    /// The repo has a vision file (mmproj), so the model can read images.
    pub vision: bool,
    /// Languages its model card lists.
    pub languages: Vec<String>,
}

/// What a chat template says the model can do: (tools, thinking).
pub fn template_abilities(template: &str) -> (bool, bool) {
    // Templates that take tools loop over a `tools` variable (`{% if tools %}`, `tools | tojson`).
    let tools = template.contains("tools");
    let thinking = ["<think>", "enable_thinking", "reasoning_content", "reasoning_effort", "thinking"]
        .iter()
        .any(|k| template.contains(k));
    (tools, thinking)
}

#[cfg(test)]
#[test]
fn reads_abilities_from_chat_templates() {
    // Qwen3: tools and <think>. Gemma 3: neither. Llama 3.1: tools only. gpt-oss: reasoning_effort.
    assert_eq!(template_abilities("{%- if tools %}…<think>\n\n</think>"), (true, true));
    assert_eq!(template_abilities("{{ bos_token }}<start_of_turn>user\n{{ message['content'] }}"), (false, false));
    assert_eq!(template_abilities("{%- if tools is not none %}{{- tools | tojson }}"), (true, false));
    assert_eq!(template_abilities("{%- if tools %}Reasoning: {{ reasoning_effort }}"), (true, true));
}

pub async fn repo_abilities(state: &AppState, repo: &str) -> anyhow::Result<RepoAbilities> {
    #[derive(Deserialize)]
    struct Raw {
        gguf: Option<Gguf>,
        #[serde(rename = "cardData")]
        card: Option<Card>,
        #[serde(default)]
        siblings: Vec<Sibling>,
    }
    #[derive(Deserialize)]
    struct Sibling {
        rfilename: String,
    }
    #[derive(Deserialize)]
    struct Gguf {
        architecture: Option<String>,
        context_length: Option<u64>,
        chat_template: Option<String>,
    }
    #[derive(Deserialize)]
    struct Card {
        #[serde(default)]
        language: Languages,
    }
    /// A model card's `language`: one code or a list.
    #[derive(Deserialize, Default)]
    #[serde(untagged)]
    enum Languages {
        One(String),
        Many(Vec<String>),
        #[default]
        None,
    }
    validate_repo(repo)?;
    let token = state.settings.read().await.hf_token.clone();
    let url = format!("{HF}/api/models/{repo}?expand%5B%5D=gguf&expand%5B%5D=cardData&expand%5B%5D=siblings");
    let raw: Raw = auth(state.http.get(url), token.as_deref())
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    let languages = match raw.card.map(|c| c.language).unwrap_or_default() {
        Languages::One(l) => vec![l],
        Languages::Many(l) => l,
        Languages::None => Vec::new(),
    };
    let vision = raw.siblings.iter().any(|s| s.rfilename.to_lowercase().contains("mmproj"));
    let Some(g) = raw.gguf else {
        return Ok(RepoAbilities { languages, vision, ..Default::default() });
    };
    let template = g.chat_template.unwrap_or_default();
    let (tools, thinking) = template_abilities(&template);
    let unsupported = g.architecture.clone().filter(|a| state.engine.knows_arch(a) == Some(false));
    Ok(RepoAbilities {
        known: true,
        architecture: g.architecture,
        unsupported,
        context_length: g.context_length,
        chat: !template.trim().is_empty(),
        tools,
        thinking,
        vision,
        languages,
    })
}

/// A large file stored with Git LFS, as Hugging Face's file list describes it.
#[derive(Deserialize)]
struct Lfs {
    size: u64,
    /// The file's SHA-256.
    #[serde(default)]
    oid: Option<String>,
}

/// One entry of a repo's file list.
#[derive(Deserialize)]
struct TreeEntry {
    #[serde(rename = "type")]
    kind: String,
    path: String,
    #[serde(default)]
    size: u64,
    lfs: Option<Lfs>,
}

/// Every file and folder in a Hugging Face repo.
async fn repo_tree(state: &AppState, repo: &str, token: Option<&str>) -> anyhow::Result<Vec<TreeEntry>> {
    validate_repo(repo)?;
    let url = format!("{HF}/api/models/{repo}/tree/main?recursive=true");
    Ok(auth(state.http.get(url), token)
        .timeout(std::time::Duration::from_secs(30))
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?)
}

/// The SHA-256 of each large file in a Hugging Face repo, by path, as the repo lists them. Model
/// files are large files, so a download can be checked against these.
pub async fn lfs_checksums(state: &AppState, repo: &str, token: Option<&str>) -> anyhow::Result<HashMap<String, String>> {
    Ok(repo_tree(state, repo, token).await?.into_iter().filter_map(|e| Some((e.path, e.lfs?.oid?))).collect())
}

/// The GGUF files of a Hugging Face repo with their sizes, grouped by build: the parts of a split
/// model share a key (the name before `-0000N-of-0000M`); any other file is a build of its own.
async fn gguf_groups(state: &AppState, repo: &str, token: Option<&str>) -> anyhow::Result<BTreeMap<String, Vec<(String, u64)>>> {
    let entries = repo_tree(state, repo, token).await?;
    let mut groups: BTreeMap<String, Vec<(String, u64)>> = BTreeMap::new();
    for e in entries {
        if e.kind != "file" || !e.path.to_lowercase().ends_with(".gguf") {
            continue;
        }
        let size = e.lfs.map(|l| l.size).unwrap_or(e.size);
        let key = match SPLIT_RE.captures(&e.path) {
            Some(c) => c[1].to_string(),
            None => e.path.trim_end_matches(".gguf").to_string(),
        };
        groups.entry(key).or_default().push((e.path, size));
    }
    Ok(groups)
}

/// The smallest build of a Hugging Face repo that runs on its own: what the search results show.
#[derive(Serialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct SmallestBuild {
    /// All its files together.
    pub size: u64,
    /// Mixture of experts, when it is one (a model bigger than memory can still run from the SSD).
    pub moe: Option<Moe>,
}

/// The smallest build in a Hugging Face repo that runs on its own, for judging from the search
/// results whether the repo has anything that fits this computer. Reads the file list, the
/// headers of loose files when a build is missing parts (a part shared by every build, like
/// DeepSeek's Engram table), and the start of the chosen build's first file.
pub async fn smallest_build(state: &AppState, repo: &str, params: Option<u64>) -> anyhow::Result<Option<SmallestBuild>> {
    let token = state.settings.read().await.hf_token.clone();
    let groups = gguf_groups(state, repo, token.as_deref()).await?;
    let mut loose = Vec::new();
    if groups.values().any(|files| !missing_parts(files).is_empty()) {
        let singles: Vec<String> = groups
            .values()
            .filter(|f| f.len() == 1 && !SPLIT_RE.is_match(&f[0].0) && !f[0].0.to_lowercase().contains("mmproj"))
            .map(|f| f[0].0.clone())
            .take(4)
            .collect();
        let heads = futures_util::future::join_all(
            singles.iter().map(|p| fetch_header(state, repo, p, token.as_deref(), 256 * 1024)),
        )
        .await;
        loose = singles.into_iter().zip(heads).filter_map(|(p, h)| Some((p, h.split?))).collect();
    }
    let Some((size, first)) = smallest_complete(&groups, params, &loose) else { return Ok(None) };
    let moe = fetch_header(state, repo, &first, token.as_deref(), 32 * 1024).await.moe;
    Ok(Some(SmallestBuild { size, moe }))
}

/// The parts (1-based) a split build's file names promise but that aren't among `files`.
fn missing_parts(files: &[(String, u64)]) -> Vec<u32> {
    let numbers: Vec<(u32, u32)> = files
        .iter()
        .filter_map(|(p, _)| SPLIT_RE.captures(p).and_then(|c| Some((c[2].parse().ok()?, c[3].parse().ok()?))))
        .collect();
    let total = numbers.first().map_or(1, |&(_, t)| t);
    (1..=total).filter(|i| total > 1 && !numbers.iter().any(|(n, _)| n == i)).collect()
}

/// The smallest complete build among `groups` (see `gguf_groups`), as (size, first file): not a
/// vision file, with every part its file names promise, or completed by a `loose` file whose
/// header says it's the missing part. With the model's parameter count, files too small to hold
/// all of it even at 1.4 bits per weight are skipped: drafters, vision encoders and the like.
fn smallest_complete(
    groups: &BTreeMap<String, Vec<(String, u64)>>,
    params: Option<u64>,
    loose: &[(String, SplitInfo)],
) -> Option<(u64, String)> {
    let floor = params.map_or(0, |p| p / 8 * 14 / 10);
    let size_of = |path: &str| groups.values().flatten().find(|(p, _)| p == path).map_or(0, |(_, s)| *s);
    groups
        .values()
        .filter(|files| !files.iter().any(|(p, _)| p.to_lowercase().contains("mmproj")))
        // A loose part is downloaded with the build it completes, not run on its own.
        .filter(|files| !(files.len() == 1 && loose.iter().any(|(p, _)| *p == files[0].0)))
        .filter_map(|files| {
            let total = files.iter().find_map(|(p, _)| SPLIT_RE.captures(p).and_then(|c| c[3].parse::<u32>().ok()));
            let mut size: u64 = files.iter().map(|(_, s)| s).sum();
            for part in missing_parts(files) {
                let (path, _) = loose.iter().find(|(_, s)| Some(s.count) == total && s.part == part)?;
                size += size_of(path);
            }
            let first = files.iter().map(|(p, _)| p).min()?.clone();
            Some((size, first))
        })
        .filter(|&(size, _)| size >= floor)
        .min_by_key(|&(size, _)| size)
}

/// The GGUF builds of a Hugging Face repo. With `read_headers`, the start of each build's first
/// file is read too (one request per build, which takes a while for repos with dozens of builds):
/// that tells drafters, vision encoders and unsupported architectures apart and completes builds
/// with a shared part. Without it, only the repo's file list is read.
pub async fn repo_files(state: &AppState, repo: &str, read_headers: bool) -> anyhow::Result<Vec<HfVariant>> {
    let token = state.settings.read().await.hf_token.clone();
    let groups = gguf_groups(state, repo, token.as_deref()).await?;
    let local_root = state.models_dir().await.join(repo);

    // Each variant, with the part count its file names promise (1 when not split).
    let mut out: Vec<(HfVariant, u32)> = groups
        .into_iter()
        .map(|(key, mut files)| {
            files.sort();
            let name = key.rsplit('/').next().unwrap_or(&key).to_string();
            let numbers: Vec<(u32, u32)> = files
                .iter()
                .filter_map(|(p, _)| SPLIT_RE.captures(p).and_then(|c| Some((c[2].parse().ok()?, c[3].parse().ok()?))))
                .collect();
            let total = numbers.first().map_or(1, |&(_, t)| t);
            let missing = (1..=total).filter(|i| total > 1 && !numbers.iter().any(|(n, _)| n == i)).collect();
            let variant = HfVariant {
                quant: quant_of(&name),
                is_projector: name.to_lowercase().contains("mmproj"),
                size: files.iter().map(|(_, s)| s).sum(),
                sizes: files.iter().map(|(_, s)| *s).collect(),
                files: files.into_iter().map(|(p, _)| p).collect(),
                name,
                downloaded: false,
                missing,
                part: None,
                drafter: false,
                unsupported: None,
                moe: None,
            };
            (variant, total)
        })
        .collect();

    // Read the start of each build's (first) file: its architecture tells drafters and vision
    // encoders apart from models, and whether the installed llama.cpp can run it. Some repos also
    // keep a part that several builds share under its own name (e.g. a 110 GB table that's part 6
    // of 6 of every build); when a build is missing parts, find them in the headers of the single
    // files and download them with the build. The architecture comes first in a header; the
    // split keys come last, so those need a longer read.
    let incomplete = out.iter().any(|(v, _)| !v.missing.is_empty());
    let read: Vec<usize> = if read_headers { (0..out.len()).filter(|&i| !out[i].0.is_projector).take(40).collect() } else { Vec::new() };
    let headers = futures_util::future::join_all(read.iter().map(|&i| {
        let single = out[i].1 == 1 && !SPLIT_RE.is_match(&out[i].0.files[0]);
        let head = if incomplete && single { 256 * 1024 } else { 32 * 1024 };
        fetch_header(state, repo, &out[i].0.files[0], token.as_deref(), head)
    }))
    .await;
    let mut used = Vec::new();
    for (&i, header) in read.iter().zip(headers) {
        out[i].0.drafter = header.is_drafter();
        out[i].0.is_projector = header.is_projector();
        let single = out[i].1 == 1 && !SPLIT_RE.is_match(&out[i].0.files[0]);
        out[i].0.unsupported = unsupported_arch(state, &header, !single);
        out[i].0.moe = header.moe;
        if let Some(split) = header.split.filter(|_| single) {
            out[i].0.part = Some(split);
            let (file, size) = (out[i].0.files[0].clone(), out[i].0.size);
            for (v, total) in out.iter_mut() {
                if *total == split.count && v.missing.contains(&split.part) {
                    v.missing.retain(|&n| n != split.part);
                    v.files.push(file.clone());
                    v.sizes.push(size);
                    v.size += size;
                    used.push(i);
                }
            }
        }
    }
    // A part that completes a build is downloaded with it, not offered on its own.
    let mut i = 0;
    out.retain(|_| {
        i += 1;
        !used.contains(&(i - 1))
    });

    let mut out: Vec<HfVariant> = out
        .into_iter()
        .map(|(mut v, _)| {
            v.downloaded = v.files.iter().zip(&v.sizes).all(|(p, s)| {
                std::fs::metadata(local_root.join(p)).map(|m| m.len() == *s).unwrap_or(false)
            });
            v
        })
        .collect();
    out.sort_by_key(|v| (v.is_projector, v.drafter, v.part.is_some(), v.size));
    Ok(out)
}

/// Reads the header of a GGUF file on Hugging Face, fetching only its first `head` bytes. Empty
/// when it can't be read.
async fn fetch_header(state: &AppState, repo: &str, path: &str, token: Option<&str>, head: usize) -> crate::fit::Header {
    let url = format!("{HF}/{repo}/resolve/main/{}", path.split('/').map(|s| urlencoding::encode(s).into_owned()).collect::<Vec<_>>().join("/"));
    let req = state
        .http
        .get(url)
        .header(reqwest::header::RANGE, format!("bytes=0-{}", head - 1))
        .timeout(std::time::Duration::from_secs(15));
    let Ok(mut resp) = auth(req, token).send().await else { return Default::default() };
    if !resp.status().is_success() {
        return Default::default();
    }
    // Read at most `head` bytes, even if the server ignored the range and sends the whole file.
    let mut buf = Vec::new();
    while buf.len() < head {
        match resp.chunk().await {
            Ok(Some(c)) => buf.extend_from_slice(&c),
            _ => break,
        }
    }
    crate::fit::header_from_bytes(&buf)
}

fn validate_repo(repo: &str) -> anyhow::Result<()> {
    let ok = repo.split('/').count() == 2
        && repo
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '/'))
        && !repo.contains("..");
    if !ok {
        bail!("invalid Hugging Face repo id: {repo}");
    }
    Ok(())
}

fn validate_rel(path: &str) -> anyhow::Result<()> {
    if path.is_empty() || path.starts_with('/') || path.contains('\\') || path.split('/').any(|c| c == ".." || c.is_empty()) {
        bail!("invalid file path: {path}");
    }
    Ok(())
}

/// A model download that hasn't finished, saved as `downloads/<id>.json` in the app's data folder
/// so it continues when AlienLink starts again. It's removed when the download finishes, is
/// cancelled, or its failure is dismissed.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
struct DownloadJob {
    id: String,
    repo: String,
    files: Vec<String>,
    sizes: Vec<u64>,
}

impl DownloadJob {
    fn validate(&self) -> anyhow::Result<()> {
        validate_repo(&self.repo)?;
        for f in &self.files {
            validate_rel(f)?;
        }
        if self.files.is_empty() {
            bail!("nothing to download");
        }
        Ok(())
    }
}

fn jobs_dir(root: &Path) -> PathBuf {
    root.join("downloads")
}

/// Where a download's job is saved. None for an id that isn't a plain uuid, so a job file name
/// can't reach outside the folder.
fn job_file(root: &Path, id: &str) -> Option<PathBuf> {
    uuid::Uuid::parse_str(id).ok().map(|_| jobs_dir(root).join(format!("{id}.json")))
}

fn save_job(root: &Path, job: &DownloadJob) -> anyhow::Result<()> {
    let path = job_file(root, &job.id).ok_or_else(|| anyhow!("invalid download id"))?;
    std::fs::create_dir_all(jobs_dir(root))?;
    crate::util::write_json_atomic(&path, job)
}

fn load_job(root: &Path, id: &str) -> Option<DownloadJob> {
    let text = std::fs::read_to_string(job_file(root, id)?).ok()?;
    serde_json::from_str::<DownloadJob>(&text).ok().filter(|j| j.id == id && j.validate().is_ok())
}

/// Forgets a download, so it doesn't continue on the next start. Its partial files stay, so
/// downloading it again still resumes.
pub fn forget_download(root: &Path, id: &str) {
    if let Some(path) = job_file(root, id) {
        let _ = std::fs::remove_file(path);
    }
}

/// The saved downloads, oldest first. Unreadable or invalid job files are removed.
fn saved_jobs(root: &Path) -> Vec<DownloadJob> {
    let Ok(entries) = std::fs::read_dir(jobs_dir(root)) else { return Vec::new() };
    let mut jobs: Vec<(std::time::SystemTime, DownloadJob)> = Vec::new();
    for e in entries.flatten() {
        let path = e.path();
        let id = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
        match load_job(root, id) {
            Some(job) => jobs.push((e.metadata().and_then(|m| m.modified()).unwrap_or(std::time::UNIX_EPOCH), job)),
            None => {
                let _ = std::fs::remove_file(&path);
            }
        }
    }
    jobs.sort_by_key(|(t, _)| *t);
    jobs.into_iter().map(|(_, j)| j).collect()
}

/// Continues the model downloads that hadn't finished when AlienLink last closed (or that failed
/// and weren't dismissed). Each resumes from its partial files.
pub async fn resume_downloads(state: Arc<AppState>, app: AppHandle) {
    for job in saved_jobs(&state.root) {
        eprintln!("resuming the download of {} / {}", job.repo, job.files[0]);
        run_download(state.clone(), app.clone(), job).await;
    }
}

/// Runs a saved download again now (the UI's "Try again" for a failed one).
pub async fn retry_download(state: Arc<AppState>, app: AppHandle, id: &str) -> anyhow::Result<()> {
    if state.downloads.list().iter().any(|d| d.id == id && (d.status == "downloading" || d.status == "extracting")) {
        bail!("this download is already running");
    }
    let job = load_job(&state.root, id).ok_or_else(|| anyhow!("this download can't be tried again; start it from Discover"))?;
    run_download(state, app, job).await;
    Ok(())
}

/// Starts downloading `files` from `repo` in the background and returns the download id.
pub async fn start_download(state: Arc<AppState>, app: AppHandle, repo: String, files: Vec<String>, sizes: Vec<u64>) -> anyhow::Result<String> {
    let job = DownloadJob { id: uuid::Uuid::new_v4().to_string(), repo, files, sizes };
    job.validate()?;
    if let Err(e) = save_job(&state.root, &job) {
        eprintln!("couldn't save the download to resume it later: {e:#}");
    }
    let id = job.id.clone();
    run_download(state, app, job).await;
    Ok(id)
}

/// Downloads a job's files in the background, resuming any partial files. The job stays saved
/// until the download finishes or is cancelled, so it continues on the next start otherwise.
async fn run_download(state: Arc<AppState>, app: AppHandle, job: DownloadJob) {
    let DownloadJob { id, repo, files, sizes } = job;
    let label = format!("{repo} / {}", files[0].rsplit('/').next().unwrap_or(&files[0]));
    let total: u64 = sizes.iter().sum();
    let cancel = state.downloads.begin(&app, &id, "model", &label, (total > 0).then_some(total));
    let dir = state.models_dir().await.join(&repo);
    let token = state.settings.read().await.hf_token.clone();

    tokio::spawn(async move {
        // Ok(true) when the download was a vision projector.
        let result: anyhow::Result<bool> = async {
            // The checksums to verify each file against. Without them the files still download,
            // unchecked.
            let checksums = lfs_checksums(&state, &repo, token.as_deref()).await.unwrap_or_else(|e| {
                eprintln!("no checksums for {repo}, downloading unchecked: {e:#}");
                HashMap::new()
            });
            let mut done = 0u64;
            for (i, f) in files.iter().enumerate() {
                let size = sizes.get(i).copied().unwrap_or(0);
                // Already here, e.g. a part shared with a build downloaded earlier.
                if size > 0 && std::fs::metadata(dir.join(f)).is_ok_and(|m| m.len() == size) {
                    done += size;
                    state.downloads.update(&app, &id, |p| p.received = done);
                    continue;
                }
                let url = format!("{HF}/{repo}/resolve/main/{}", f.split('/').map(|s| urlencoding::encode(s).into_owned()).collect::<Vec<_>>().join("/"));
                let base = done;
                // A part finished by an earlier, interrupted download of the same model: keep it.
                if dir.join(f).exists() {
                    done += sizes.get(i).copied().unwrap_or(0);
                    state.downloads.update(&app, &id, |p| p.received = done);
                    continue;
                }
                let sha256 = checksums.get(f).map(String::as_str);
                crate::download::fetch_with_retries(
                    &state.http,
                    &url,
                    &dir.join(f),
                    token.as_deref(),
                    sha256,
                    &cancel,
                    |n, speed| state.downloads.progress(&app, &id, base + n, speed),
                    |note| state.downloads.update(&app, &id, |p| p.error = note),
                )
                .await?;
                done += size;
            }
            // Verified when every file has a checksum record: made now, or when it was downloaded before.
            let verified = files.iter().all(|f| crate::download::checksum_record(&dir.join(f)).is_file());
            state.downloads.update(&app, &id, |p| p.verified = verified);
            // First model ever downloaded becomes the default (not a projector, a lone part, a
            // drafter or a file the engine can't run).
            let first = format!("{repo}/{}", files[0]);
            let is_projector = first.to_lowercase().contains("mmproj");
            let header = crate::fit::read_header(&dir.join(&files[0]));
            let addon = header.is_addon()
                || (!SPLIT_RE.is_match(&files[0]) && header.split.is_some())
                || unsupported_arch(&state, &header, SPLIT_RE.is_match(&files[0])).is_some();
            {
                let mut s = state.settings.write().await;
                if s.default_model.is_none() && !is_projector && !addon {
                    s.default_model = Some(first);
                    crate::settings::save(&state.settings_file(), &s)?;
                }
            }
            Ok(is_projector)
        }
        .await;
        // A new vision projector for the loaded model only takes effect after a reload.
        let reload = matches!(result, Ok(true))
            && state.engine.loaded_model().is_some_and(|m| m.starts_with(&format!("{repo}/")));
        let result = result.map(|_| ());
        // Finished or cancelled: nothing to continue next time. A failure stays saved, so it
        // continues on the next start unless the user dismisses it.
        if result.is_ok() || cancel.is_cancelled() {
            forget_download(&state.root, &id);
        }
        state.downloads.finish(&app, &id, &result);
        if reload {
            let _ = crate::engine::reload_model(&state, &app).await;
        }
    });
}

pub async fn list_local(state: &AppState) -> Vec<LocalModel> {
    let root = state.models_dir().await;
    let budget = crate::fit::info().gpu_budget;
    let kv_q8 = state.settings.read().await.kv_cache_q8;
    let mut out = Vec::new();
    for e in walkdir::WalkDir::new(&root).into_iter().filter_map(Result::ok) {
        if !e.file_type().is_file() {
            continue;
        }
        let name = e.file_name().to_string_lossy().to_string();
        if !name.to_lowercase().ends_with(".gguf") || name.to_lowercase().contains("mmproj") {
            continue;
        }
        let split = split_set(e.path());
        if split.is_some() && !name.contains("-00001-of-") {
            continue;
        }
        // Named like a model, but the header may say it's a drafter or vision encoder for another
        // model, one part of a split model, or made for an engine other than this llama.cpp.
        let header = crate::fit::read_header(e.path());
        let unsupported = unsupported_arch(state, &header, split.is_some());
        let files: Vec<PathBuf> = match &split {
            Some(set) => {
                set.names.iter().filter(|p| p.exists()).cloned().chain(set.loose.iter().map(|(_, p)| p.clone())).collect()
            }
            None => vec![e.path().to_path_buf()],
        };
        let verified = files.iter().all(|f| crate::download::checksum_record(f).is_file());
        let (size, missing, part) = match split {
            Some(set) => (set.size(), set.missing, None),
            // A patch that calls itself part 1 of a split model is shown as a patch, not a part.
            None => {
                let part = header.split.filter(|_| unsupported.as_deref() != Some(NO_ARCH));
                (e.metadata().map(|m| m.len()).unwrap_or(0), Vec::new(), part)
            }
        };
        let (drafter, projector_file) = (header.is_drafter(), header.is_projector());
        let addon = part.is_some() || drafter || projector_file;
        let rel = e.path().strip_prefix(&root).unwrap_or(e.path());
        let id = rel.to_string_lossy().replace('\\', "/");
        let parts: Vec<&str> = id.split('/').collect();
        let repo = (parts.len() >= 3).then(|| format!("{}/{}", parts[0], parts[1]));
        let display = SPLIT_RE
            .captures(&name)
            .map(|c| c[1].to_string())
            .unwrap_or_else(|| name.trim_end_matches(".gguf").to_string());
        let mmproj = crate::engine::find_mmproj(e.path());
        // The vision projector loads into GPU memory with the model, so it counts against the context.
        let projector = mmproj.as_ref().and_then(|p| std::fs::metadata(p).ok()).map_or(0, |m| m.len());
        let fit_ctx = budget.filter(|_| !addon && missing.is_empty()).and_then(|b| {
            crate::fit::read_shape(e.path()).map(|s| crate::fit::ctx_that_fits(b, size + projector, &s, kv_q8))
        });
        let speculative = !addon && missing.is_empty() && unsupported.is_none() && drafter_for(e.path(), &id).is_some();
        let verified = verified && missing.is_empty();
        out.push(LocalModel {
            quant: quant_of(&display),
            name: display,
            repo,
            size,
            vision: mmproj.is_some() && !addon,
            path: e.path().to_string_lossy().to_string(),
            id,
            fit_ctx,
            missing,
            part,
            drafter,
            projector: projector_file,
            unsupported,
            moe: header.moe,
            speculative,
            verified,
            mtp: header.mtp_layers > 0 && !addon,
            sampling: header.sampling.filter(|_| !addon),
        });
    }
    out.sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase()));
    out
}

/// Stands for "not a model at all" in `unsupported`: a GGUF file that names no architecture, or
/// holds only a few of a model's weights (a patch or data file). Not a name an architecture can have.
pub const NO_ARCH: &str = "(none)";

/// A GGUF file llama.cpp can't load as a model: it names no architecture, or (when it isn't named
/// as a part of a split model) holds only a few of a model's weights, like huihui-ai's patches.
pub(crate) fn not_a_whole_model(header: &crate::fit::Header, split_named: bool) -> bool {
    header.not_a_model() || (!split_named && header.partial())
}

/// The architecture in `header` when the installed llama.cpp doesn't know it, or `NO_ARCH` when the
/// file isn't a model (see `not_a_whole_model`). None when the engine knows it, or when that can't
/// be told. llama.cpp's own vision files ("clip") are read by its multimodal library, which isn't
/// checked. `split_named`: the file is named as a part of a split model (`-0000N-of-0000M`).
pub(crate) fn unsupported_arch(state: &AppState, header: &crate::fit::Header, split_named: bool) -> Option<String> {
    if not_a_whole_model(header, split_named) {
        return Some(NO_ARCH.to_string());
    }
    let arch = header.arch.as_deref().filter(|a| *a != "clip")?;
    (state.engine.knows_arch(arch) == Some(false)).then(|| arch.to_string())
}

/// Total size of a model on disk, adding up every part of a split GGUF.
pub fn model_bytes(path: &Path) -> u64 {
    match split_set(path) {
        Some(set) => set.size(),
        None => std::fs::metadata(path).map_or(0, |m| m.len()),
    }
}

/// The parts of a split model, found from its file name (`<base>-0000N-of-0000M.gguf`).
pub(crate) struct SplitSet {
    /// The file name each part should have, in order.
    pub(crate) names: Vec<PathBuf>,
    /// Parts kept under another name in the same folder (index into `names`, file). Their
    /// headers say which part they are; see `loose_parts`.
    pub(crate) loose: Vec<(usize, PathBuf)>,
    /// Parts not found at all (1-based).
    pub(crate) missing: Vec<u32>,
}

impl SplitSet {
    fn size(&self) -> u64 {
        let named = self.names.iter().filter(|p| p.exists());
        named
            .chain(self.loose.iter().map(|(_, p)| p))
            .filter_map(|p| std::fs::metadata(p).ok())
            .map(|m| m.len())
            .sum()
    }
}

pub(crate) fn split_set(path: &Path) -> Option<SplitSet> {
    let name = path.file_name()?.to_str()?;
    let c = SPLIT_RE.captures(name)?;
    let (base, total): (&str, u32) = (c.get(1)?.as_str(), c[3].parse().ok()?);
    let dir = path.parent()?;
    let names: Vec<PathBuf> = (1..=total).map(|i| dir.join(format!("{base}-{i:05}-of-{total:05}.gguf"))).collect();
    let mut set = SplitSet { names, loose: Vec::new(), missing: Vec::new() };
    let mut others: Option<Vec<(PathBuf, SplitInfo)>> = None;
    for (i, p) in set.names.iter().enumerate() {
        if p.exists() {
            continue;
        }
        let others = others.get_or_insert_with(|| loose_parts(dir));
        match others.iter().find(|(_, s)| s.count == total && s.part == i as u32 + 1) {
            Some((file, _)) => set.loose.push((i, file.clone())),
            None => set.missing.push(i as u32 + 1),
        }
    }
    Some(set)
}

/// GGUF files in `dir` whose header says they're a part of a split model although their name
/// doesn't say so, e.g. a part that several builds of a model share.
fn loose_parts(dir: &Path) -> Vec<(PathBuf, SplitInfo)> {
    let Ok(entries) = std::fs::read_dir(dir) else { return Vec::new() };
    entries
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| {
            let n = p.file_name().and_then(|n| n.to_str()).unwrap_or_default().to_lowercase();
            n.ends_with(".gguf") && !n.contains("mmproj") && !SPLIT_RE.is_match(&n)
        })
        .filter_map(|p| crate::fit::read_split(&p).map(|s| (p, s)))
        .collect()
}

/// A speculative-decoding drafter to load with a model (`-md`).
pub struct Drafter {
    pub path: PathBuf,
    /// llama-server's `--spec-type` for it.
    pub spec_type: &'static str,
}

/// The drafter downloaded from the same Hugging Face repo as the model (`model_id` is
/// "owner/repo/…"), if any, with the kind of speculative decoding it's made for.
pub fn drafter_for(model_path: &Path, model_id: &str) -> Option<Drafter> {
    let depth = model_id.split('/').count();
    let root = if depth >= 3 { model_path.ancestors().nth(depth - 2)? } else { model_path.parent()? };
    let mut found: Vec<Drafter> = walkdir::WalkDir::new(root)
        .max_depth(3)
        .into_iter()
        .filter_map(Result::ok)
        .filter(|e| e.file_type().is_file())
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().to_lowercase();
            if !name.ends_with(".gguf") || name.contains("mmproj") || SPLIT_RE.is_match(&name) {
                return None;
            }
            let header = crate::fit::read_header(e.path());
            header.is_drafter().then_some(())?;
            Some(Drafter { spec_type: spec_type(header.arch.as_deref()?, &name)?, path: e.into_path() })
        })
        .collect();
    found.sort_by(|a, b| a.path.cmp(&b.path));
    found.into_iter().next()
}

/// llama-server's `--spec-type` for a drafter, from its architecture and file name (DSpark
/// drafters use the DFlash architecture). None for kinds AlienLink doesn't know how to run.
fn spec_type(arch: &str, file_name: &str) -> Option<&'static str> {
    match arch.to_ascii_lowercase().as_str() {
        "dspark" => Some("draft-dspark"),
        "dflash" if file_name.contains("dspark") => Some("draft-dspark"),
        "dflash" if file_name.contains("dflash2") => Some("draft-dflash2"),
        "dflash" => Some("draft-dflash"),
        a if a.starts_with("eagle") => Some("draft-eagle3"),
        _ => None,
    }
}

/// Gets a model file ready for llama.cpp, which opens the parts of a split model by name: parts
/// kept under another name get a hard link with the expected name (no extra disk space). Fails
/// with a clear message for a lone part or a split model with parts missing.
pub fn prepare_model(path: &Path) -> anyhow::Result<()> {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
    let Some(set) = split_set(path) else {
        let header = crate::fit::read_header(path);
        if not_a_whole_model(&header, false) {
            let why = match header.blocks {
                Some(blocks) if header.arch.is_some() => {
                    format!("it holds only {} tensors of a {blocks}-layer model", header.tensors)
                }
                _ => "its header names no architecture".to_string(),
            };
            bail!(
                "{name} isn't a model llama.cpp can load: {why}. Files like this are usually patches or data that \
                 another tool applies to a model; the model's Hugging Face page says how they're used."
            );
        }
        if header.is_projector() {
            bail!(
                "{name} is a vision encoder ({}), not a model on its own. It's an add-on that lets a model read \
                 images.",
                header.arch.unwrap_or_default()
            );
        }
        if header.is_drafter() {
            bail!(
                "{name} is a speculative-decoding drafter ({}), not a model on its own. It's an add-on that \
                 speeds up the bigger model it was made for, and can't run without it.",
                header.arch.unwrap_or_default()
            );
        }
        if let Some(s) = header.split {
            bail!(
                "{name} is part {} of {} of a split model, not a model on its own. Load the model it belongs to \
                 (its first part); this file loads with it.",
                s.part,
                s.count
            );
        }
        return Ok(());
    };
    if !set.missing.is_empty() {
        let total = set.names.len();
        let list = set.missing.iter().map(u32::to_string).collect::<Vec<_>>().join(", ");
        let first = set.names[set.missing[0] as usize - 1].file_name().unwrap_or_default().to_string_lossy().to_string();
        bail!(
            "This model is incomplete: part {list} of {total} isn't downloaded (expected {first}). Download it again \
             from its Hugging Face page on the Models page."
        );
    }
    for (i, src) in &set.loose {
        let dst = &set.names[*i];
        link_part(src, dst).with_context(|| {
            format!(
                "couldn't make {} (part {} of {}) from {}",
                dst.file_name().unwrap_or_default().to_string_lossy(),
                i + 1,
                set.names.len(),
                src.file_name().unwrap_or_default().to_string_lossy()
            )
        })?;
    }
    Ok(())
}

/// A hard link (same data, no extra space), or a symbolic link where hard links don't work.
fn link_part(src: &Path, dst: &Path) -> anyhow::Result<()> {
    let hard = match std::fs::hard_link(src, dst) {
        Ok(()) => return Ok(()),
        Err(e) => e,
    };
    #[cfg(unix)]
    let soft = std::os::unix::fs::symlink(src, dst);
    #[cfg(windows)]
    let soft = std::os::windows::fs::symlink_file(src, dst);
    soft.map_err(|_| anyhow!("{hard}. Keep the models folder on a drive that supports links (NTFS or APFS)."))
}

/// Files next to a loose part that are copies of it under a split name (the links
/// `prepare_model` makes): same part number, same size, same first 1 MB.
fn links_to(part: &Path, split: SplitInfo) -> Vec<PathBuf> {
    use std::io::Read;
    let head = |p: &Path| -> Option<Vec<u8>> {
        let mut b = Vec::new();
        std::fs::File::open(p).ok()?.take(1 << 20).read_to_end(&mut b).ok()?;
        Some(b)
    };
    let (Some(dir), Ok(meta), Some(mine)) = (part.parent(), std::fs::metadata(part), head(part)) else { return Vec::new() };
    let suffix = format!("-{:05}-of-{:05}.gguf", split.part, split.count);
    let Ok(entries) = std::fs::read_dir(dir) else { return Vec::new() };
    entries
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.ends_with(&suffix)))
        .filter(|p| std::fs::metadata(p).is_ok_and(|m| m.len() == meta.len()) && head(p).as_ref() == Some(&mine))
        .collect()
}

/// For a split GGUF, every part that exists next to it.
fn split_siblings(path: &Path) -> Option<Vec<PathBuf>> {
    let name = path.file_name()?.to_str()?;
    let c = SPLIT_RE.captures(name)?;
    let (base, total): (&str, u32) = (c.get(1)?.as_str(), c[3].parse().ok()?);
    let dir = path.parent()?;
    Some(
        (1..=total)
            .map(|i| dir.join(format!("{base}-{i:05}-of-{total:05}.gguf")))
            .filter(|p| p.exists())
            .collect(),
    )
}

pub async fn delete_local(state: &AppState, id: &str) -> anyhow::Result<()> {
    validate_rel(id)?;
    let root = state.models_dir().await;
    let path = root.join(id);
    if !path.exists() {
        return Err(anyhow!("model not found: {id}"));
    }
    if state.engine.loaded_model().as_deref() == Some(id) {
        state.engine.stop();
    }
    let mut files = split_siblings(&path).unwrap_or_else(|| vec![path.clone()]);
    // A shared part: also remove the links AlienLink made to it for each build, or its disk
    // space wouldn't be freed.
    if let (None, Some(split)) = (split_set(&path), crate::fit::read_split(&path)) {
        files.extend(links_to(&path, split));
    }
    for p in files {
        tokio::fs::remove_file(&p).await?;
        let _ = tokio::fs::remove_file(crate::download::checksum_record(&p)).await;
    }
    // Tidy up now-empty folders up to the models root.
    let mut dir = path.parent().map(Path::to_path_buf);
    while let Some(d) = dir {
        if d == root || std::fs::remove_dir(&d).is_err() {
            break;
        }
        dir = d.parent().map(Path::to_path_buf);
    }
    let mut s = state.settings.write().await;
    if s.default_model.as_deref() == Some(id) {
        s.default_model = None;
        crate::settings::save(&state.settings_file(), &s)?;
    }
    Ok(())
}

#[cfg(test)]
mod smallest_tests {
    use super::*;

    fn groups(files: &[(&str, u64)]) -> BTreeMap<String, Vec<(String, u64)>> {
        let mut g: BTreeMap<String, Vec<(String, u64)>> = BTreeMap::new();
        for &(p, s) in files {
            let key = SPLIT_RE.captures(p).map_or_else(|| p.trim_end_matches(".gguf").to_string(), |c| c[1].to_string());
            g.entry(key).or_default().push((p.to_string(), s));
        }
        g
    }

    const GB: u64 = 1 << 30;

    #[test]
    fn smallest_complete_build() {
        // A DeepSeek-like repo: an 8 GB drafter and a vision file are not builds; the 2-part
        // build counts in full; the build missing a part doesn't count.
        let g = groups(&[
            ("dspark-Big-Q8_0.gguf", 8 * GB),
            ("mmproj-Big-F16.gguf", GB),
            ("Q1/Big-IQ1_S-00001-of-00002.gguf", 120 * GB),
            ("Q1/Big-IQ1_S-00002-of-00002.gguf", 113 * GB),
            ("Q2/Big-Q2_K-00001-of-00003.gguf", 50 * GB),
        ]);
        let size = |r: Option<(u64, String)>| r.map(|(s, _)| s);
        let first = smallest_complete(&g, Some(748_000_000_000), &[]);
        assert_eq!(first, Some((233 * GB, "Q1/Big-IQ1_S-00001-of-00002.gguf".to_string())));
        // Without a parameter count the drafter looks like a build (the vision file still doesn't).
        assert_eq!(size(smallest_complete(&g, None, &[])), Some(8 * GB));

        let qwen = groups(&[("Qwen3-8B-Q4_K_M.gguf", 5 * GB), ("Qwen3-8B-Q8_0.gguf", 9 * GB)]);
        assert_eq!(size(smallest_complete(&qwen, Some(8_000_000_000), &[])), Some(5 * GB));
        assert_eq!(smallest_complete(&groups(&[("mmproj-F16.gguf", GB)]), None, &[]), None);

        // ISTA-DASLab's layout: five named parts and a shared Engram table as part 6. The table
        // completes the build and isn't a build of its own.
        let ista = groups(&[
            ("M-IQ1_M-00001-of-00006.gguf", 0),
            ("M-IQ1_M-00002-of-00006.gguf", 37 * GB),
            ("M-IQ1_M-00003-of-00006.gguf", 36 * GB),
            ("M-IQ1_M-00004-of-00006.gguf", 37 * GB),
            ("M-IQ1_M-00005-of-00006.gguf", 3 * GB),
            ("M-Engram-IQ4_NL.gguf", 103 * GB),
        ]);
        let engram = [("M-Engram-IQ4_NL.gguf".to_string(), SplitInfo { part: 6, count: 6 })];
        assert_eq!(size(smallest_complete(&ista, Some(196_000_000_000), &engram)), Some(216 * GB));
        assert_eq!(smallest_complete(&ista, Some(196_000_000_000), &[]).map(|(s, _)| s), Some(103 * GB));
    }

    /// Real repos on Hugging Face.
    #[tokio::test]
    #[ignore]
    async fn real_smallest_builds() {
        let root = std::env::temp_dir().join(format!("alienlink-smallest-{}", std::process::id()));
        let state = crate::state::AppState::new(root.clone()).unwrap();
        for (repo, params) in [
            ("unsloth/DeepSeek-V4.1-Flash-1017-GGUF", Some(748_494_643_824)),
            ("ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF", Some(196_613_849_600)),
            ("unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF", None),
        ] {
            let s = smallest_build(&state, repo, params).await.unwrap();
            println!("{repo}: {:?} GB, {:?}", s.map(|b| b.size / GB), s.and_then(|b| b.moe));
        }
        let _ = std::fs::remove_dir_all(root);
    }
}

#[cfg(test)]
mod split_tests {
    use super::*;
    use std::io::Write;

    /// A tiny GGUF file: a name, optional split keys, then `pad` bytes so sizes differ.
    fn gguf(path: &Path, split: Option<(u16, u16)>, pad: usize) {
        let mut b = Vec::new();
        b.extend(b"GGUF");
        b.extend(3u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        b.extend((if split.is_some() { 3u64 } else { 1 }).to_le_bytes());
        let kv_str = |b: &mut Vec<u8>, k: &str, v: &str| {
            b.extend((k.len() as u64).to_le_bytes());
            b.extend(k.as_bytes());
            b.extend(8u32.to_le_bytes());
            b.extend((v.len() as u64).to_le_bytes());
            b.extend(v.as_bytes());
        };
        kv_str(&mut b, "general.name", "test");
        if let Some((no, count)) = split {
            for (k, v) in [("split.no", no), ("split.count", count)] {
                b.extend((k.len() as u64).to_le_bytes());
                b.extend(k.as_bytes());
                b.extend(2u32.to_le_bytes());
                b.extend(v.to_le_bytes());
            }
        }
        b.extend(vec![7u8; pad]);
        std::fs::File::create(path).unwrap().write_all(&b).unwrap();
    }

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("alienlink-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn reads_split_position_from_header() {
        let dir = temp_dir("split-read");
        gguf(&dir.join("a.gguf"), Some((5, 6)), 0);
        gguf(&dir.join("b.gguf"), None, 0);
        assert_eq!(crate::fit::read_split(&dir.join("a.gguf")), Some(SplitInfo { part: 6, count: 6 }));
        assert_eq!(crate::fit::read_split(&dir.join("b.gguf")), None);
        // From the first bytes only, as fetched from Hugging Face.
        let bytes = std::fs::read(dir.join("a.gguf")).unwrap();
        assert_eq!(crate::fit::split_from_bytes(&bytes), Some(SplitInfo { part: 6, count: 6 }));
        assert_eq!(crate::fit::split_from_bytes(&bytes[..20]), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A build in three parts whose third part is kept under its own name (like the shared
    /// Engram file of DeepSeek V4.1 Flash builds).
    #[test]
    fn shared_part_is_linked_and_deleted_with_its_links() {
        let dir = temp_dir("split-shared");
        let first = dir.join("M-IQ2-00001-of-00003.gguf");
        gguf(&first, Some((0, 3)), 10);
        gguf(&dir.join("M-IQ2-00002-of-00003.gguf"), Some((1, 3)), 20);
        let shared = dir.join("M-Shared-IQ4_NL.gguf");
        gguf(&shared, Some((2, 3)), 30);

        let set = split_set(&first).unwrap();
        assert!(set.missing.is_empty());
        assert_eq!(set.loose, vec![(2, shared.clone())]);
        let total: u64 = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().metadata().unwrap().len()).sum();
        assert_eq!(model_bytes(&first), total);

        // The shared part can't load alone; the build can, after linking.
        let err = prepare_model(&shared).unwrap_err().to_string();
        assert!(err.contains("part 3 of 3"), "{err}");
        prepare_model(&first).unwrap();
        let link = dir.join("M-IQ2-00003-of-00003.gguf");
        assert_eq!(std::fs::read(&link).unwrap(), std::fs::read(&shared).unwrap());
        // Linked: counted once, not twice.
        assert_eq!(model_bytes(&first), total);
        prepare_model(&first).unwrap(); // again: nothing to do

        // Deleting the shared part takes its link along, but not the other parts.
        assert_eq!(links_to(&shared, SplitInfo { part: 3, count: 3 }), vec![link.clone()]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn missing_part_is_reported() {
        let dir = temp_dir("split-missing");
        let first = dir.join("M-Q4-00001-of-00003.gguf");
        gguf(&first, Some((0, 3)), 0);
        gguf(&dir.join("M-Q4-00002-of-00003.gguf"), Some((1, 3)), 0);
        // A loose part of a different split model doesn't count.
        gguf(&dir.join("Other.gguf"), Some((2, 4)), 0);
        assert_eq!(split_set(&first).unwrap().missing, vec![3]);
        let err = prepare_model(&first).unwrap_err().to_string();
        assert!(err.contains("part 3 of 3") && err.contains("M-Q4-00003-of-00003.gguf"), "{err}");
        // Ordinary single-file models are untouched.
        let single = dir.join("Single-Q4_K_M.gguf");
        std::fs::write(&single, gguf_arch("qwen3")).unwrap();
        prepare_model(&single).unwrap();
        assert!(split_set(&single).is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A GGUF header with `general.architecture`, then a big tokenizer-like array.
    fn gguf_arch(arch: &str) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend(b"GGUF");
        b.extend(3u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        b.extend(2u64.to_le_bytes());
        let key = |b: &mut Vec<u8>, k: &str| {
            b.extend((k.len() as u64).to_le_bytes());
            b.extend(k.as_bytes());
        };
        key(&mut b, "general.architecture");
        b.extend(8u32.to_le_bytes());
        b.extend((arch.len() as u64).to_le_bytes());
        b.extend(arch.as_bytes());
        key(&mut b, "tokenizer.ggml.scores");
        b.extend(9u32.to_le_bytes());
        b.extend(6u32.to_le_bytes());
        b.extend(100_000u64.to_le_bytes());
        b.extend(vec![0u8; 400_000]);
        b
    }

    /// A patch like huihui-ai's: a few string keys, no architecture, its own split-like keys.
    fn gguf_patch() -> Vec<u8> {
        let mut b = Vec::new();
        b.extend(b"GGUF");
        b.extend(3u32.to_le_bytes());
        b.extend(50u64.to_le_bytes());
        b.extend(2u64.to_le_bytes());
        for (k, v) in [("general.abliterated_by", "Someone"), ("general.encrypt_type", "xor")] {
            b.extend((k.len() as u64).to_le_bytes());
            b.extend(k.as_bytes());
            b.extend(8u32.to_le_bytes());
            b.extend((v.len() as u64).to_le_bytes());
            b.extend(v.as_bytes());
        }
        b.extend(vec![1u8; 100_000]); // tensor data
        b
    }

    /// A header claiming a `blocks`-layer model with `tensors` tensors, and split keys (part 1 of 4).
    fn gguf_partial(blocks: u32, tensors: u64) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend(b"GGUF");
        b.extend(3u32.to_le_bytes());
        b.extend(tensors.to_le_bytes());
        b.extend(4u64.to_le_bytes());
        let key = |b: &mut Vec<u8>, k: &str, ty: u32| {
            b.extend((k.len() as u64).to_le_bytes());
            b.extend(k.as_bytes());
            b.extend(ty.to_le_bytes());
        };
        key(&mut b, "general.architecture", 8);
        b.extend(10u64.to_le_bytes());
        b.extend(b"deepseek41");
        key(&mut b, "deepseek41.block_count", 4);
        b.extend(blocks.to_le_bytes());
        key(&mut b, "split.no", 2);
        b.extend(0u16.to_le_bytes());
        key(&mut b, "split.count", 2);
        b.extend(4u16.to_le_bytes());
        b
    }

    #[test]
    fn patch_with_few_tensors_is_not_a_model() {
        // huihui-ai's patches: 40 tensors of a 40-layer model, calling themselves part 1 of 4.
        let patch = crate::fit::header_from_bytes(&gguf_partial(40, 40));
        assert!(patch.partial());
        assert!(not_a_whole_model(&patch, false));
        // The same counts in a file named as a split part (ISTA's part 1 holds no tensors at all).
        assert!(!not_a_whole_model(&patch, true));
        // A whole model.
        let model = crate::fit::header_from_bytes(&gguf_partial(40, 1008));
        assert!(!model.partial() && !not_a_whole_model(&model, false));

        let dir = temp_dir("partial");
        let file = dir.join("DeepSeek-Maya-XS-IQ1_S.gguf");
        std::fs::write(&file, gguf_partial(40, 40)).unwrap();
        let err = prepare_model(&file).unwrap_err().to_string();
        assert!(err.contains("only 40 tensors of a 40-layer model"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn file_without_architecture_is_not_a_model() {
        let dir = temp_dir("patch");
        let bytes = gguf_patch();
        assert!(crate::fit::header_from_bytes(&bytes).not_a_model());
        // Cut off before the keys end: can't tell, so not judged.
        assert!(!crate::fit::header_from_bytes(&bytes[..40]).not_a_model());
        // A model, and a later part of a split model (no metadata of its own), are not patches.
        assert!(!crate::fit::header_from_bytes(&gguf_arch("qwen3")).not_a_model());
        let later_part = dir.join("M-Q4-00002-of-00002.gguf");
        gguf(&later_part, Some((1, 2)), 0);
        assert!(!crate::fit::read_header(&later_part).not_a_model());

        let patch = dir.join("Model-patch-Q2-2-3.gguf");
        std::fs::write(&patch, &bytes).unwrap();
        let err = prepare_model(&patch).unwrap_err().to_string();
        assert!(err.contains("isn't a model") && err.contains("no architecture"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn drafter_is_an_addon() {
        let dir = temp_dir("drafter");
        let bytes = gguf_arch("dflash");
        // Recognised from the first few KB, as fetched from Hugging Face.
        assert!(crate::fit::header_from_bytes(&bytes[..4096]).is_drafter());
        assert!(!crate::fit::header_from_bytes(&gguf_arch("qwen3")[..4096]).is_drafter());

        let drafter = dir.join("dspark-Model-Q8_0.gguf");
        std::fs::write(&drafter, &bytes).unwrap();
        let err = prepare_model(&drafter).unwrap_err().to_string();
        assert!(err.contains("drafter") && err.contains("dflash"), "{err}");

        let model = dir.join("Model-Q4_K_M.gguf");
        std::fs::write(&model, gguf_arch("qwen3")).unwrap();
        prepare_model(&model).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A drafter from the model's repo loads with it, even from a subfolder.
    #[test]
    fn drafter_is_found_for_its_repo() {
        let dir = temp_dir("drafter-find");
        let repo = dir.join("owner/Model-GGUF");
        std::fs::create_dir_all(repo.join("Q4_K_M")).unwrap();
        std::fs::create_dir_all(repo.join("dspark")).unwrap();
        let model = repo.join("Q4_K_M/Model-Q4_K_M-00001-of-00001.gguf");
        std::fs::write(&model, gguf_arch("qwen3")).unwrap();
        assert!(drafter_for(&model, "owner/Model-GGUF/Q4_K_M/Model-Q4_K_M-00001-of-00001.gguf").is_none());

        std::fs::write(repo.join("dspark/dspark-Model-Q8_0.gguf"), gguf_arch("dflash")).unwrap();
        let d = drafter_for(&model, "owner/Model-GGUF/Q4_K_M/Model-Q4_K_M-00001-of-00001.gguf").unwrap();
        assert_eq!(d.spec_type, "draft-dspark");
        assert!(d.path.ends_with("dspark/dspark-Model-Q8_0.gguf"));
        // Another repo's drafter isn't used.
        let other = dir.join("owner/Other-GGUF/Other.gguf");
        std::fs::create_dir_all(other.parent().unwrap()).unwrap();
        std::fs::write(&other, gguf_arch("qwen3")).unwrap();
        assert!(drafter_for(&other, "owner/Other-GGUF/Other.gguf").is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod job_tests {
    use super::*;

    fn temp_root(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("alienlink-jobs-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn job(files: &[&str]) -> DownloadJob {
        DownloadJob {
            id: uuid::Uuid::new_v4().to_string(),
            repo: "unsloth/Qwen3-8B-GGUF".into(),
            files: files.iter().map(|f| f.to_string()).collect(),
            sizes: files.iter().map(|_| 1000).collect(),
        }
    }

    #[test]
    fn saved_downloads_come_back_oldest_first_until_forgotten() {
        let root = temp_root("saved");
        let (a, b) = (job(&["Qwen3-8B-Q4_K_M.gguf"]), job(&["Qwen3-8B-Q8_0.gguf"]));
        save_job(&root, &a).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        save_job(&root, &b).unwrap();
        assert_eq!(saved_jobs(&root), vec![a.clone(), b.clone()]);
        assert_eq!(load_job(&root, &b.id), Some(b.clone()));
        forget_download(&root, &a.id);
        assert_eq!(saved_jobs(&root), vec![b]);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn invalid_saved_downloads_are_dropped() {
        let root = temp_root("invalid");
        let dir = jobs_dir(&root);
        std::fs::create_dir_all(&dir).unwrap();
        // A path outside the models folder, an unreadable file, and a job saved under another id.
        let mut escape = job(&["../../evil.gguf"]);
        escape.id = uuid::Uuid::new_v4().to_string();
        std::fs::write(dir.join(format!("{}.json", escape.id)), serde_json::to_string(&escape).unwrap()).unwrap();
        std::fs::write(dir.join(format!("{}.json", uuid::Uuid::new_v4())), "not json").unwrap();
        let moved = job(&["Qwen3-8B-Q4_K_M.gguf"]);
        std::fs::write(dir.join(format!("{}.json", uuid::Uuid::new_v4())), serde_json::to_string(&moved).unwrap()).unwrap();
        assert!(saved_jobs(&root).is_empty());
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0, "invalid job files are removed");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn job_ids_must_be_uuids() {
        let root = Path::new("C:/data");
        assert!(job_file(root, "../settings").is_none());
        assert!(job_file(root, "x").is_none());
        let id = uuid::Uuid::new_v4().to_string();
        assert_eq!(job_file(root, &id), Some(root.join("downloads").join(format!("{id}.json"))));
    }
}

#[cfg(test)]
mod real_split {
    use super::*;

    /// ALIENLINK_PART = a downloaded loose part (e.g. DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf).
    #[test]
    #[ignore]
    fn loose_part_on_disk() {
        let part = PathBuf::from(std::env::var("ALIENLINK_PART").unwrap());
        println!("header: {:?}", crate::fit::read_split(&part));
        println!("load: {}", prepare_model(&part).unwrap_err());
        // A build whose first part isn't downloaded: what loading it would say.
        let first = part.with_file_name("DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00006.gguf");
        let set = split_set(&first).unwrap();
        println!("IQ2_XS: loose {:?}, missing {:?}", set.loose, set.missing);
    }

    /// Reads a part's header from Hugging Face the way the file list does (first 256 KB).
    #[tokio::test]
    #[ignore]
    async fn loose_part_on_hugging_face() {
        let url = "https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF/resolve/main/DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf";
        let mut resp = reqwest::Client::new().get(url).header(reqwest::header::RANGE, "bytes=0-262143").send().await.unwrap();
        let mut buf = Vec::new();
        while let Some(c) = resp.chunk().await.unwrap() {
            buf.extend_from_slice(&c);
        }
        println!("{} bytes -> {:?}", buf.len(), crate::fit::split_from_bytes(&buf));
        assert_eq!(crate::fit::split_from_bytes(&buf), Some(SplitInfo { part: 6, count: 6 }));
    }

    /// The dspark drafter on disk and on Hugging Face (first 32 KB, as the file list reads it).
    #[tokio::test]
    #[ignore]
    async fn real_drafter() {
        let local = PathBuf::from(std::env::var("APPDATA").unwrap_or_default())
            .join("net.alienlink.desktop/models/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf");
        if local.exists() {
            let h = crate::fit::read_header(&local);
            println!("local: {h:?}");
            assert!(h.is_drafter());
            assert_eq!(spec_type(h.arch.as_deref().unwrap(), "dspark-deepseek-v4.1-flash-1017-q8_0.gguf"), Some("draft-dspark"));
            assert!(prepare_model(&local).unwrap_err().to_string().contains("drafter"));
        }
        let url = "https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/resolve/main/dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf";
        let mut resp = reqwest::Client::new().get(url).header(reqwest::header::RANGE, "bytes=0-32767").send().await.unwrap();
        let mut buf = Vec::new();
        while let Some(c) = resp.chunk().await.unwrap() {
            buf.extend_from_slice(&c);
        }
        let h = crate::fit::header_from_bytes(&buf);
        println!("{} bytes ({}) -> {h:?}", buf.len(), resp.status());
        assert!(h.is_drafter());
    }
}

#[cfg(test)]
mod real_engine {
    /// The installed engine and the antirez vision encoder (made for DwarfStar, not llama.cpp).
    #[test]
    #[ignore]
    fn knows_architectures() {
        let root = std::path::PathBuf::from(std::env::var("APPDATA").unwrap()).join("net.alienlink.desktop");
        let engine = crate::engine::Engine::new(root.join("engine"));
        for (arch, known) in [("qwen3", true), ("deepseek41", true), ("dflash", true), ("deepseek4-vision", false)] {
            println!("{arch}: {:?}", engine.knows_arch(arch));
            assert_eq!(engine.knows_arch(arch), Some(known));
        }
        let vision = root.join("models/antirez/deepseek-v4.1-flash-gguf/DeepSeek-V4.1-Flash-Vision.gguf");
        if vision.exists() {
            let h = crate::fit::read_header(&vision);
            println!("{h:?}");
            assert!(h.is_projector() && !h.is_drafter());
            assert!(super::prepare_model(&vision).unwrap_err().to_string().contains("vision encoder"));
        }
        let patch = root.join(
            "models/huihui-ai/Huihui-DeepSeek-V4.1-Flash-1017-abliterated-GGUF/patch-unsloth-Q2/patch-unsloth-Q2_2/\
             Huihui-DeepSeek-V4.1-Flash-1017-patch-Q2-2-3.gguf",
        );
        if patch.exists() {
            let h = crate::fit::read_header(&patch);
            println!("{h:?}");
            assert!(h.not_a_model());
            assert!(super::prepare_model(&patch).unwrap_err().to_string().contains("isn't a model"));
        }
        // huihui-ai's Strata and Maya patches: named like models, 40 tensors each.
        let huihui = root.join("models/huihui-ai/Huihui-DeepSeek-V4.1-Flash-1017-abliterated-GGUF");
        for f in [
            "Strata-deepseek-v4.1-flash-IST-DAS/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS.gguf",
            "Maya/DeepSeek-V4.1-Flash-1017-Maya-XS-IQ1_S.gguf",
        ] {
            let path = huihui.join(f);
            if path.exists() {
                let h = crate::fit::read_header(&path);
                println!("{f}: {} tensors, {:?} layers", h.tensors, h.blocks);
                assert!(super::not_a_whole_model(&h, false));
                // The first 32 KB, as the Hugging Face file list reads it, is enough to tell.
                let head = std::fs::read(&path).unwrap()[..32 * 1024].to_vec();
                assert!(super::not_a_whole_model(&crate::fit::header_from_bytes(&head), false));
            }
        }
        // ISTA-DASLab's real part 1 holds no tensors but is named as a split part: still a model.
        let ista = root.join(
            "models/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M-00001-of-00006.gguf",
        );
        if ista.exists() {
            let h = crate::fit::read_header(&ista);
            assert!(!super::not_a_whole_model(&h, true));
            assert_eq!(h.moe, Some(crate::fit::Moe { experts: 384, used: 6 }));
        }
    }
}
