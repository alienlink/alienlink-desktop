//! Does a model fit this computer? Works out how much memory the GPU may use, how much a model
//! needs per token of context (read from its GGUF header), and the largest context that fits.
//!
//! On a Mac the GPU shares RAM with the system and macOS lets it use only part of it (Metal's
//! "recommended working set"). A model that fills that share either fails to run ("Compute
//! error") or runs slowly while macOS swaps, so AlienLink sizes the context to leave headroom.

use std::fs::File;
use std::io::{BufReader, Read, Seek};
use std::path::Path;

use serde::Serialize;

/// Context used when AlienLink can't tell how much memory there is (no Mac GPU budget).
pub const FALLBACK_CTX: u32 = 16384;
/// Never pick more than this automatically: a bigger context holds more memory for every reply.
const MAX_AUTO_CTX: u32 = 32768;
const MIN_AUTO_CTX: u32 = 2048;
const GIB: u64 = 1 << 30;

#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct FitInfo {
    /// Memory the GPU may use for models, in bytes, when AlienLink knows it (Macs). Includes a
    /// raised limit (see `gpu_raised`).
    pub gpu_budget: Option<u64>,
    /// What macOS gives the GPU by default.
    pub gpu_default: Option<u64>,
    /// The GPU limit was raised with `iogpu.wired_limit_mb` (it lasts until the Mac restarts).
    pub gpu_raised: bool,
    /// What AlienLink offers to raise the limit to, in bytes: all RAM but max(6 GB, 15%) for
    /// macOS and other apps. None when the Mac can't change it or it wouldn't help.
    pub gpu_suggested: Option<u64>,
    pub ram_total: u64,
    /// GPU and system share the same memory (Apple silicon).
    pub unified: bool,
    /// Dedicated GPU memory (all NVIDIA GPUs together), in bytes, when `nvidia-smi` reports it.
    pub vram_total: Option<u64>,
}

fn ram_total() -> u64 {
    match sysinfo::System::new() {
        Ok(mut s) => {
            s.refresh_memory();
            s.total_memory()
        }
        Err(_) => 0,
    }
}

/// macOS gives the GPU about two-thirds of RAM on Macs with up to 36 GB, three-quarters above
/// (Metal's recommendedMaxWorkingSetSize). Other systems: unknown here.
fn budget_for(ram: u64) -> Option<u64> {
    if !cfg!(target_os = "macos") || ram == 0 {
        return None;
    }
    Some(if ram <= 36 * GIB { ram * 2 / 3 } else { ram * 3 / 4 })
}

/// All RAM except what macOS and other apps need: the larger of 6 GB and 15%.
fn suggested_for(ram: u64) -> u64 {
    ram.saturating_sub((6 * GIB).max(ram * 15 / 100))
}

/// The GPU memory limit set with `sysctl iogpu.wired_limit_mb` (0 = macOS default), or None
/// when this Mac has no such setting (before macOS 14) or this isn't a Mac.
fn wired_limit_mb() -> Option<u64> {
    if !cfg!(target_os = "macos") {
        return None;
    }
    let out = std::process::Command::new("/usr/sbin/sysctl").args(["-n", "iogpu.wired_limit_mb"]).output().ok()?;
    if !out.status.success() {
        return None;
    }
    String::from_utf8_lossy(&out.stdout).trim().parse().ok()
}

pub fn info() -> FitInfo {
    let ram = ram_total();
    let default = budget_for(ram);
    let limit = wired_limit_mb();
    let raised = limit.filter(|mb| *mb > 0).map(|mb| mb << 20);
    let suggested = suggested_for(ram);
    FitInfo {
        gpu_budget: raised.or(default),
        gpu_default: default,
        gpu_raised: raised.is_some(),
        // Only worth offering when it adds at least 1 GB over the default.
        gpu_suggested: (limit.is_some() && default.is_some_and(|d| suggested > d + GIB)).then_some(suggested),
        ram_total: ram,
        unified: cfg!(all(target_os = "macos", target_arch = "aarch64")),
        vram_total: vram_total(),
    }
}

/// Total memory of the NVIDIA GPUs, from `nvidia-smi` (asked once per run). None on Macs and
/// on PCs without NVIDIA tools.
fn vram_total() -> Option<u64> {
    static VRAM: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *VRAM.get_or_init(|| {
        if cfg!(target_os = "macos") {
            return None;
        }
        let mut cmd = std::process::Command::new("nvidia-smi");
        cmd.args(["--query-gpu=memory.total", "--format=csv,noheader,nounits"]);
        #[cfg(windows)]
        std::os::windows::process::CommandExt::creation_flags(&mut cmd, 0x0800_0000);
        let out = cmd.output().ok().filter(|o| o.status.success())?;
        let mib: u64 = String::from_utf8_lossy(&out.stdout).lines().filter_map(|l| l.trim().parse::<u64>().ok()).sum();
        (mib > 0).then_some(mib << 20)
    })
}

/// Where a GGUF file sits in a split model (`split.no` and `split.count` in its header).
#[derive(Serialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct SplitInfo {
    /// 1-based part number (the header stores it 0-based).
    pub part: u32,
    pub count: u32,
}

/// The split position stated in a GGUF file's header. None for files that aren't split (or
/// aren't GGUF).
pub fn read_split(path: &Path) -> Option<SplitInfo> {
    read_header(path).split
}

/// Same as `read_split` for the start of a file (e.g. the first bytes fetched over HTTP). Only
/// needs the bytes up to the split keys.
#[cfg(test)]
pub fn split_from_bytes(bytes: &[u8]) -> Option<SplitInfo> {
    header_from_bytes(bytes).split
}

/// Sampling settings the model's maker recommends, stored in the model file (`general.sampling.*`;
/// unsloth's Qwen3.8-27B: temperature 1.0, top-p 0.95, top-k 20). Only the ones the file has.
#[derive(Serialize, Clone, Copy, Debug, Default, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct RecommendedSampling {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<u32>,
    pub min_p: Option<f32>,
    pub repeat_penalty: Option<f32>,
}

/// What a GGUF header says about how the file is used.
#[derive(Default, Clone, Debug, PartialEq)]
pub struct Header {
    pub split: Option<SplitInfo>,
    /// `general.architecture`, e.g. "qwen3" or "dflash".
    pub arch: Option<String>,
    /// The file starts like a GGUF file.
    pub gguf: bool,
    /// Every key was read (not cut off by the end of a fetched head or an unreadable value), so a
    /// key that wasn't found isn't there.
    pub complete: bool,
    /// Mixture of experts: experts per layer and how many each token uses (`<arch>.expert_count`,
    /// `<arch>.expert_used_count`).
    pub moe: Option<Moe>,
    /// Tensors in this file (from the start of the header).
    pub tensors: u64,
    /// Layers of the model (`<arch>.block_count`).
    pub blocks: Option<u64>,
    /// Multi-token prediction layers built into the model (`<arch>.nextn_predict_layers`; 0 when
    /// none). llama.cpp can use them to guess the next few tokens and check them in one pass.
    pub mtp_layers: u64,
    /// The sampling settings its maker recommends, when the file has any.
    pub sampling: Option<RecommendedSampling>,
}

/// How a mixture-of-experts model uses its experts.
#[derive(Serialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct Moe {
    /// Experts per layer.
    pub experts: u32,
    /// Experts each token uses (besides any shared expert).
    pub used: u32,
}

impl Header {
    /// A GGUF file that states no architecture and isn't a part of a split model (those keep the
    /// metadata in their first part): not a model llama.cpp can load, but a patch or data file.
    pub fn not_a_model(&self) -> bool {
        self.gguf && self.complete && self.arch.is_none() && self.split.is_none()
    }

    /// Holds only a few of a model's weights: fewer than 3 tensors per layer, where a whole model
    /// has 9 or more (attention, norms, feed-forward). One part of a split model, or a patch that
    /// another tool applies to a model (huihui-ai's DeepSeek patches hold 40 tensors for 40 layers).
    pub fn partial(&self) -> bool {
        self.blocks.is_some_and(|b| b > 0 && self.tensors < b * 3)
    }

    /// A speculative-decoding drafter: a small model that guesses tokens for a bigger one and
    /// borrows its embeddings and output layer, so it can't run on its own.
    pub fn is_drafter(&self) -> bool {
        self.arch.as_deref().is_some_and(is_drafter_arch)
    }

    /// A vision encoder (projector) that lets a model read images, whatever the file is called:
    /// llama.cpp's mmproj files ("clip") and encoders for other engines ("deepseek4-vision").
    pub fn is_projector(&self) -> bool {
        self.arch.as_deref().is_some_and(|a| {
            let a = a.to_ascii_lowercase();
            a == "clip" || a.contains("vision") || a.contains("mmproj") || a.contains("projector")
        })
    }

    /// An add-on (drafter or vision encoder) rather than a model of its own.
    pub fn is_addon(&self) -> bool {
        self.is_drafter() || self.is_projector()
    }
}

fn is_drafter_arch(arch: &str) -> bool {
    let a = arch.to_ascii_lowercase();
    a == "dflash" || a == "dspark" || a == "medusa" || a.starts_with("eagle") || a.contains("draft")
}

pub fn read_header(path: &Path) -> Header {
    File::open(path).map(|f| header_from(&mut BufReader::new(f))).unwrap_or_default()
}

/// Same as `read_header` for the start of a file. Keys past the end of `bytes` are left out.
pub fn header_from_bytes(bytes: &[u8]) -> Header {
    header_from(&mut std::io::Cursor::new(bytes))
}

fn header_from(r: &mut (impl Read + Seek)) -> Header {
    let mut out = Header::default();
    let mut magic = [0u8; 4];
    if r.read_exact(&mut magic).is_err() || &magic != b"GGUF" || !read_u32(r).is_some_and(|v| v >= 2) {
        return out;
    }
    out.gguf = true;
    let (Some(tensors), Some(kv_count)) = (read_u64(r), read_u64(r)) else { return out };
    out.tensors = tensors;
    out.complete = kv_count == 0;
    let (mut no, mut count, mut experts, mut used) = (None, None, None, None);
    // Stops at the first value it can't read (e.g. the end of a fetched head), keeping the rest.
    for i in 0..kv_count.min(100_000) {
        let Some(key) = read_string(r) else { break };
        let Some(ty) = read_u32(r) else { break };
        let ok = match key.as_str() {
            "split.no" => read_int(r, ty).map(|v| no = Some(v)),
            "split.count" => read_int(r, ty).map(|v| count = Some(v)),
            "general.architecture" if ty == 8 => read_string(r).map(|v| out.arch = Some(v)),
            // The model's own layer count, not a vision tower's ("clip.vision.block_count").
            k if out.arch.as_deref().is_some_and(|a| k.strip_suffix(".block_count") == Some(a)) && fixed_size(ty).is_some() => {
                read_int(r, ty).map(|v| out.blocks = Some(v))
            }
            k if k.ends_with(".expert_count") && fixed_size(ty).is_some() => read_int(r, ty).map(|v| experts = Some(v)),
            k if k.ends_with(".expert_used_count") && fixed_size(ty).is_some() => read_int(r, ty).map(|v| used = Some(v)),
            k if k.ends_with(".nextn_predict_layers") && fixed_size(ty).is_some() => read_int(r, ty).map(|v| out.mtp_layers = v),
            k if k.starts_with("general.sampling.") && fixed_size(ty).is_some() => read_number(r, ty).map(|v| {
                let s = out.sampling.get_or_insert_with(RecommendedSampling::default);
                match &k["general.sampling.".len()..] {
                    "temp" => s.temperature = Some(v as f32),
                    "top_p" => s.top_p = Some(v as f32),
                    "top_k" => s.top_k = Some(v.max(0.0) as u32),
                    "min_p" => s.min_p = Some(v as f32),
                    "penalty_repeat" => s.repeat_penalty = Some(v as f32),
                    _ => {}
                }
            }),
            _ => skip_value(r, ty),
        };
        if ok.is_none() {
            break;
        }
        out.complete = i + 1 == kv_count;
    }
    if let (Some(no), Some(count)) = (no, count) {
        if count > 1 && no < count {
            out.split = Some(SplitInfo { part: no as u32 + 1, count: count as u32 });
        }
    }
    if let (Some(experts), Some(used)) = (experts, used) {
        if experts > 1 && used >= 1 && used < experts {
            out.moe = Some(Moe { experts: experts as u32, used: used as u32 });
        }
    }
    out
}

/// Sets the Mac's GPU memory limit to `mb` megabytes (0 = back to the macOS default). macOS
/// shows its own password dialog; the change lasts until the Mac restarts.
pub async fn set_gpu_limit(mb: u64) -> anyhow::Result<()> {
    if !cfg!(target_os = "macos") {
        anyhow::bail!("Only Macs have a separate GPU memory limit.");
    }
    if wired_limit_mb().is_none() {
        anyhow::bail!("This version of macOS can't change the GPU memory limit (it needs macOS 14 Sonoma or newer).");
    }
    let ram_mb = ram_total() >> 20;
    if mb != 0 && (mb < 1024 || mb > ram_mb.saturating_sub(2048)) {
        anyhow::bail!("{mb} MB isn't a safe GPU memory limit for this Mac.");
    }
    // `mb` is a number, so nothing from outside reaches the shell.
    let script = format!("do shell script \"/usr/sbin/sysctl -w iogpu.wired_limit_mb={mb}\" with administrator privileges");
    let out = tokio::process::Command::new("/usr/bin/osascript").args(["-e", &script]).output().await?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        if err.contains("-128") || err.to_lowercase().contains("cancel") {
            anyhow::bail!("Cancelled: the GPU memory limit wasn't changed.");
        }
        anyhow::bail!("Couldn't change the GPU memory limit: {}", err.trim());
    }
    Ok(())
}

/// What a GGUF file says about its attention, enough to size its KV cache.
#[derive(Debug, Default, PartialEq)]
pub struct ModelShape {
    /// KV cache bytes for one token of context at f16.
    pub kv_bytes_per_token: u64,
    /// Longest context the model was trained for, if stated.
    pub train_ctx: Option<u32>,
}

/// Reads the model's shape from a GGUF header. None if the file isn't GGUF or lacks the keys.
pub fn read_shape(path: &Path) -> Option<ModelShape> {
    let mut r = BufReader::new(File::open(path).ok()?);
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic).ok()?;
    if &magic != b"GGUF" {
        return None;
    }
    let version = read_u32(&mut r)?;
    if version < 2 {
        return None;
    }
    let _tensors = read_u64(&mut r)?;
    let kv_count = read_u64(&mut r)?;

    let mut arch = String::new();
    let mut nums: Vec<(String, Vec<u64>)> = Vec::new();
    for _ in 0..kv_count.min(100_000) {
        let key = read_string(&mut r)?;
        let ty = read_u32(&mut r)?;
        if key == "general.architecture" && ty == 8 {
            arch = read_string(&mut r)?;
            continue;
        }
        let wanted = [
            ".block_count",
            ".context_length",
            ".embedding_length",
            ".attention.head_count",
            ".attention.head_count_kv",
            ".attention.key_length",
            ".attention.value_length",
        ]
        .iter()
        .any(|s| key.ends_with(s));
        if wanted {
            if let Some(v) = read_ints(&mut r, ty)? {
                nums.push((key, v));
                continue;
            }
        } else {
            skip_value(&mut r, ty)?;
        }
    }
    if arch.is_empty() {
        return None;
    }
    let get = |k: &str| nums.iter().find(|(key, _)| key == &format!("{arch}.{k}")).map(|(_, v)| v.clone());
    let first = |k: &str| get(k).and_then(|v| v.first().copied());

    let layers = first("block_count")?;
    let heads = first("attention.head_count")?.max(1);
    // Per-layer lists (some models vary it by layer, and use 0 for layers without attention).
    let kv_heads: Vec<u64> = get("attention.head_count_kv").unwrap_or_else(|| vec![heads]);
    let total_kv_heads: u64 = if kv_heads.len() > 1 { kv_heads.iter().sum() } else { kv_heads[0] * layers };
    let head_dim = first("embedding_length").map(|e| e / heads).unwrap_or(128);
    let k = first("attention.key_length").unwrap_or(head_dim);
    let v = first("attention.value_length").unwrap_or(head_dim);
    Some(ModelShape {
        kv_bytes_per_token: total_kv_heads * (k + v) * 2,
        train_ctx: first("context_length").and_then(|c| u32::try_from(c).ok()),
    })
}

/// Why a model with this architecture can't be loaded as a chat model, or None if it can.
pub fn not_a_chat_model(arch: &str) -> Option<&'static str> {
    let a = arch.to_ascii_lowercase();
    if a == "dflash" || a.starts_with("eagle") || a == "mtp" || a.contains("draft") {
        return Some(
            "This file is a draft model: a small helper that makes its main model answer faster \
             (speculative decoding). It can't run on its own. Load the main model instead.",
        );
    }
    if a.contains("bert") || a == "t5encoder" {
        return Some("This file is an embedding model: it turns text into numbers for search and can't chat.");
    }
    // Image encoders: "clip" (llama.cpp's mmproj files), or e.g. "deepseek4-vision".
    if a == "clip" || a.ends_with("vision") || a.ends_with("encoder") {
        return Some(
            "This file is a vision add-on (image encoder): it lets a main model see images, but has no \
             language model in it, so it can't chat on its own.",
        );
    }
    None
}

/// The largest context (a multiple of 1024) that fits next to a `model_bytes` model in
/// `budget`, leaving room for llama.cpp's working buffers. Between 2048 and 32768.
/// `kv_q8`: the KV cache is stored as q8_0 (34 bytes per 32 values instead of 64), about half.
pub fn ctx_that_fits(budget: u64, model_bytes: u64, shape: &ModelShape, kv_q8: bool) -> u32 {
    let overhead = (model_bytes / 10).max(GIB) + GIB / 2;
    let free = budget.saturating_sub(model_bytes + overhead);
    let per_token = if kv_q8 { shape.kv_bytes_per_token * 17 / 32 } else { shape.kv_bytes_per_token }.max(1);
    let mut ctx = (free / per_token).min(MAX_AUTO_CTX as u64) as u32;
    if let Some(train) = shape.train_ctx.filter(|t| *t > 0) {
        ctx = ctx.min(train);
    }
    (ctx / 1024 * 1024).max(MIN_AUTO_CTX)
}

/// Context to load `model_path` with when Context size is "Auto".
pub fn auto_ctx(model_path: &Path, model_bytes: u64, kv_q8: bool) -> u32 {
    let info = info();
    auto_ctx_for(info.gpu_budget, info.vram_total, model_bytes, read_shape(model_path), kv_q8)
}

/// `auto_ctx` with the memory figures given. On a Mac the GPU's share of RAM decides. On a PC
/// with NVIDIA cards their memory, less 15% for the display and other programs (as
/// `engine::room` counts it), raises the context above FALLBACK_CTX when the model leaves room.
/// It never lowers it: a model bigger than the card runs partly on the processor anyway.
/// Before this, Auto gave every PC 16k, and an agent with connectors (Blender's tools alone are
/// about 8,400 tokens) had room for only a few hundred tokens of conversation on a 24 GB card.
fn auto_ctx_for(gpu_budget: Option<u64>, vram_total: Option<u64>, model_bytes: u64, shape: Option<ModelShape>, kv_q8: bool) -> u32 {
    match (gpu_budget, shape) {
        (Some(budget), Some(shape)) => ctx_that_fits(budget, model_bytes, &shape, kv_q8),
        (_, Some(shape)) => {
            let usual = shape.train_ctx.map_or(FALLBACK_CTX, |t| t.min(FALLBACK_CTX)).max(MIN_AUTO_CTX);
            let on_card = vram_total.map_or(0, |v| ctx_that_fits(v / 100 * 85, model_bytes, &shape, kv_q8));
            usual.max(on_card)
        }
        _ => FALLBACK_CTX,
    }
}

// ---------- GGUF reading ----------

fn read_u32(r: &mut impl Read) -> Option<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).ok()?;
    Some(u32::from_le_bytes(b))
}

fn read_u64(r: &mut impl Read) -> Option<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).ok()?;
    Some(u64::from_le_bytes(b))
}

fn read_string(r: &mut impl Read) -> Option<String> {
    let len = read_u64(r)?;
    if len > 1 << 20 {
        return None;
    }
    let mut b = vec![0u8; len as usize];
    r.read_exact(&mut b).ok()?;
    Some(String::from_utf8_lossy(&b).into_owned())
}

/// Size in bytes of a fixed-size GGUF value type, None for strings and arrays.
fn fixed_size(ty: u32) -> Option<i64> {
    match ty {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

fn read_int(r: &mut impl Read, ty: u32) -> Option<u64> {
    let size = fixed_size(ty)? as usize;
    let mut b = [0u8; 8];
    r.read_exact(&mut b[..size]).ok()?;
    match ty {
        6 => Some(f32::from_le_bytes(b[..4].try_into().ok()?) as u64),
        12 => Some(f64::from_le_bytes(b) as u64),
        _ => Some(u64::from_le_bytes(b)),
    }
}

/// A fixed-size value of any number type (signed, unsigned or floating point) as f64.
fn read_number(r: &mut impl Read, ty: u32) -> Option<f64> {
    let size = fixed_size(ty)? as usize;
    let mut b = [0u8; 8];
    r.read_exact(&mut b[..size]).ok()?;
    Some(match ty {
        0 | 7 => b[0] as f64,
        1 => b[0] as i8 as f64,
        2 => u16::from_le_bytes([b[0], b[1]]) as f64,
        3 => i16::from_le_bytes([b[0], b[1]]) as f64,
        4 => u32::from_le_bytes(b[..4].try_into().ok()?) as f64,
        5 => i32::from_le_bytes(b[..4].try_into().ok()?) as f64,
        6 => f32::from_le_bytes(b[..4].try_into().ok()?) as f64,
        10 => u64::from_le_bytes(b) as f64,
        11 => i64::from_le_bytes(b) as f64,
        12 => f64::from_le_bytes(b),
        _ => return None,
    })
}

/// An integer, or an array of integers. Ok(None) (with the value skipped) for anything else.
fn read_ints(r: &mut (impl Read + Seek), ty: u32) -> Option<Option<Vec<u64>>> {
    if ty == 9 {
        let inner = read_u32(r)?;
        let n = read_u64(r)?;
        if fixed_size(inner).is_some() && n <= 4096 {
            return Some(Some((0..n).map(|_| read_int(r, inner)).collect::<Option<Vec<_>>>()?));
        }
        skip_array(r, inner, n)?;
        return Some(None);
    }
    if fixed_size(ty).is_some() {
        return Some(Some(vec![read_int(r, ty)?]));
    }
    skip_value(r, ty)?;
    Some(None)
}

fn skip_array(r: &mut (impl Read + Seek), inner: u32, n: u64) -> Option<()> {
    match fixed_size(inner) {
        Some(size) => r.seek_relative(size.checked_mul(n as i64)?).ok(),
        None => (0..n).try_for_each(|_| skip_value(r, inner)),
    }
}

fn skip_value(r: &mut (impl Read + Seek), ty: u32) -> Option<()> {
    if let Some(size) = fixed_size(ty) {
        return r.seek_relative(size).ok();
    }
    match ty {
        8 => {
            let len = read_u64(r)?;
            r.seek_relative(i64::try_from(len).ok()?).ok()
        }
        9 => {
            let inner = read_u32(r)?;
            let n = read_u64(r)?;
            skip_array(r, inner, n)
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn kv_u32(out: &mut Vec<u8>, key: &str, v: u32) {
        out.extend((key.len() as u64).to_le_bytes());
        out.extend(key.as_bytes());
        out.extend(4u32.to_le_bytes());
        out.extend(v.to_le_bytes());
    }

    /// A Llama-3-8B-like header: 32 layers, 32 heads, 8 KV heads, 4096 wide, 8192 context,
    /// plus a big string array (like a tokenizer) that has to be skipped.
    fn write_gguf(path: &Path) {
        let mut b = Vec::new();
        b.extend(b"GGUF");
        b.extend(3u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        b.extend(7u64.to_le_bytes());
        let key = "general.architecture";
        b.extend((key.len() as u64).to_le_bytes());
        b.extend(key.as_bytes());
        b.extend(8u32.to_le_bytes());
        b.extend(5u64.to_le_bytes());
        b.extend(b"llama");
        let key = "tokenizer.ggml.tokens";
        b.extend((key.len() as u64).to_le_bytes());
        b.extend(key.as_bytes());
        b.extend(9u32.to_le_bytes());
        b.extend(8u32.to_le_bytes());
        b.extend(1000u64.to_le_bytes());
        for i in 0..1000 {
            let t = format!("tok{i}");
            b.extend((t.len() as u64).to_le_bytes());
            b.extend(t.as_bytes());
        }
        kv_u32(&mut b, "llama.block_count", 32);
        kv_u32(&mut b, "llama.context_length", 8192);
        kv_u32(&mut b, "llama.embedding_length", 4096);
        kv_u32(&mut b, "llama.attention.head_count", 32);
        kv_u32(&mut b, "llama.attention.head_count_kv", 8);
        File::create(path).unwrap().write_all(&b).unwrap();
    }

    #[test]
    fn reads_the_recommended_sampling() {
        // As unsloth's Qwen3.8-27B has it: temperature and top-p as f32, top-k as i32.
        let mut b = Vec::new();
        b.extend(b"GGUF");
        b.extend(3u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        b.extend(3u64.to_le_bytes());
        for (key, ty, value) in [
            ("general.sampling.temp", 6u32, 1.0f32.to_le_bytes()),
            ("general.sampling.top_p", 6, 0.95f32.to_le_bytes()),
            ("general.sampling.top_k", 5, 20i32.to_le_bytes()),
        ] {
            b.extend((key.len() as u64).to_le_bytes());
            b.extend(key.as_bytes());
            b.extend(ty.to_le_bytes());
            b.extend(value);
        }
        let s = header_from_bytes(&b).sampling.unwrap();
        assert_eq!((s.temperature, s.top_p, s.top_k, s.min_p), (Some(1.0), Some(0.95), Some(20), None));
        // Most models have none.
        let mut plain = b[..24].to_vec();
        plain[16..24].copy_from_slice(&0u64.to_le_bytes());
        assert_eq!(header_from_bytes(&plain).sampling, None);
    }

    #[test]
    fn reads_multi_token_prediction_layers() {
        // Like unsloth's Qwen3.8-27B: one MTP layer after the model's 64.
        let mut b = Vec::new();
        b.extend(b"GGUF");
        b.extend(3u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        b.extend(3u64.to_le_bytes());
        let key = "general.architecture";
        b.extend((key.len() as u64).to_le_bytes());
        b.extend(key.as_bytes());
        b.extend(8u32.to_le_bytes());
        b.extend(6u64.to_le_bytes());
        b.extend(b"qwen35");
        kv_u32(&mut b, "qwen35.block_count", 65);
        kv_u32(&mut b, "qwen35.nextn_predict_layers", 1);
        let h = header_from_bytes(&b);
        assert_eq!((h.arch.as_deref(), h.blocks, h.mtp_layers), (Some("qwen35"), Some(65), 1));
        // Most models have none.
        b.truncate(b.len() - (8 + "qwen35.nextn_predict_layers".len() + 8));
        b[16..24].copy_from_slice(&2u64.to_le_bytes());
        assert_eq!(header_from_bytes(&b).mtp_layers, 0);
    }

    #[test]
    fn spots_files_that_cant_chat() {
        assert_eq!(not_a_chat_model("llama"), None);
        assert_eq!(not_a_chat_model("qwen3moe"), None);
        assert!(not_a_chat_model("dflash").unwrap().contains("draft model"));
        assert!(not_a_chat_model("eagle3").is_some());
        assert!(not_a_chat_model("nomic-bert").unwrap().contains("embedding"));
        assert!(not_a_chat_model("deepseek4-vision").unwrap().contains("vision add-on"));
        assert_eq!(not_a_chat_model("qwen2vl"), None, "vision-language chat models still load");
    }

    #[test]
    fn reads_kv_size_from_gguf_header() {
        let path = std::env::temp_dir().join(format!("alienlink-fit-{}.gguf", std::process::id()));
        write_gguf(&path);
        let shape = read_shape(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        // 32 layers × 8 KV heads × (128 + 128) × 2 bytes = 128 KiB per token.
        assert_eq!(shape, ModelShape { kv_bytes_per_token: 131072, train_ctx: Some(8192) });
    }

    #[test]
    fn context_fits_the_budget() {
        let shape = ModelShape { kv_bytes_per_token: 131072, train_ctx: Some(131072) };
        let budget = 32 * GIB * 2 / 3; // a 32 GB Mac: ~21.3 GB for the GPU
        // A 5 GB model has lots of room: capped at 32k.
        assert_eq!(ctx_that_fits(budget, 5 * GIB, &shape, false), 32768);
        // A 19 GB model leaves almost nothing: the minimum.
        assert_eq!(ctx_that_fits(budget, 19 * GIB, &shape, false), 2048);
        // In between, a multiple of 1024 that fits.
        let ctx = ctx_that_fits(budget, 16 * GIB, &shape, false);
        assert!(ctx % 1024 == 0 && (2048..32768).contains(&ctx), "{ctx}");
        // An 8-bit KV cache fits about twice the context in the same memory (an 18 GB model, so
        // neither hits the 32k cap).
        let (f16, q8) = (ctx_that_fits(budget, 18 * GIB, &shape, false), ctx_that_fits(budget, 18 * GIB, &shape, true));
        assert!(q8 >= f16 * 17 / 10 && q8 <= f16 * 2 + 1024, "f16 {f16}, q8 {q8}");
        // Never more than the model was trained for.
        let short = ModelShape { kv_bytes_per_token: 131072, train_ctx: Some(8192) };
        assert_eq!(ctx_that_fits(budget, 5 * GIB, &short, false), 8192);
    }

    #[test]
    fn auto_context_uses_an_nvidia_cards_memory() {
        let shape = || Some(ModelShape { kv_bytes_per_token: 131072, train_ctx: Some(262144) });
        // A 24 GB card and a 4.5 GB model: lots of room, so the 32k cap instead of 16k.
        assert_eq!(auto_ctx_for(None, Some(24 * GIB), 9 * GIB / 2, shape(), false), 32768);
        // A model bigger than the card keeps the usual 16k, not the minimum.
        assert_eq!(auto_ctx_for(None, Some(24 * GIB), 31 * GIB, shape(), false), FALLBACK_CTX);
        // No NVIDIA card: as before.
        assert_eq!(auto_ctx_for(None, None, 9 * GIB / 2, shape(), false), FALLBACK_CTX);
        // Never more than the model was trained for.
        let short = Some(ModelShape { kv_bytes_per_token: 131072, train_ctx: Some(8192) });
        assert_eq!(auto_ctx_for(None, Some(24 * GIB), 9 * GIB / 2, short, false), 8192);
        // A Mac's GPU budget still decides on its own.
        assert_eq!(auto_ctx_for(Some(8 * GIB), Some(24 * GIB), 7 * GIB, shape(), false), 2048);
    }

    #[test]
    fn raised_gpu_limit_leaves_room_for_macos() {
        // 32 GB Mac: keep 6 GB (more than 15%) → 26 GB, about 5 GB over the default ~21.3 GB.
        assert_eq!(suggested_for(32 * GIB), 26 * GIB);
        // 128 GB Mac: keep 15% (19.2 GB).
        assert_eq!(suggested_for(128 * GIB), 128 * GIB - 128 * GIB * 15 / 100);
        // 8 GB Mac: keeping 6 GB would leave less than the default, so it isn't offered.
        assert!(suggested_for(8 * GIB) < 8 * GIB * 2 / 3);
    }
}

#[cfg(test)]
mod real_files {
    /// Run with ALIENLINK_GGUF_DIR set to a folder of GGUF files (headers are enough). Prints
    /// each one's KV size and, for files that can't run on their own, why.
    #[test]
    #[ignore]
    fn print_shapes() {
        let dir = std::env::var("ALIENLINK_GGUF_DIR").unwrap();
        for e in std::fs::read_dir(dir).unwrap().flatten() {
            let shape = super::read_shape(&e.path());
            println!("{:?}: {:?}", e.file_name(), shape);
        }
    }
}
