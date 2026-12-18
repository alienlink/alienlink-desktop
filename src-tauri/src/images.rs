//! Local image generation with stable-diffusion.cpp's `sd-server`, installed and run the way
//! the inference engine runs llama.cpp: an official GitHub build in a folder AlienLink owns,
//! started on demand on 127.0.0.1 and tied to the app's lifetime.
//!
//! Models come as "bundles": the diffusion model, its text encoder and the VAE, downloaded from
//! Hugging Face into sd-server's category folders and selected per request with the matching
//! built-in recipe. Results go to a gallery folder (PNG + JSON with the prompt and settings).
//!
//! On a Mac the GPU shares memory with the chat model, so generating can unload the chat model
//! when both won't fit, and loading a chat model can stop sd-server. sd-server also drops its
//! weights after five idle minutes (`--weight-residency-ttl`).

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, anyhow, bail};
use base64::Engine as _;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tauri::AppHandle;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::Child;

use crate::state::AppState;

const MAX_LOG_LINES: usize = 300;
const GIB: u64 = 1 << 30;
const MIB: u64 = 1 << 20;

/// The chat model and the image model need more than the GPU memory they share, keeping 3 GB
/// for their working memory and for the system's own use of the GPU (the desktop draws with it).
///
/// Counted as they really use memory, not as big as their files: measured on the laptop on 15
/// December 2026, Gemma 4 26B (21.7 GB file, 16k context) held 23.5 GB of GPU memory and Z-Image
/// Turbo small (6.2 GB of files) 10.4 GB while drawing. Counting file sizes let both load into
/// the integrated GPU's 36.2 GB, which filled it (35.6 GB used); Windows then kept swapping GPU
/// memory, and a small picture took over ten minutes with four CPU cores busy.
fn too_big_together(chat_file: u64, image_files: u64, budget: u64) -> bool {
    chat_file / 100 * 115 + image_files / 10 * 17 + 3 * GIB > budget
}
/// sd-server frees the model's memory after this many idle seconds.
const IDLE_RELEASE_SECS: &str = "300";

// ---------- model bundles ----------

pub struct BundleFile {
    /// Recipe slot this file fills, e.g. "diffusion_model".
    pub slot: &'static str,
    /// sd-server category folder.
    pub dir: &'static str,
    pub repo: &'static str,
    /// Path inside the Hugging Face repo.
    pub path: &'static str,
    pub size_mb: u64,
}

impl BundleFile {
    fn file_name(&self) -> &'static str {
        self.path.rsplit('/').next().unwrap_or(self.path)
    }
    /// The id sd-server uses for the file: its path under the first model root.
    fn model_id(&self) -> String {
        format!("{}/{}", self.dir, self.file_name())
    }
}

pub struct Bundle {
    pub id: &'static str,
    pub name: &'static str,
    pub description: &'static str,
    /// sd-server built-in recipe.
    pub recipe: &'static str,
    /// Picture sides must be multiples of this (16 for Z-Image, 32 for Qwen-Image). Sizes that
    /// aren't are drawn a little bigger and trimmed back to the exact size.
    pub size_multiple: u32,
    /// Uses guidance (its recipe's cfg is above 1), so a negative prompt ("Leave out") has an
    /// effect. The fast distilled models (Turbo, Klein) run at cfg 1 and ignore it.
    pub guidance: bool,
    /// Writes short words inside the scene when they're quoted in the prompt. Models without it
    /// garble them, so the Images page points to Exact text instead.
    pub scene_text: bool,
    /// What it's best at, in a few words, for agents choosing a model (`generate_image`'s `model`).
    pub best_for: &'static str,
    pub files: &'static [BundleFile],
}

impl Bundle {
    fn size(&self) -> u64 {
        self.files.iter().map(|f| f.size_mb * MIB).sum()
    }
}

const VAE: BundleFile =
    BundleFile { slot: "vae", dir: "vae", repo: "Comfy-Org/z_image_turbo", path: "split_files/vae/ae.safetensors", size_mb: 319 };

/// Curated models, none gated on Hugging Face. Z-Image is Apache-2.0; Qwen-Image 2.1 is under the
/// non-commercial Qwen Research License, which its description says.
pub const BUNDLES: &[Bundle] = &[
    Bundle {
        id: "z-image-turbo",
        name: "Z-Image Turbo",
        description: "Fast, sharp photos and illustrations in 9 steps. Best quality; needs about 12 GB of GPU memory.",
        recipe: "z-image-turbo",
        size_multiple: 16,
        guidance: false,
        scene_text: true,
        best_for: "the default: sharp photos and illustrations, good all round",
        files: &[
            BundleFile {
                slot: "diffusion_model",
                dir: "diffusion_models",
                repo: "leejet/Z-Image-Turbo-GGUF",
                path: "z_image_turbo-Q8_0.gguf",
                size_mb: 6272,
            },
            BundleFile {
                slot: "llm",
                dir: "text_encoders",
                repo: "unsloth/Qwen3-4B-Instruct-2507-GGUF",
                path: "Qwen3-4B-Instruct-2507-Q8_0.gguf",
                size_mb: 4082,
            },
            VAE,
        ],
    },
    Bundle {
        id: "z-image-turbo-small",
        name: "Z-Image Turbo (small)",
        description: "The same model, compressed to fit computers with less memory. Slightly softer detail.",
        recipe: "z-image-turbo",
        size_multiple: 16,
        guidance: false,
        scene_text: true,
        best_for: "the same as Z-Image Turbo, a little softer",
        files: &[
            BundleFile {
                slot: "diffusion_model",
                dir: "diffusion_models",
                repo: "leejet/Z-Image-Turbo-GGUF",
                path: "z_image_turbo-Q4_K.gguf",
                size_mb: 3685,
            },
            BundleFile {
                slot: "llm",
                dir: "text_encoders",
                repo: "unsloth/Qwen3-4B-Instruct-2507-GGUF",
                path: "Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
                size_mb: 2381,
            },
            VAE,
        ],
    },
    // Files checked on Hugging Face on 11 December 2026 (sizes and SHA-256 as listed there). The
    // diffusion weights are ComfyUI's INT8 "convrot" safetensors, which sd-server loads directly;
    // the text encoder is the GGUF the stable-diffusion.cpp docs use. No vision projector: it's
    // only needed for editing pictures.
    Bundle {
        id: "qwen-image-21-turbo",
        name: "Qwen-Image 2.1 Turbo",
        description: "Best at writing words inside the picture (signs, posters, labels), in 8 steps. Slower than Z-Image \
                      and needs about 15 GB of GPU memory. Non-commercial license (Qwen Research License): research and \
                      evaluation only; commercial use needs a license from Alibaba's Qwen team.",
        recipe: "qwen-image-21-turbo",
        size_multiple: 32,
        guidance: false,
        scene_text: true,
        best_for: "words inside the scene (signs, labels, posters); slow; non-commercial use only",
        files: &[
            BundleFile {
                slot: "diffusion_model",
                dir: "diffusion_models",
                repo: "Comfy-Org/Qwen-Image-2.1",
                path: "diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors",
                size_mb: 6921,
            },
            BundleFile {
                slot: "llm",
                dir: "text_encoders",
                repo: "Qwen/Qwen3-VL-8B-Instruct-GGUF",
                path: "Qwen3VL-8B-Instruct-Q4_K_M.gguf",
                size_mb: 4795,
            },
            BundleFile {
                slot: "vae",
                dir: "vae",
                repo: "Comfy-Org/Qwen-Image-2.1",
                path: "vae/qwen_image_2.1_vae_bf16.safetensors",
                size_mb: 645,
            },
        ],
    },
    // Files checked on Hugging Face on 15 December 2026 (all Apache-2.0, not gated); see
    // docs/image-models.md for how these were chosen.
    Bundle {
        id: "ernie-image-turbo",
        name: "ERNIE Image Turbo",
        description: "Baidu's model for posters, signs and layouts: writes longer text in pictures well (English and \
                      Chinese), in 8 steps. Free for any use, including commercial (Apache-2.0).",
        recipe: "ernie-image-turbo",
        size_multiple: 16,
        guidance: false,
        scene_text: true,
        best_for: "text in pictures (posters, signs, labels, layouts) that may be used commercially",
        files: &[
            BundleFile {
                slot: "diffusion_model",
                dir: "diffusion_models",
                repo: "unsloth/ERNIE-Image-Turbo-GGUF",
                path: "ernie-image-turbo-Q8_0.gguf",
                size_mb: 8293,
            },
            BundleFile {
                slot: "llm",
                dir: "text_encoders",
                repo: "unsloth/Ministral-3-3B-Instruct-2512-GGUF",
                path: "Ministral-3-3B-Instruct-2512-Q4_K_M.gguf",
                size_mb: 2048,
            },
            FLUX2_VAE,
        ],
    },
    Bundle {
        id: "flux2-klein-4b",
        name: "FLUX.2 Klein 4B",
        description: "Black Forest Labs' small model: the fastest here, in 4 steps, for quick drafts and photos. A step \
                      below Z-Image in detail; weaker at hands and text. Free for any use (Apache-2.0).",
        recipe: "flux2-klein-4b",
        size_multiple: 16,
        guidance: false,
        // Near the bottom of the arena boards for text rendering (docs/image-models.md).
        scene_text: false,
        best_for: "speed: quick drafts and simple photos (weaker at hands and text)",
        files: &[
            BundleFile {
                slot: "diffusion_model",
                dir: "diffusion_models",
                repo: "leejet/FLUX.2-klein-4B-GGUF",
                path: "flux-2-klein-4b-Q8_0.gguf",
                size_mb: 4102,
            },
            BundleFile {
                slot: "llm",
                dir: "text_encoders",
                repo: "unsloth/Qwen3-4B-GGUF",
                path: "Qwen3-4B-Q8_0.gguf",
                size_mb: 4083,
            },
            FLUX2_VAE,
        ],
    },
];

/// The FLUX.2 VAE, shared by ERNIE Image and FLUX.2 Klein (Comfy-Org's Apache-2.0 copy; Black
/// Forest Labs' own copies are gated).
const FLUX2_VAE: BundleFile = BundleFile {
    slot: "vae",
    dir: "vae",
    repo: "Comfy-Org/flux2-klein-4B",
    path: "split_files/vae/flux2-vae.safetensors",
    size_mb: 321,
};

/// The files of `b` that none of `others` uses (the same folder and file name), so deleting `b`
/// leaves the others working.
fn files_only_in(b: &'static Bundle, others: &[&Bundle]) -> Vec<&'static BundleFile> {
    b.files
        .iter()
        .filter(|f| !others.iter().any(|o| o.files.iter().any(|g| g.dir == f.dir && g.file_name() == f.file_name())))
        .collect()
}

fn bundle(id: &str) -> anyhow::Result<&'static Bundle> {
    BUNDLES.iter().find(|b| b.id == id).ok_or_else(|| anyhow!("unknown image model `{id}`"))
}

/// The bundle that suits this computer: the full one when the GPU (or, without a known GPU
/// share, the RAM) has room for it with space to spare.
fn recommended_bundle() -> &'static str {
    let fit = crate::fit::info();
    let roomy = match fit.gpu_budget {
        Some(budget) => budget >= 16 * GIB,
        None => fit.ram_total >= 24 * GIB,
    };
    if roomy { "z-image-turbo" } else { "z-image-turbo-small" }
}

// ---------- status types ----------

#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct EngineInfo {
    pub version: String,
    pub asset: String,
}

#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct BundleInfo {
    pub id: String,
    pub name: String,
    pub description: String,
    pub size: u64,
    pub installed: bool,
    pub recommended: bool,
    /// Uses guidance, so "Leave out" (the negative prompt) has an effect.
    pub guidance: bool,
    /// Writes short quoted words inside the scene.
    pub scene_text: bool,
}

#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct ImagesStatus {
    /// None when image generation can run here; otherwise why not.
    pub unsupported: Option<String>,
    pub engine: Option<EngineInfo>,
    pub running: bool,
    pub bundles: Vec<BundleInfo>,
    pub gallery_dir: String,
}

#[derive(Deserialize, Clone, Debug, Default)]
#[serde(default, rename_all = "camelCase")]
pub struct GenRequest {
    pub prompt: String,
    pub negative_prompt: Option<String>,
    /// The size the model draws at (about one megapixel; see `base_size`).
    pub width: Option<u32>,
    pub height: Option<u32>,
    /// A bigger final size (2K, 4K): the picture is drawn at `width`×`height`, enlarged, and given
    /// a second, lighter pass at full size that adds detail (sd-server's "hires fix").
    pub target_width: Option<u32>,
    pub target_height: Option<u32>,
    pub steps: Option<u32>,
    pub seed: Option<i64>,
    /// Bundle id; defaults to an installed one.
    pub model: Option<String>,
    /// Exact words written on the finished picture with a real font (always spelled right, any
    /// language). The model is asked to leave room for them and draw no text of its own.
    pub text: Option<crate::textart::TextOverlay>,
    /// Change an existing picture instead of starting from scratch: a gallery picture's id…
    pub from_image: Option<String>,
    /// …or a picture from the computer, as a data URL (PNG, JPEG or WebP).
    pub init_image: Option<String>,
    /// How much of it to redraw, 0.05–1 (default `DEFAULT_STRENGTH`): low keeps it and adds detail,
    /// high redraws it freely.
    pub strength: Option<f32>,
    /// Only change where this is white: a data URL PNG painted over the picture on the Images page.
    pub mask: Option<String>,
    /// Make the picture being changed bigger: its new long side in pixels (shape kept). It's
    /// enlarged, then redrawn at that size, adding detail. Without it a change keeps the size.
    pub long_side: Option<u32>,
}

/// How much "Make bigger" redraws when the request doesn't say: enough for new detail (the fast
/// models change little below 0.5), little enough to keep the picture.
pub const BIGGER_STRENGTH: f32 = 0.55;

/// The size a w×h picture is made bigger to: long side `long`, shape kept, sides multiples of 16.
/// Refused above `MAX_SIDE`, or when it wouldn't be bigger.
pub fn bigger_size(w: u32, h: u32, long: u32) -> anyhow::Result<(u32, u32)> {
    if long > MAX_SIDE {
        bail!("{long} pixels is too big: the longest side can be {MAX_SIDE} (4K is 3840).");
    }
    if long <= w.max(h) {
        bail!("The picture is already {w}×{h}; choose a long side above {}.", w.max(h));
    }
    let scale = f64::from(long) / f64::from(w.max(h).max(1));
    let side = |x: u32| (((f64::from(x) * scale / 16.0).round() as u32) * 16).max(16);
    Ok((side(w), side(h)))
}

/// How much a change redraws when the request doesn't say ("small changes"). The fast models pull
/// a picture back to itself below about 0.7: on 15 December 2026 Z-Image changed almost nothing at
/// 0.5, added the asked-for blue stripes keeping the layout at 0.7, and drew anew at 0.95.
pub const DEFAULT_STRENGTH: f32 = 0.7;

/// A change is drawn at most this big (one megapixel); bigger pictures are scaled down, keeping
/// their shape. 2K and 4K pictures come back at about 1 MP.
const CHANGE_MAX_PIXELS: f64 = 1_048_576.0;

/// The size a w×h picture is changed at: as it is up to one megapixel, else scaled down; sides
/// multiples of 16, at least 256.
pub fn change_size(w: u32, h: u32) -> (u32, u32) {
    let scale = (CHANGE_MAX_PIXELS / (f64::from(w.max(1)) * f64::from(h.max(1)))).sqrt().min(1.0);
    let side = |x: u32| (((f64::from(x) * scale / 16.0).round() as u32) * 16).max(256);
    (side(w), side(h))
}

/// A picture to change, as sd-server takes it: the picture at the size it's drawn at, and the
/// painted area (white: redraw), both PNG data URLs.
struct Source {
    init: String,
    mask: Option<String>,
    strength: f32,
}

fn decode_data_url(url: &str) -> anyhow::Result<Vec<u8>> {
    let b64 = url.split_once(',').map_or(url, |(_, b)| b);
    base64::engine::general_purpose::STANDARD.decode(b64.trim()).context("the picture isn't valid base64")
}

fn png_data_url(img: &image::DynamicImage) -> anyhow::Result<String> {
    let mut out = std::io::Cursor::new(Vec::new());
    img.write_to(&mut out, image::ImageFormat::Png)?;
    Ok(format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(out.into_inner())))
}

/// The picture and painted area at w×h. The area is scaled with the picture (it was painted on
/// the picture as shown), and grey where the brush's soft edge was, which sd-server blends.
fn prepare_source(img: &image::DynamicImage, mask: Option<&str>, (w, h): (u32, u32), strength: f32) -> anyhow::Result<Source> {
    use image::imageops::FilterType;
    let init = image::DynamicImage::ImageRgb8(img.resize_exact(w, h, FilterType::Lanczos3).to_rgb8());
    let mask = match mask {
        Some(m) => {
            let painted = image::load_from_memory(&decode_data_url(m)?).context("couldn't read the painted area")?.to_luma8();
            if painted.pixels().all(|p| p.0[0] < 16) {
                None // Nothing painted: change the whole picture.
            } else {
                Some(png_data_url(&image::DynamicImage::ImageLuma8(image::imageops::resize(&painted, w, h, FilterType::Triangle)))?)
            }
        }
        None => None,
    };
    Ok(Source { init: png_data_url(&init)?, mask, strength: strength.clamp(0.05, 1.0) })
}

/// Largest final side: 4K is 3840; sd-server's recipes go up to 4096.
pub const MAX_SIDE: u32 = 4096;

/// Pictures bigger than this (in pixels) take the chat model's memory too: the second pass at
/// full size needs much more working memory than the model files suggest.
const BIG_PICTURE: u64 = 2_000_000;

/// The size the model draws a shape at: about one megapixel, sides multiples of 16 (image models
/// are trained near that size; asked for 4K directly they slow down and repeat the subject).
/// Keep in step with `SHAPES` on the Images page.
pub fn base_size(shape: &str) -> (u32, u32) {
    match shape {
        "portrait" => (832, 1216),
        "landscape" => (1216, 832),
        // 16:9 exactly, so 2K and 4K come out as 2560×1440 and 3840×2160.
        "wide" => (1280, 720),
        // 21:9 (2.4:1): 4K is 3840×1600.
        "ultrawide" => (1536, 640),
        "small" => (768, 768),
        _ => (1024, 1024),
    }
}

/// The "quick" size: three quarters of each side of the base size (about 0.56 megapixels, 768×768
/// for a square), sides multiples of 16. About twice as fast as the base size; the default, since
/// a 1024×1024 picture took about 12 minutes on a laptop's integrated GPU (15 December 2026).
/// Keep in step with `drawSize` on the Images page.
pub fn quick_size(base: (u32, u32)) -> (u32, u32) {
    scaled(base, 0.75)
}

/// Each side times `factor`, rounded to a multiple of 16.
fn scaled(base: (u32, u32), factor: f64) -> (u32, u32) {
    let side = |x: u32| ((f64::from(x) * factor / 16.0).round() as u32) * 16;
    (side(base.0), side(base.1))
}

/// The size a shape is drawn at for a resolution: "draft" is half of each side (512×512 for a
/// square, about 4× faster than standard: for trying ideas), "quick" three quarters, otherwise
/// the base size (2K and 4K are drawn at the base size, then enlarged).
/// Keep in step with `drawSize` on the Images page.
pub fn draw_size(shape: &str, size: &str) -> (u32, u32) {
    match size {
        "draft" => scaled(base_size(shape), 0.5),
        "quick" => quick_size(base_size(shape)),
        _ => base_size(shape),
    }
}

/// The final size for a resolution: "2k" has a long side of 2560, "4k" of 3840, the shape kept and
/// sides rounded to multiples of 16. None for the standard size (or a size it doesn't know).
/// Keep in step with `targetSize` on the Images page.
pub fn target_size(base: (u32, u32), size: &str) -> Option<(u32, u32)> {
    let long = match size {
        "2k" => 2560.0,
        "4k" => 3840.0,
        _ => return None,
    };
    let (w, h) = base;
    let scale = long / f64::from(w.max(h));
    let side = |x: u32| ((f64::from(x) * scale / 16.0).round() as u32) * 16;
    Some((side(w), side(h)))
}

/// Progress for the Images page while a picture is made.
#[derive(Serialize, Clone, Debug)]
#[serde(tag = "type", rename_all = "camelCase")]
pub enum GenEvent {
    /// Something to say before the job runs, e.g. "Starting the image engine…".
    #[serde(rename_all = "camelCase")]
    Status { message: String },
    /// sd-server's stage ("conditioning", "sampling", "vae_decode"…) with step counts, and the
    /// latest preview frame as a data URL when there is one.
    #[serde(rename_all = "camelCase")]
    Progress { stage: String, completed: Option<u64>, total: Option<u64>, elapsed_ms: u64, preview: Option<String> },
}

#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct GalleryImage {
    pub id: String,
    /// Absolute path of the PNG.
    pub path: String,
    pub prompt: String,
    #[serde(default)]
    pub negative_prompt: String,
    pub width: u32,
    pub height: u32,
    pub seed: i64,
    pub steps: Option<u32>,
    /// Bundle name, e.g. "Z-Image Turbo".
    pub model: String,
    pub created_at: i64,
    pub elapsed_ms: u64,
    /// The text written on it, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<crate::textart::TextOverlay>,
    /// A change of another picture: its gallery id, or "file" for one from the computer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub changed_from: Option<String>,
}

// ---------- the engine ----------

struct Inner {
    child: Option<Child>,
    tie: Option<crate::util::AppTie>,
    port: u16,
}

/// The running job, so it can be cancelled.
struct Job {
    base: String,
    id: String,
}

pub struct Images {
    root: PathBuf,
    inner: Mutex<Inner>,
    logs: Arc<Mutex<VecDeque<String>>>,
    start_lock: tokio::sync::Mutex<()>,
    /// sd-servers told to stop that may not have exited yet; the next start (and a chat model
    /// making room) waits for them, so the image model's memory is free before another loads.
    stopping: Mutex<Vec<tokio::process::Child>>,
    /// One picture at a time.
    gen_lock: tokio::sync::Mutex<()>,
    job: Mutex<Option<Job>>,
    /// Stop was pressed for the current picture. Checked at every stage, so it also works before
    /// sd-server has a job, and while it's in a step it can't interrupt (loading the model).
    stop_asked: std::sync::atomic::AtomicBool,
    /// Size of the last model used, to judge whether a chat model still fits next to it.
    last_bytes: Mutex<u64>,
}

impl Images {
    pub fn new(root: PathBuf) -> Self {
        Self {
            root,
            inner: Mutex::new(Inner { child: None, tie: None, port: 0 }),
            logs: Arc::new(Mutex::new(VecDeque::new())),
            start_lock: tokio::sync::Mutex::new(()),
            stopping: Mutex::new(Vec::new()),
            gen_lock: tokio::sync::Mutex::new(()),
            job: Mutex::new(None),
            stop_asked: std::sync::atomic::AtomicBool::new(false),
            last_bytes: Mutex::new(0),
        }
    }

    fn engine_dir(&self) -> PathBuf {
        self.root.join("image-engine")
    }
    fn install_dir(&self) -> PathBuf {
        self.engine_dir().join("current")
    }
    pub fn models_dir(&self) -> PathBuf {
        self.root.join("image-models")
    }
    pub fn gallery_dir(&self) -> PathBuf {
        self.root.join("images")
    }

    fn server_exe(&self) -> Option<PathBuf> {
        let name = if cfg!(windows) { "sd-server.exe" } else { "sd-server" };
        walkdir::WalkDir::new(self.install_dir())
            .max_depth(4)
            .into_iter()
            .filter_map(Result::ok)
            .find(|e| e.file_type().is_file() && e.file_name() == name)
            .map(|e| e.into_path())
    }

    pub fn install_info(&self) -> Option<EngineInfo> {
        let s = std::fs::read_to_string(self.engine_dir().join("engine.json")).ok()?;
        let info: EngineInfo = serde_json::from_str(&s).ok()?;
        self.server_exe().map(|_| info)
    }

    fn bundle_installed(&self, b: &Bundle) -> bool {
        b.files.iter().all(|f| self.models_dir().join(f.dir).join(f.file_name()).is_file())
    }

    pub fn status(&self) -> ImagesStatus {
        let recommended = recommended_bundle();
        ImagesStatus {
            unsupported: unsupported_reason(),
            engine: self.install_info(),
            running: self.running(),
            bundles: BUNDLES
                .iter()
                .map(|b| BundleInfo {
                    id: b.id.into(),
                    name: b.name.into(),
                    description: b.description.into(),
                    size: b.size(),
                    installed: self.bundle_installed(b),
                    recommended: b.id == recommended,
                    guidance: b.guidance,
                    scene_text: b.scene_text,
                })
                .collect(),
            gallery_dir: self.gallery_dir().to_string_lossy().into_owned(),
        }
    }

    pub fn running(&self) -> bool {
        let mut inner = self.inner.lock().unwrap();
        if let Some(code) = inner.child.as_mut().and_then(|c| c.try_wait().ok().flatten()) {
            self.push_log(format!("AlienLink: sd-server exited ({code})"));
            inner.child = None;
            inner.tie = None;
        }
        inner.child.is_some()
    }

    /// Tells sd-server to end and returns at once; the next start waits until it has exited.
    pub fn stop(&self) {
        let mut inner = self.inner.lock().unwrap();
        if let Some(mut child) = inner.child.take() {
            let _ = child.start_kill();
            self.stopping.lock().unwrap().push(child);
        }
        inner.tie = None;
    }

    /// Waits until every sd-server told to stop has exited and freed its memory (up to 15 s each).
    pub async fn wait_until_stopped(&self) {
        if !crate::util::wait_for_exits(&self.stopping, Duration::from_secs(15)).await {
            eprintln!("the previous sd-server took more than 15 s to close");
        }
    }

    /// Stops sd-server and waits (up to 15 s) until it has exited and Windows has let go of its
    /// files, so they can be replaced.
    pub async fn stop_and_wait(&self) {
        self.stop();
        self.wait_until_stopped().await;
        crate::util::end_processes_in(&self.install_dir());
    }

    /// Ends sd-server processes left running by a session that was force-quit.
    pub fn end_leftovers(&self) -> usize {
        crate::util::end_processes_in(&self.install_dir())
    }

    pub fn logs(&self) -> Vec<String> {
        self.logs.lock().unwrap().iter().cloned().collect()
    }

    fn push_log(&self, line: String) {
        let mut logs = self.logs.lock().unwrap();
        if logs.len() >= MAX_LOG_LINES {
            logs.pop_front();
        }
        logs.push_back(line);
    }

    fn log_tail(&self, n: usize) -> String {
        let logs = self.logs.lock().unwrap();
        logs.iter().skip(logs.len().saturating_sub(n)).cloned().collect::<Vec<_>>().join("\n")
    }

    /// Starts sd-server if it isn't running and returns its base URL.
    async fn ensure_running(&self, http: &reqwest::Client) -> anyhow::Result<String> {
        let _guard = self.start_lock.lock().await;
        if self.running() {
            return Ok(format!("http://127.0.0.1:{}", self.inner.lock().unwrap().port));
        }
        // An sd-server stopped earlier must be gone before a new one loads the model.
        self.wait_until_stopped().await;
        let exe = self.server_exe().ok_or_else(|| anyhow!("The image engine isn't installed yet. Install it on the Images page."))?;
        let models = self.models_dir();
        std::fs::create_dir_all(&models)?;
        let port = crate::engine::free_port()?;

        let mut cmd = tokio::process::Command::new(&exe);
        cmd.arg("--model-dir")
            .arg(&models)
            .args(["--listen-ip", "127.0.0.1", "--listen-port", &port.to_string()])
            .args(["--weight-residency-ttl", IDLE_RELEASE_SECS])
            // Flash attention works in small blocks. Without it, a 1024×1024 picture's attention
            // table is bigger than an integrated GPU takes in one piece, so sd-server runs it on the
            // processor every step: 153 s a step instead of 84 s on the laptop's Intel GPU
            // (15 December 2026). sd-server's own "auto" choice tests a tiny case and turns it off.
            // `--flash-attn on`, not `--attn-type flash`: builds before `--attn-type` (such as
            // master-1141) print their help and exit on it, and newer builds read `--flash-attn on`
            // as `--attn-type flash`.
            .args(["--flash-attn", "on"]);
        if let Some(dir) = exe.parent() {
            cmd.current_dir(dir);
        }
        cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).kill_on_drop(true);
        crate::util::hide_window(&mut cmd);
        crate::util::own_process_group(&mut cmd);

        self.logs.lock().unwrap().clear();
        let mut child = cmd.spawn().with_context(|| format!("couldn't start {}", exe.display()))?;
        let tie = crate::util::tie_to_app(&child);
        for pipe in [
            child.stdout.take().map(|p| Box::new(p) as Box<dyn tokio::io::AsyncRead + Unpin + Send>),
            child.stderr.take().map(|p| Box::new(p) as Box<dyn tokio::io::AsyncRead + Unpin + Send>),
        ]
        .into_iter()
        .flatten()
        {
            let logs = self.logs.clone();
            tokio::spawn(async move {
                let mut lines = BufReader::new(pipe).lines();
                while let Ok(Some(raw)) = lines.next_line().await {
                    let Some(line) = clean_log_line(&raw) else { continue };
                    let mut logs = logs.lock().unwrap();
                    if logs.len() >= MAX_LOG_LINES {
                        logs.pop_front();
                    }
                    logs.push_back(line);
                }
            });
        }
        {
            let mut inner = self.inner.lock().unwrap();
            inner.child = Some(child);
            inner.tie = Some(tie);
            inner.port = port;
        }

        let base = format!("http://127.0.0.1:{port}");
        let deadline = Instant::now() + Duration::from_secs(90);
        loop {
            tokio::time::sleep(Duration::from_millis(300)).await;
            if !self.running() {
                bail!("The image engine stopped while starting:\n{}", self.log_tail(8));
            }
            if let Ok(r) = http.get(format!("{base}/sdcpp/v1/models/status")).timeout(Duration::from_secs(2)).send().await {
                if r.status().is_success() {
                    return Ok(base);
                }
            }
            if Instant::now() > deadline {
                self.stop();
                bail!("The image engine didn't start within 90 seconds:\n{}", self.log_tail(8));
            }
        }
    }

    /// Stops the picture being made; the generate call then returns "Stopped.". sd-server is asked
    /// to cancel its job; if it hasn't within `STOP_GRACE`, `generate` ends sd-server itself.
    pub async fn cancel(&self, http: &reqwest::Client) {
        self.stop_asked.store(true, std::sync::atomic::Ordering::SeqCst);
        self.cancel_job(http).await;
    }

    fn stop_asked(&self) -> bool {
        self.stop_asked.load(std::sync::atomic::Ordering::SeqCst)
    }

    async fn cancel_job(&self, http: &reqwest::Client) {
        let job = self.job.lock().unwrap().as_ref().map(|j| (j.base.clone(), j.id.clone()));
        if let Some((base, id)) = job {
            let _ = http.post(format!("{base}/sdcpp/v1/jobs/{id}/cancel")).timeout(Duration::from_secs(5)).send().await;
        }
    }

    /// Before a chat model loads, stops sd-server if its model and the chat model wouldn't both
    /// fit in the GPU memory they share (`budget`, from `engine::shared_gpu_budget`), and waits
    /// until it has exited, so its memory is free before the chat model loads.
    pub async fn release_for_chat(&self, chat_model_bytes: u64, budget: Option<u64>) {
        if let Some(budget) = budget {
            // Not while it's starting: it would come up after this check.
            let _no_starts = self.start_lock.lock().await;
            let image_bytes = *self.last_bytes.lock().unwrap();
            if self.running() && too_big_together(chat_model_bytes, image_bytes, budget) {
                self.push_log("AlienLink: stopped to make room for the chat model.".into());
                self.stop();
            }
        }
        // Also one stopped earlier for any reason (an idle stop, a failed start).
        self.wait_until_stopped().await;
    }

    // ---------- gallery ----------

    pub fn gallery(&self) -> Vec<GalleryImage> {
        let mut out: Vec<GalleryImage> = std::fs::read_dir(self.gallery_dir())
            .into_iter()
            .flatten()
            .filter_map(Result::ok)
            .filter(|e| e.path().extension().is_some_and(|x| x == "json"))
            .filter_map(|e| serde_json::from_str::<GalleryImage>(&std::fs::read_to_string(e.path()).ok()?).ok())
            .filter(|g| Path::new(&g.path).is_file())
            .collect();
        out.sort_by(|a, b| b.created_at.cmp(&a.created_at));
        out
    }

    fn gallery_file(&self, id: &str, ext: &str) -> anyhow::Result<PathBuf> {
        if id.is_empty() || !id.chars().all(|c| c.is_ascii_alphanumeric() || c == '-') {
            bail!("invalid image id");
        }
        Ok(self.gallery_dir().join(format!("{id}.{ext}")))
    }

    pub fn read_data_url(&self, id: &str) -> anyhow::Result<String> {
        let bytes = std::fs::read(self.gallery_file(id, "png")?).context("image not found")?;
        Ok(format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(bytes)))
    }

    /// Deletes an image model's files for good: removed from disk, not moved to the Recycle Bin
    /// (or the Mac's Trash), so the space is free at once. Files another downloaded model shares
    /// (a VAE, say) stay. Refused while a picture is being made; sd-server is stopped first, since
    /// Windows won't delete a file in use. Returns the bytes freed.
    pub async fn delete_bundle(&self, id: &str) -> anyhow::Result<u64> {
        let b = bundle(id)?;
        let Ok(_no_pictures) = self.gen_lock.try_lock() else {
            bail!("A picture is being made. Delete {} once it's done, or stop it first.", b.name)
        };
        {
            let _no_starts = self.start_lock.lock().await;
            self.stop_and_wait().await;
        }
        let others: Vec<&Bundle> = BUNDLES.iter().filter(|o| o.id != b.id && self.bundle_installed(o)).collect();
        let mut freed = 0;
        for f in files_only_in(b, &others) {
            let path = self.models_dir().join(f.dir).join(f.file_name());
            if let Ok(meta) = std::fs::metadata(&path) {
                std::fs::remove_file(&path).with_context(|| format!("couldn't delete {}", path.display()))?;
                freed += meta.len();
            }
            // Its checksum record, and an unfinished download of it.
            let part = path.with_file_name(format!("{}.part", f.file_name()));
            for extra in [crate::download::checksum_record(&path), part.clone(), crate::download::checksum_record(&part)] {
                if let Ok(meta) = std::fs::metadata(&extra) {
                    if std::fs::remove_file(&extra).is_ok() {
                        freed += meta.len();
                    }
                }
            }
        }
        Ok(freed)
    }

    /// A gallery picture to change: its copy without the Exact text when it has one (redrawn
    /// letters come out garbled; the text is written on again afterwards), else the picture.
    fn read_for_change(&self, id: &str) -> anyhow::Result<Vec<u8>> {
        let clean = self.gallery_file(id, "clean.png")?;
        let path = if clean.is_file() { clean } else { self.gallery_file(id, "png")? };
        std::fs::read(&path).context("that picture isn't in the gallery any more")
    }

    pub fn delete(&self, id: &str) -> anyhow::Result<()> {
        for ext in ["png", "clean.png", "json"] {
            let p = self.gallery_file(id, ext)?;
            if p.exists() {
                std::fs::remove_file(p)?;
            }
        }
        Ok(())
    }

    fn save(&self, meta: &mut GalleryImage, png: &[u8]) -> anyhow::Result<()> {
        std::fs::create_dir_all(self.gallery_dir())?;
        let png_path = self.gallery_file(&meta.id, "png")?;
        std::fs::write(&png_path, png)?;
        meta.path = png_path.to_string_lossy().into_owned();
        crate::util::write_json_atomic(&self.gallery_file(&meta.id, "json")?, meta)
    }
}

/// stable-diffusion.cpp's Mac builds that have the server API AlienLink uses (model folders,
/// recipes, jobs) are built on macOS 26 and need macOS 26 or newer to start. The last builds for
/// macOS 15 (July 2026) predate that API.
const MIN_MACOS_MAJOR: u32 = 26;

/// This Mac's macOS major version, e.g. 26 for "26.1".
fn macos_major() -> Option<u32> {
    sysinfo::System::os_version().ok()?.split('.').next()?.trim().parse().ok()
}

/// The macOS version a release asset was built on, from names like
/// "sd-master-e637c7b-bin-Darwin-macOS-26.7.2-arm64.zip" (its minimum macOS is that major).
fn asset_macos_major(name: &str) -> Option<u32> {
    let rest = name.split("-Darwin-macOS-").nth(1)?;
    rest.split(['.', '-']).next()?.parse().ok()
}

/// Why image generation can't run on this computer, if it can't.
fn unsupported_reason() -> Option<String> {
    if cfg!(all(target_os = "macos", not(target_arch = "aarch64"))) {
        return Some("Image generation needs a Mac with Apple silicon (M1 or newer).".into());
    }
    if cfg!(target_os = "macos") {
        if let Some(major) = macos_major().filter(|m| *m < MIN_MACOS_MAJOR) {
            let version = sysinfo::System::os_version().unwrap_or_else(|_| major.to_string());
            return Some(format!(
                "Image generation needs macOS {MIN_MACOS_MAJOR} (Tahoe) or newer: the image engine's Mac builds require it. \
                 This Mac has macOS {version}. Update macOS in System Settings › General › Software Update to use it."
            ));
        }
    }
    if !cfg!(any(target_os = "macos", windows, all(target_os = "linux", target_arch = "x86_64"))) {
        return Some("stable-diffusion.cpp has no ready-made build for this computer.".into());
    }
    None
}

// ---------- installing ----------

#[derive(Deserialize)]
struct GhRelease {
    tag_name: String,
    assets: Vec<GhAsset>,
}

#[derive(Deserialize, Clone)]
struct GhAsset {
    name: String,
    size: u64,
    browser_download_url: String,
    /// "sha256:<hex>", which GitHub lists for release files.
    #[serde(default)]
    digest: Option<String>,
}

/// The release files for this computer: the build, plus the CUDA runtime on Windows/NVIDIA.
fn pick_assets(release: &GhRelease, backend: &str) -> Option<Vec<GhAsset>> {
    let find = |pred: &dyn Fn(&str) -> bool| release.assets.iter().find(|a| pred(&a.name)).cloned();
    if cfg!(target_os = "macos") {
        // Only builds this Mac can start (built on its macOS or older) that have the server API
        // (built on macOS 26 or newer).
        let this_mac = macos_major().unwrap_or(u32::MAX);
        return find(&|n| {
            n.contains("-bin-Darwin-")
                && n.ends_with("-arm64.zip")
                && asset_macos_major(n).is_some_and(|m| (MIN_MACOS_MAJOR..=this_mac).contains(&m))
        })
        .map(|a| vec![a]);
    }
    if cfg!(windows) {
        return match backend {
            "cuda" => {
                let main = find(&|n| n.starts_with("sd-") && n.ends_with("-bin-win-cuda12-x64.zip"))?;
                let mut out = vec![main];
                out.extend(find(&|n| n.starts_with("cudart-sd-bin-win-cu12") && n.ends_with(".zip")));
                Some(out)
            }
            "vulkan" => find(&|n| n.starts_with("sd-") && n.ends_with("-bin-win-vulkan-x64.zip")).map(|a| vec![a]),
            _ => find(&|n| n.starts_with("sd-") && n.ends_with("-bin-win-cpu-x64.zip")).map(|a| vec![a]),
        };
    }
    if backend == "vulkan" {
        find(&|n| n.contains("-bin-Linux-") && n.ends_with("-x86_64-vulkan.zip")).map(|a| vec![a])
    } else {
        find(&|n| n.contains("-bin-Linux-") && n.ends_with("-x86_64.zip")).map(|a| vec![a])
    }
}

/// Downloads the newest stable-diffusion.cpp build for this computer into the image engine folder.
pub async fn install(state: Arc<AppState>, app: AppHandle) -> anyhow::Result<EngineInfo> {
    if let Some(why) = unsupported_reason() {
        bail!(why);
    }
    let images = &state.images;
    let backend = {
        let b = state.settings.read().await.engine_backend.clone();
        if b == "auto" || b.is_empty() || cfg!(target_os = "macos") { crate::engine::detect_backend().await } else { b }
    };
    let releases: Vec<GhRelease> = state
        .http
        .get("https://api.github.com/repos/leejet/stable-diffusion.cpp/releases?per_page=10")
        .header("Accept", "application/vnd.github+json")
        .send()
        .await?
        .error_for_status()
        .context("couldn't list stable-diffusion.cpp releases on GitHub")?
        .json()
        .await?;
    let (release, assets) = releases
        .iter()
        .find_map(|r| pick_assets(r, &backend).map(|a| (r, a)))
        .ok_or_else(|| anyhow!("No stable-diffusion.cpp build found for this computer ({backend})"))?;

    let id = format!("image-engine-{}", release.tag_name);
    let total: u64 = assets.iter().map(|a| a.size).sum();
    let label = format!("Image engine (stable-diffusion.cpp {})", release.tag_name);
    let cancel = state.downloads.begin(&app, &id, "images", &label, Some(total));

    let result: anyhow::Result<EngineInfo> = async {
        let tmp = state.tmp_dir();
        let mut done = 0u64;
        let mut files = Vec::new();
        let mut verified = true;
        for a in &assets {
            let dest = tmp.join(&a.name);
            let base = done;
            let sha256 = a.digest.as_deref().and_then(|d| d.strip_prefix("sha256:"));
            verified &= crate::download::fetch_to_file(&state.http, &a.browser_download_url, &dest, None, sha256, &cancel, |n, speed| {
                state.downloads.progress(&app, &id, base + n, speed)
            })
            .await?;
            done += a.size;
            files.push(dest);
        }
        state.downloads.update(&app, &id, |p| {
            p.status = "extracting".into();
            p.verified = verified;
        });

        // Unpacked next to the installed engine, then swapped in once sd-server has fully exited
        // (see `engine::install`). If the old one can't be moved, it stays as it was.
        let dir = images.install_dir();
        let incoming = images.engine_dir().join("incoming");
        if incoming.exists() {
            tokio::fs::remove_dir_all(&incoming).await.context("couldn't clear an earlier, unfinished install")?;
        }
        tokio::fs::create_dir_all(&incoming).await?;
        for f in &files {
            crate::engine::extract(f, &incoming).await?;
        }
        if crate::engine::find_file(&incoming, if cfg!(windows) { "sd-server.exe" } else { "sd-server" }).is_none() {
            let _ = tokio::fs::remove_dir_all(&incoming).await;
            bail!("sd-server wasn't found in the downloaded build");
        }
        {
            let _no_starts = images.start_lock.lock().await;
            images.stop_and_wait().await;
            if let Err(e) = crate::util::replace_dir(&dir, &incoming).await {
                let _ = tokio::fs::remove_dir_all(&incoming).await;
                return Err(e);
            }
        }
        for f in &files {
            let _ = tokio::fs::remove_file(f).await;
            let _ = tokio::fs::remove_file(crate::download::checksum_record(f)).await;
        }
        let exe = images.server_exe().ok_or_else(|| anyhow!("sd-server wasn't found in the downloaded build"))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&exe, std::fs::Permissions::from_mode(0o755));
        }
        let _ = exe;
        let info = EngineInfo { version: release.tag_name.clone(), asset: assets[0].name.clone() };
        crate::util::write_json_atomic(&images.engine_dir().join("engine.json"), &info)?;
        Ok(info)
    }
    .await;

    let unit = result.as_ref().map(|_| ()).map_err(|e| anyhow!("{e:#}"));
    state.downloads.finish(&app, &id, &unit);
    result
}

/// Downloads a model bundle's files from Hugging Face (skipping ones already there).
pub async fn download_bundle(state: Arc<AppState>, app: AppHandle, bundle_id: &str) -> anyhow::Result<()> {
    let b = bundle(bundle_id)?;
    let models = state.images.models_dir();
    let missing: Vec<&BundleFile> = b.files.iter().filter(|f| !models.join(f.dir).join(f.file_name()).is_file()).collect();
    if missing.is_empty() {
        return Ok(());
    }
    let token = state.settings.read().await.hf_token.clone();
    let id = format!("image-model-{}", b.id);
    let total: u64 = missing.iter().map(|f| f.size_mb * MIB).sum();
    let cancel = state.downloads.begin(&app, &id, "images", b.name, Some(total));

    let result: anyhow::Result<()> = async {
        let mut done = 0u64;
        // Checksums by repo (a bundle's files come from a few repos), to verify each file against.
        let mut checksums: std::collections::HashMap<&str, std::collections::HashMap<String, String>> = Default::default();
        let mut verified = true;
        for f in &missing {
            if !checksums.contains_key(f.repo) {
                let sums = crate::models::lfs_checksums(&state, f.repo, token.as_deref()).await.unwrap_or_else(|e| {
                    eprintln!("no checksums for {}, downloading unchecked: {e:#}", f.repo);
                    Default::default()
                });
                checksums.insert(f.repo, sums);
            }
            let sha256 = checksums[f.repo].get(f.path).map(String::as_str);
            let url = format!("https://huggingface.co/{}/resolve/main/{}", f.repo, f.path);
            let base = done;
            verified &= crate::download::fetch_with_retries(
                &state.http,
                &url,
                &models.join(f.dir).join(f.file_name()),
                token.as_deref(),
                sha256,
                &cancel,
                |n, speed| state.downloads.progress(&app, &id, base + n, speed),
                |note| state.downloads.update(&app, &id, |p| p.error = note),
            )
            .await?;
            done += f.size_mb * MIB;
        }
        state.downloads.update(&app, &id, |p| p.verified = verified);
        Ok(())
    }
    .await;
    state.downloads.finish(&app, &id, &result);
    result
}

// ---------- generating ----------

/// A seed from the clock and a random id, so it can be recorded and reused.
fn random_seed() -> i64 {
    let bytes = *uuid::Uuid::new_v4().as_bytes();
    i64::from(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) & 0x7fff_ffff)
}

/// Guidance used on a fast (cfg 1) model when "Leave out" has text, so the negative prompt has an
/// effect. Kept low: the distilled models are trained for cfg 1 and get harsh colours higher up.
pub const LEAVE_OUT_CFG: f64 = 2.0;

fn request_body(req: &GenRequest, b: &Bundle, seed: i64, preview: &str, source: Option<&Source>) -> Value {
    let models: serde_json::Map<String, Value> = b.files.iter().map(|f| (f.slot.to_string(), Value::String(f.model_id()))).collect();
    let mut body = json!({
        "prompt": req.prompt.trim(),
        "negative_prompt": req.negative_prompt.as_deref().unwrap_or("").trim(),
        "seed": seed,
        "batch_count": 1,
        "model": { "recipe": b.recipe, "models": models },
        "preview": preview,
        "preview_interval": 2,
        "output_format": "png",
    });
    if let Some(w) = req.width {
        body["width"] = json!(w);
    }
    if let Some(h) = req.height {
        body["height"] = json!(h);
    }
    if let Some(steps) = req.steps {
        body["sample_params"] = json!({ "sample_steps": steps });
    }
    // The fast models run at cfg 1, where sd-server skips the negative prompt. With "Leave out"
    // filled in, light guidance makes it count; every step then runs twice (about twice as slow).
    let leave_out = req.negative_prompt.as_deref().is_some_and(|n| !n.trim().is_empty());
    if leave_out && !b.guidance {
        if !body["sample_params"].is_object() {
            body["sample_params"] = json!({});
        }
        body["sample_params"]["guidance"] = json!({ "txt_cfg": LEAVE_OUT_CFG });
    }
    if let (Some(w), Some(h)) = (req.target_width, req.target_height) {
        // Drawn at the base size, enlarged (Lanczos), then a second pass at full size redraws
        // detail. A light pass (0.4) keeps the picture while sharpening it; 0 steps reuses the
        // first pass's count.
        body["hires"] = json!({
            "enabled": true,
            "upscaler": "Lanczos",
            "target_width": w,
            "target_height": h,
            "steps": 0,
            "denoising_strength": 0.4,
        });
    }
    // Finishing (VAE decoding) in tiles, at every size. In one piece, a 1024×1024 picture's
    // working data is bigger than an integrated GPU takes at once, so sd-server ran 7.4 GB of it
    // on the processor: 219 s, against 59 s in tiles on the laptop's Intel GPU (15 December 2026).
    // A 4K picture needs it anyway.
    body["vae_tiling_params"] = json!({ "enabled": true });
    // Changing a picture: it's the starting point instead of noise, and `strength` says how much
    // of it is redrawn. With a painted area, only that part changes.
    if let Some(s) = source {
        body["init_image"] = json!(s.init);
        body["strength"] = json!(s.strength);
        if let Some(m) = &s.mask {
            body["mask_image"] = json!(m);
        }
    }
    body
}

/// Asks sd-server to look at its model folders again (`POST /sdcpp/v1/models/refresh`), so files
/// downloaded after it started are known. A failure is only logged: the request then says what's wrong.
async fn refresh_model_files(http: &reqwest::Client, base: &str) {
    match http.post(format!("{base}/sdcpp/v1/models/refresh")).timeout(Duration::from_secs(30)).send().await {
        Ok(r) if r.status().is_success() => {}
        Ok(r) => eprintln!("sd-server model refresh answered {}", r.status()),
        Err(e) => eprintln!("sd-server model refresh failed: {e}"),
    }
}

/// One line of sd-server's output as it should read in the log and in error messages. Its text
/// progress bars redraw themselves within one line (`\r` and the "erase line" code `ESC[K`), so a
/// line can hold dozens of bars; only the last state is kept ("| 3/9 - 172.95s/it"), without
/// terminal codes. Blank lines are dropped.
fn clean_log_line(raw: &str) -> Option<String> {
    let last = raw.split(['\r']).flat_map(|s| s.split("\x1b[K")).filter(|s| !s.trim().is_empty()).last()?;
    let mut out = String::with_capacity(last.len());
    let mut chars = last.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' {
            // ESC [ parameters, then one letter.
            if chars.peek() == Some(&'[') {
                chars.next();
                while let Some(&n) = chars.peek() {
                    chars.next();
                    if n.is_ascii_alphabetic() {
                        break;
                    }
                }
            }
            continue;
        }
        out.push(c);
    }
    let out = out.trim_end().to_string();
    (!out.trim().is_empty()).then_some(out)
}

/// `x` rounded up to a multiple of `m`.
fn round_up(x: u32, m: u32) -> u32 {
    if m <= 1 { x } else { x.div_ceil(m) * m }
}

/// The request as sent to sd-server: sides rounded up to what the model needs (the picture is
/// trimmed back afterwards), and with words to write on it afterwards, a prompt that asks for
/// room for them and no lettering of its own (models misspell it).
fn as_sent(req: &GenRequest, b: &Bundle) -> GenRequest {
    let mut sent = req.clone();
    let up = |v: Option<u32>| v.map(|x| round_up(x, b.size_multiple));
    (sent.width, sent.height) = (up(req.width), up(req.height));
    (sent.target_width, sent.target_height) = (up(req.target_width), up(req.target_height));
    if let Some(t) = req.text.as_ref().filter(|t| !t.is_empty()) {
        let place = match t.place() {
            "top" => "at the top",
            "center" => "in the middle",
            _ => "at the bottom",
        };
        sent.prompt = format!(
            "{}. Leave clear, uncluttered space {place} of the picture for a caption. No text, letters, words or logos \
             anywhere in the picture.",
            req.prompt.trim().trim_end_matches('.')
        );
    }
    sent
}

/// The size the finished picture must have: the final size asked for, before any rounding up.
fn exact_size(req: &GenRequest) -> Option<(u32, u32)> {
    match (req.target_width, req.target_height) {
        (Some(w), Some(h)) => Some((w, h)),
        _ => req.width.zip(req.height),
    }
}

/// The final size a request asks for, checked: bigger than the base size, no side over `MAX_SIDE`.
/// None for an ordinary (one-pass) picture.
fn checked_target(req: &GenRequest) -> anyhow::Result<Option<(u32, u32)>> {
    let (Some(tw), Some(th)) = (req.target_width, req.target_height) else { return Ok(None) };
    let (w, h) = (req.width.unwrap_or(1024), req.height.unwrap_or(1024));
    if tw.max(th) > MAX_SIDE {
        bail!("{tw}×{th} is too big: the largest side can be {MAX_SIDE} pixels (4K is 3840).");
    }
    if tw <= w && th <= h {
        return Ok(None);
    }
    Ok(Some((tw, th)))
}

/// Makes one picture and saves it to the gallery. `on_event` hears the progress.
/// What `generate` returns when Stop was pressed.
pub const STOPPED: &str = "Stopped.";
/// How long sd-server gets to cancel a picture before it's ended.
const STOP_GRACE: Duration = Duration::from_secs(4);

pub async fn generate(state: &AppState, mut req: GenRequest, on_event: impl Fn(GenEvent)) -> anyhow::Result<(GalleryImage, Vec<u8>)> {
    if req.prompt.trim().is_empty() {
        bail!("Describe the picture you want first.");
    }
    // Changing a picture: it's drawn at its own size (at most one megapixel), not enlarged.
    let source_bytes = match (req.from_image.as_deref(), req.init_image.as_deref()) {
        (Some(id), _) => Some(state.images.read_for_change(id)?),
        (None, Some(url)) => Some(decode_data_url(url)?),
        _ => None,
    };
    let source_img = match source_bytes {
        Some(bytes) => Some(
            tokio::task::spawn_blocking(move || image::load_from_memory(&bytes))
                .await
                .map_err(|e| anyhow!("{e}"))?
                .context("couldn't read the picture to change: use a PNG, JPEG or WebP file")?,
        ),
        None => None,
    };
    // Making it bigger: enlarged to the new size, then redrawn there (light strength), which adds
    // real detail instead of stretching it. The same as the second pass of a new 2K/4K picture.
    if let Some(img) = &source_img {
        let (w, h) = match req.long_side {
            Some(long) => bigger_size(img.width(), img.height(), long)?,
            None => change_size(img.width(), img.height()),
        };
        (req.width, req.height) = (Some(w), Some(h));
        (req.target_width, req.target_height) = (None, None);
    }
    let target = checked_target(&req)?;
    if target.is_none() {
        // Not bigger than the base size: an ordinary one-pass picture.
        (req.target_width, req.target_height) = (None, None);
    }
    let drawn = target.or(req.width.zip(req.height));
    let big = drawn.is_some_and(|(w, h)| u64::from(w) * u64::from(h) > BIG_PICTURE);
    let images = &state.images;
    let _one_at_a_time = images.gen_lock.lock().await;
    images.stop_asked.store(false, std::sync::atomic::Ordering::SeqCst);
    let b = match req.model.as_deref() {
        Some(id) => bundle(id)?,
        None => BUNDLES
            .iter()
            .find(|b| images.bundle_installed(b))
            .ok_or_else(|| anyhow!("No image model yet. Download one on the Images page."))?,
    };
    if !images.bundle_installed(b) {
        bail!("{} isn't downloaded yet. Download it on the Images page.", b.name);
    }
    *images.last_bytes.lock().unwrap() = b.size();

    // The chat model and the image model share the GPU's memory: on a Mac, an integrated GPU,
    // or one graphics card. Filling it with both can freeze the whole computer.
    if big && state.engine.loaded_model().is_some() {
        // A 2K or 4K picture's second pass needs gigabytes of working memory on top of the model
        // files, which the size check below doesn't count. With integrated graphics sharing RAM,
        // too little left can freeze the whole computer, so the chat model makes room first.
        on_event(GenEvent::Status { message: "Unloading the chat model: a big picture needs its memory…".into() });
        state.engine.stop();
    } else if let (Some(budget), Some(loaded)) = (crate::engine::shared_gpu_budget(state).await, state.engine.loaded_model()) {
        let chat_bytes = crate::models::model_bytes(&state.models_dir().await.join(&loaded));
        if too_big_together(chat_bytes, b.size(), budget) {
            on_event(GenEvent::Status { message: "Unloading the chat model to make room for the image model…".into() });
            state.engine.stop();
        }
    }
    // A chat model stopped just now (or earlier) must be out of memory before the image model loads.
    state.engine.wait_until_stopped().await;
    if images.stop_asked() {
        bail!(STOPPED);
    }

    if !images.running() {
        on_event(GenEvent::Status { message: "Starting the image engine…".into() });
    }
    let base = images.ensure_running(&state.http).await?;
    if images.stop_asked() {
        bail!(STOPPED);
    }
    // sd-server lists the model files once, when it starts: a model downloaded since (Qwen-Image
    // added while Z-Image had been used) is "unknown" until it looks again. Rescanning the folder
    // is quick, so do it before every picture.
    refresh_model_files(&state.http, &base).await;

    // A live preview when this build offers the cheap latent projection.
    let preview = match state.http.get(format!("{base}/sdcpp/v1/capabilities")).send().await {
        Ok(r) => r.json::<Value>().await.ok().and_then(|v| {
            v.get("preview_modes")
                .and_then(Value::as_array)
                .filter(|modes| modes.iter().any(|m| m == "proj"))
                .map(|_| "proj")
        }),
        Err(_) => None,
    }
    .unwrap_or("none");

    let seed = req.seed.filter(|s| *s >= 0).unwrap_or_else(random_seed);
    let sent = as_sent(&req, b);
    // The picture to change at the size it's drawn at (rounded up for the model, like any picture).
    let source = match source_img {
        Some(img) => {
            let size = (sent.width.unwrap_or(img.width()), sent.height.unwrap_or(img.height()));
            let default = if req.long_side.is_some() { BIGGER_STRENGTH } else { DEFAULT_STRENGTH };
            let (mask, strength) = (req.mask.clone(), req.strength.unwrap_or(default));
            Some(
                tokio::task::spawn_blocking(move || prepare_source(&img, mask.as_deref(), size, strength))
                    .await
                    .map_err(|e| anyhow!("{e}"))??,
            )
        }
        None => None,
    };
    let resp = state
        .http
        .post(format!("{base}/sdcpp/v1/img_gen"))
        .json(&request_body(&sent, b, seed, preview, source.as_ref()))
        .send()
        .await?;
    let status = resp.status();
    let submitted: Value = resp.json().await.unwrap_or_default();
    if !status.is_success() {
        let msg = submitted.pointer("/error").and_then(|e| e.as_str().map(String::from).or_else(|| e.get("message").and_then(Value::as_str).map(String::from)));
        bail!("The image engine refused the request ({status}): {}", msg.unwrap_or_else(|| submitted.to_string()));
    }
    let job_id = submitted.get("id").and_then(Value::as_str).ok_or_else(|| anyhow!("the image engine returned no job id"))?.to_string();
    *images.job.lock().unwrap() = Some(Job { base: base.clone(), id: job_id.clone() });

    let started = Instant::now();
    // When Stop was pressed: sd-server is asked to cancel, and given `STOP_GRACE` to do it.
    let mut stop_since: Option<Instant> = None;
    let result = loop {
        if images.stop_asked() {
            match stop_since {
                // Also covers Stop pressed just before the job existed.
                None => {
                    stop_since = Some(Instant::now());
                    images.cancel_job(&state.http).await;
                }
                // sd-server only notices between drawing steps; loading a model or decoding the
                // picture can take minutes. Ending it stops at once and frees its memory; the next
                // picture starts it again.
                Some(t) if t.elapsed() > STOP_GRACE => {
                    images.push_log("AlienLink: Stop pressed; sd-server didn't cancel in time, ending it".into());
                    images.stop();
                    break Err(anyhow!(STOPPED));
                }
                Some(_) => {}
            }
        }
        tokio::time::sleep(Duration::from_millis(400)).await;
        let job: Value = match state.http.get(format!("{base}/sdcpp/v1/jobs/{job_id}")).timeout(Duration::from_secs(10)).send().await {
            Ok(r) => r.json().await.unwrap_or_default(),
            Err(e) => {
                if !images.running() {
                    break Err(anyhow!("The image engine stopped while generating:\n{}", images.log_tail(8)));
                }
                if started.elapsed() > Duration::from_secs(1800) {
                    break Err(anyhow!("No answer from the image engine: {e}"));
                }
                continue;
            }
        };
        let s = |p: &str| job.pointer(p).and_then(Value::as_str).unwrap_or_default().to_string();
        let n = |p: &str| job.pointer(p).and_then(Value::as_u64);
        match s("/status").as_str() {
            "completed" => break Ok(job),
            "failed" => break Err(anyhow!("{}", job.pointer("/error/message").and_then(Value::as_str).unwrap_or("the image engine failed"))),
            "cancelled" => break Err(anyhow!(STOPPED)),
            _ => on_event(GenEvent::Progress {
                stage: s("/progress/stage"),
                completed: n("/progress/completed"),
                total: n("/progress/total"),
                elapsed_ms: n("/progress/elapsed_ms").unwrap_or(0),
                preview: job.pointer("/preview/b64_json").and_then(Value::as_str).map(|b| format!("data:image/png;base64,{b}")),
            }),
        }
    };
    *images.job.lock().unwrap() = None;
    let job = result?;

    let b64 = job
        .pointer("/result/images/0/b64_json")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("the image engine finished without an image"))?;
    let png = base64::engine::general_purpose::STANDARD.decode(b64).context("the image engine sent an invalid image")?;
    // Trimmed to the exact size and the words written on: off the async threads (a 4K picture
    // takes a moment to decode and encode).
    let (exact, text) = (exact_size(&req), req.text.clone().filter(|t| !t.is_empty()));
    if text.is_some() {
        on_event(GenEvent::Status { message: "Writing the text…".into() });
    }
    // With Exact text, a copy without it is kept too, so changing the picture later starts from
    // clean letters-free ground and writes the text on again.
    let (png, clean) = tokio::task::spawn_blocking(move || -> anyhow::Result<(Vec<u8>, Option<Vec<u8>>)> {
        let clean = if text.is_some() { Some(crate::textart::finish(&png, exact, None)?) } else { None };
        Ok((crate::textart::finish(&png, exact, text.as_ref())?, clean))
    })
    .await
    .map_err(|e| anyhow!("{e}"))?
    .context("couldn't finish the picture")?;
    let (width, height) = png_size(&png).unwrap_or((req.width.unwrap_or(0), req.height.unwrap_or(0)));
    let elapsed = match (job.get("started").and_then(Value::as_i64), job.get("completed").and_then(Value::as_i64)) {
        (Some(a), Some(z)) if z >= a => (z - a) as u64,
        _ => started.elapsed().as_millis() as u64,
    };
    let mut meta = GalleryImage {
        id: format!("{}-{}", crate::util::now_ms(), &uuid::Uuid::new_v4().simple().to_string()[..6]),
        path: String::new(),
        prompt: req.prompt.trim().to_string(),
        negative_prompt: req.negative_prompt.unwrap_or_default().trim().to_string(),
        width,
        height,
        seed,
        steps: req.steps,
        model: b.name.to_string(),
        created_at: crate::util::now_ms(),
        elapsed_ms: elapsed,
        text: req.text.clone().filter(|t| !t.is_empty()),
        changed_from: req.from_image.clone().or_else(|| req.init_image.as_ref().map(|_| "file".to_string())),
    };
    images.save(&mut meta, &png)?;
    if let Some(clean) = clean {
        std::fs::write(images.gallery_file(&meta.id, "clean.png")?, clean)?;
    }
    Ok((meta, png))
}

/// Width and height from a PNG's header.
fn png_size(png: &[u8]) -> Option<(u32, u32)> {
    if png.len() < 24 || &png[..8] != b"\x89PNG\r\n\x1a\n" {
        return None;
    }
    Some((u32::from_be_bytes(png[16..20].try_into().ok()?), u32::from_be_bytes(png[20..24].try_into().ok()?)))
}

// ---------- the chat tool ----------

/// Words in double quotes in a prompt: text meant to appear inside the scene ("a sign that reads
/// \"OPEN\""), at least one letter long.
fn has_quoted_text(prompt: &str) -> bool {
    let p = prompt.replace(['\u{201c}', '\u{201d}'], "\"");
    p.split('"').skip(1).step_by(2).any(|inside| inside.chars().any(char::is_alphabetic)) && p.matches('"').count() >= 2
}

/// Models that write words inside the scene well, best first: ERNIE (free for any use), then
/// Qwen-Image (non-commercial).
const TEXT_MODELS: &[&str] = &["ernie-image-turbo", "qwen-image-21-turbo"];

/// Which image model an agent's picture uses, among `installed` (bundle ids):
/// 1. the one it asked for (by id or name); an error naming the downloaded ones when it isn't
///    downloaded or doesn't exist, so the agent can pick again;
/// 2. the user's choice in Settings (`default`), when downloaded;
/// 3. automatic: with words in quotes in the prompt, a model that writes them well;
/// 4. otherwise the first downloaded one in catalogue order (Z-Image, normally).
///
/// None: nothing downloaded (`generate` then says so).
fn pick_agent_model(requested: Option<&str>, prompt: &str, default: Option<&str>, installed: &[&str]) -> anyhow::Result<Option<String>> {
    let downloaded = || {
        let list: Vec<String> = installed.iter().filter_map(|id| bundle(id).ok()).map(|b| format!("`{}` ({})", b.id, b.name)).collect();
        if list.is_empty() { "none".to_string() } else { list.join(", ") }
    };
    if let Some(asked) = requested.map(str::trim).filter(|r| !r.is_empty() && !r.eq_ignore_ascii_case("auto")) {
        let Some(b) = BUNDLES.iter().find(|b| b.id.eq_ignore_ascii_case(asked) || b.name.eq_ignore_ascii_case(asked)) else {
            bail!("There's no image model `{asked}`. Downloaded: {}. Pick one of those, or leave `model` out.", downloaded());
        };
        if !installed.contains(&b.id) {
            bail!(
                "{} isn't downloaded (the user can add it on the Images page, under More image models). Downloaded: {}. \
                 Pick one of those, or leave `model` out.",
                b.name,
                downloaded()
            );
        }
        return Ok(Some(b.id.to_string()));
    }
    if let Some(d) = default.filter(|d| installed.contains(d)) {
        return Ok(Some(d.to_string()));
    }
    if has_quoted_text(prompt) {
        if let Some(t) = TEXT_MODELS.iter().find(|t| installed.contains(t)) {
            return Ok(Some(t.to_string()));
        }
    }
    Ok(BUNDLES.iter().find(|b| installed.contains(&b.id)).map(|b| b.id.to_string()))
}

/// How much an agent's change redraws, from `change_amount` (the Images page's choices).
/// Keep in step with `CHANGE_AMOUNTS` on the Images page.
fn change_strength(amount: Option<&str>) -> f32 {
    match amount.map(str::trim).map(str::to_lowercase).as_deref() {
        Some("detail") => 0.5,
        Some("big") => 0.82,
        Some("redraw") => 0.95,
        _ => DEFAULT_STRENGTH, // "small", the default
    }
}

/// The picture an agent asked to change (`change_image`), as `(from_image, init_image)`:
/// - "last": the latest picture in this chat, one the user attached or one made earlier;
/// - a gallery picture's path (from an earlier generate_image result): by its id, so its copy
///   without Exact text is used;
/// - any other PNG, JPEG or WebP file on the computer.
fn change_source(state: &AppState, conversation_id: &str, spec: &str) -> anyhow::Result<(Option<String>, Option<String>)> {
    if ["last", "latest", "attached"].iter().any(|w| spec.eq_ignore_ascii_case(w)) {
        let conv = crate::store::load_conversation(&state.conversations_dir(), conversation_id)?;
        let img = conv
            .messages
            .iter()
            .rev()
            .find_map(|m| m.images.last())
            .ok_or_else(|| anyhow!("There's no picture in this chat yet. Make one first, or ask the user to attach one."))?;
        return Ok((None, Some(crate::store::image_data_url(&state.root, conversation_id, &img.file)?)));
    }
    let path = Path::new(spec.trim_matches(['"', '\'']));
    let in_gallery = path.parent().is_some_and(|p| p == state.images.gallery_dir())
        && path.extension().is_some_and(|e| e == "png")
        && path.is_file();
    if in_gallery {
        if let Some(id) = path.file_stem().and_then(|s| s.to_str()).filter(|s| !s.ends_with(".clean")) {
            return Ok((Some(id.to_string()), None));
        }
    }
    if !path.is_file() {
        bail!("There's no picture at {spec}. Use \"last\" for the latest picture in this chat, or the path a generate_image result gave.");
    }
    let mime = match path.extension().map(|e| e.to_string_lossy().to_lowercase()).as_deref() {
        Some("png") => "image/png",
        Some("jpg" | "jpeg") => "image/jpeg",
        Some("webp") => "image/webp",
        _ => bail!("Only PNG, JPEG and WebP pictures can be changed."),
    };
    let bytes = std::fs::read(path)?;
    if bytes.len() > 40 * 1024 * 1024 {
        bail!("That picture is over 40 MB; use a smaller one.");
    }
    Ok((None, Some(format!("data:{mime};base64,{}", base64::engine::general_purpose::STANDARD.encode(bytes)))))
}

/// Where an agent's picture came from: drawn by a cloud service, or to be drawn on this computer.
/// Each carries a note for the agent about services that couldn't draw it.
enum CloudDraw {
    Drawn(GalleryImage, Vec<u8>, String),
    Local(String),
}

/// Draws an agent's picture with a cloud service (Settings › Engine › "Draw pictures with the
/// cloud service"): the chat's chosen service first, then the main one and the backups, among
/// those that can draw (`cloud::draws`) and have a key. One out of quota is left out for as long
/// as it asks and the next one tries. When none can: this computer draws it, unless the settings
/// say cloud only. Changing or enlarging a picture always happens on this computer.
async fn draw_in_cloud(state: &AppState, conversation_id: &str, req: &GenRequest, aspect: &str) -> anyhow::Result<CloudDraw> {
    let settings = state.settings.read().await.external_engine.clone();
    // Chats on a cloud service draw in the cloud too, unless the settings keep pictures here.
    let Some(ext) = state.engine.external().filter(|e| e.provider.is_some() && !settings.local_images) else {
        return Ok(CloudDraw::Local(String::new()));
    };
    let mut services: Vec<(&'static crate::cloud::Provider, String)> = vec![(ext.provider.unwrap(), ext.api_key.clone())];
    services.extend(ext.backups.iter().filter_map(|b| Some((b.provider?, b.api_key.clone()))));
    // The service this chat goes to first draws first too.
    if let Some(chosen) = crate::store::load_conversation(&state.conversations_dir(), conversation_id).ok().and_then(|c| c.service) {
        if let Some(pos) = services.iter().position(|(p, _)| p.id == chosen) {
            let s = services.remove(pos);
            services.insert(0, s);
        }
    }
    let mut why: Vec<String> = Vec::new();
    for (p, key) in services.into_iter().filter(|(p, key)| crate::cloud::draws(p) && !key.is_empty()) {
        let waits_as = format!("image:{}", p.id);
        if state.engine.is_waiting(&waits_as) {
            let note = state.engine.waiting_note(&waits_as).unwrap_or_else(|| format!("{} can't draw for now", p.name));
            why.push(note);
            continue;
        }
        let started = Instant::now();
        match cloud_picture(&state.http, p, &key, &req.prompt, aspect).await {
            Ok((model, picture)) => {
                // As PNG, with the Exact text written on, like a picture made here.
                let text = req.text.clone().filter(|t| !t.is_empty());
                let png = tokio::task::spawn_blocking(move || -> anyhow::Result<Vec<u8>> {
                    let img = image::load_from_memory(&picture).context("the picture it sent couldn't be read")?;
                    let mut out = std::io::Cursor::new(Vec::new());
                    img.write_to(&mut out, image::ImageFormat::Png)?;
                    crate::textart::finish(&out.into_inner(), None, text.as_ref())
                })
                .await
                .map_err(|e| anyhow!("{e}"))??;
                let (width, height) = png_size(&png).unwrap_or((0, 0));
                let mut meta = GalleryImage {
                    id: format!("{}-{}", crate::util::now_ms(), &uuid::Uuid::new_v4().simple().to_string()[..6]),
                    path: String::new(),
                    prompt: req.prompt.trim().to_string(),
                    negative_prompt: String::new(),
                    width,
                    height,
                    seed: 0,
                    steps: None,
                    model: format!("{model} · {}", p.name),
                    created_at: crate::util::now_ms(),
                    elapsed_ms: started.elapsed().as_millis() as u64,
                    text: req.text.clone().filter(|t| !t.is_empty()),
                    changed_from: None,
                };
                state.images.save(&mut meta, &png)?;
                let note = if why.is_empty() { String::new() } else { format!(" ({}; drawn by {} instead)", why.join("; "), p.name) };
                return Ok(CloudDraw::Drawn(meta, png, note));
            }
            Err(e) => match e.downcast::<crate::cloud::OutOfQuota>() {
                Ok(q) => {
                    state.engine.wait_for_because(&waits_as, q.wait, q.to_string());
                    why.push(q.summary());
                }
                // Refused for another reason (Gemini: Imagen only for billed accounts; a model not
                // offered): not asked for pictures again for an hour, so each picture doesn't wait on it.
                Err(e) => {
                    let reason = crate::cloud::hide_keys(&format!("{} couldn't draw it: {e:#}", p.name));
                    state.engine.wait_for_because(&waits_as, Duration::from_secs(3600), reason.clone());
                    why.push(reason);
                }
            },
        }
    }
    if settings.cloud_images_only {
        bail!(
            "No cloud service could draw this picture{}. Drawing on this computer is turned off in Settings › Engine.",
            if why.is_empty() { " (none of your services can draw: ChatGPT, Gemini and xAI can)".to_string() } else { format!(": {}", why.join("; ")) }
        );
    }
    Ok(CloudDraw::Local(if why.is_empty() {
        " (none of your cloud services can draw, so it was drawn on this computer)".to_string()
    } else {
        format!(" (drawn on this computer: {})", why.join("; "))
    }))
}

/// One picture from a cloud service (`/images/generations`) with its newest image model, as the
/// bytes it sent (PNG, JPEG or WebP). "Not now" answers come back as [`crate::cloud::OutOfQuota`].
async fn cloud_picture(http: &reqwest::Client, p: &'static crate::cloud::Provider, key: &str, prompt: &str, aspect: &str) -> anyhow::Result<(String, Vec<u8>)> {
    let (base, token) = crate::cloud::endpoint(p, key);
    let key = token.as_str();
    // Cloudflare: its own API (`/ai/run/<model>`, FLUX: a prompt and steps; square only).
    if p.id == "cloudflare" {
        let model = crate::cloud::CLOUDFLARE_IMAGE_MODEL;
        let resp = http
            .post(format!("{}/run/{model}", base.trim_end_matches("/v1")))
            .bearer_auth(key)
            .timeout(Duration::from_secs(180))
            .json(&json!({ "prompt": crate::util::truncate(prompt, 2000), "steps": 6 }))
            .send()
            .await
            .with_context(|| format!("couldn't reach {}", p.name))?;
        let v = cloud_answer(p, resp).await?;
        let picture = crate::cloud::cloudflare_image(&v).ok_or_else(|| anyhow!("{} sent no picture", p.name))?;
        return Ok((model.to_string(), picture));
    }
    let ids: Vec<String> = match http.get(format!("{base}/models")).bearer_auth(key).timeout(Duration::from_secs(15)).send().await {
        Ok(r) if r.status().is_success() => r
            .json::<Value>()
            .await
            .ok()
            .and_then(|v| v.get("data").and_then(Value::as_array).cloned())
            .unwrap_or_default()
            .iter()
            .filter_map(|m| m.get("id").and_then(Value::as_str).map(String::from))
            .collect(),
        _ => Vec::new(),
    };
    let model = crate::cloud::image_model(p, &ids);
    let resp = http
        .post(format!("{base}/images/generations"))
        .bearer_auth(key)
        .timeout(Duration::from_secs(180))
        .json(&crate::cloud::image_request(p, &model, prompt, aspect))
        .send()
        .await
        .with_context(|| format!("couldn't reach {}", p.name))?;
    let v = cloud_answer(p, resp).await?;
    let picture = crate::cloud::image_from_answer(&v).ok_or_else(|| anyhow!("{} sent no picture", p.name))?;
    Ok((model, picture))
}

/// A cloud service's answer to a picture request, read as JSON; "not now" answers (quota, free
/// allowance, overloaded) as [`crate::cloud::OutOfQuota`], other refusals as an error.
async fn cloud_answer(p: &'static crate::cloud::Provider, resp: reqwest::Response) -> anyhow::Result<Value> {
    if !resp.status().is_success() {
        let status = resp.status();
        let retry = resp.headers().get(reqwest::header::RETRY_AFTER).and_then(|v| v.to_str().ok()).map(String::from);
        let text = resp.text().await.unwrap_or_default();
        if let Some(wait) = crate::cloud::quota_wait(status.as_u16(), retry.as_deref(), &text) {
            let reason = crate::cloud::quota_reason(status.as_u16(), &text);
            return Err(anyhow::Error::new(crate::cloud::OutOfQuota { provider: p, wait, reason, message: crate::cloud::error_text(&text) }));
        }
        bail!("{} answered {status}: {}", p.name, crate::cloud::error_text(&text));
    }
    resp.json().await.context("its answer couldn't be read")
}

/// `generate_image` for chat agents: makes the picture (or changes one), shows it in the chat,
/// and tells the model where it was saved.
pub async fn tool_generate(state: &AppState, conversation_id: &str, args: &Value) -> anyhow::Result<crate::tools::ToolOutput> {
    let s = |k: &str| args.get(k).and_then(Value::as_str).map(str::to_string);
    let n = |k: &str| args.get(k).and_then(Value::as_u64).map(|v| v as u32);
    let size = s("size").map(|z| z.to_lowercase()).unwrap_or_else(|| "quick".into());
    let (bw, bh) = draw_size(s("aspect").as_deref().unwrap_or("square"), &size);
    let base = (n("width").unwrap_or(bw), n("height").unwrap_or(bh));
    let target = target_size(base, &size);
    let (from_image, init_image) = match s("change_image").as_deref().map(str::trim).filter(|c| !c.is_empty()) {
        Some(spec) => change_source(state, conversation_id, spec)?,
        None => (None, None),
    };
    let changing = from_image.is_some() || init_image.is_some();
    // A change with a bigger size asked for: make it bigger, redrawn with new detail.
    let long_side = if changing {
        match s("size").map(|z| z.to_lowercase()).as_deref() {
            Some("standard") => Some(1280),
            Some("2k") => Some(2560),
            Some("4k") => Some(3840),
            _ => None,
        }
    } else {
        None
    };
    let req = GenRequest {
        prompt: s("prompt").ok_or_else(|| anyhow!("missing argument `prompt`"))?,
        negative_prompt: s("negative_prompt"),
        width: Some(base.0),
        height: Some(base.1),
        target_width: target.map(|t| t.0),
        target_height: target.map(|t| t.1),
        steps: None,
        seed: args.get("seed").and_then(Value::as_i64),
        model: {
            let installed: Vec<&str> = BUNDLES.iter().filter(|b| state.images.bundle_installed(b)).map(|b| b.id).collect();
            let default = state.settings.read().await.agent_image_model.clone();
            pick_agent_model(s("model").as_deref(), &s("prompt").unwrap_or_default(), default.as_deref(), &installed)?
        },
        text: s("text").filter(|t| !t.trim().is_empty()).map(|text| crate::textart::TextOverlay {
            text,
            position: s("text_position").unwrap_or_default(),
            size: s("text_size").unwrap_or_default(),
            color: s("text_color").unwrap_or_default(),
            style: s("text_style").unwrap_or_default(),
        }),
        // Changing a picture: drawn at its own size; `generate` sets that.
        // Making it bigger without an amount: `generate` uses its lighter default.
        strength: match (changing, long_side, s("change_amount")) {
            (false, _, _) | (true, Some(_), None) => None,
            (true, _, amount) => Some(change_strength(amount.as_deref())),
        },
        long_side,
        from_image,
        init_image,
        ..Default::default()
    };
    // A cloud service draws it when that's turned on (a new picture; changes stay here).
    let drawn = if changing {
        CloudDraw::Local(String::new())
    } else {
        draw_in_cloud(state, conversation_id, &req, s("aspect").as_deref().unwrap_or("square")).await?
    };
    let (meta, png, note) = match drawn {
        CloudDraw::Drawn(meta, png, note) => (meta, png, note),
        CloudDraw::Local(note) => {
            // No cloud service could draw it: said now (it takes minutes here, not seconds).
            if !note.is_empty() {
                state.runs.status(conversation_id, "No cloud service could draw it, so it's being drawn on this computer (a few minutes)…");
            }
            let (meta, png) = generate(state, req, |_| {}).await?;
            (meta, png, note)
        }
    };
    // Shown with the picture: why it wasn't drawn by the service the chat uses.
    let warnings: Vec<String> = Some(note.trim().trim_start_matches('(').trim_end_matches(')').trim())
        .filter(|n| !n.is_empty())
        .map(|n| {
            let mut w = n.to_string();
            if let Some(first) = w.get(..1) {
                w.replace_range(..1, &first.to_uppercase());
            }
            crate::util::truncate(&w, 400)
        })
        .into_iter()
        .collect();
    let images = crate::store::save_images(
        &state.root,
        conversation_id,
        &[crate::store::ImageInput { mime: "image/png".into(), data: base64::engine::general_purpose::STANDARD.encode(&png) }],
    )?;
    Ok(crate::tools::ToolOutput {
        text: format!(
            "{} a {}×{} image with {} in {:.1} s (seed {}){}{note}. The user can see it in the chat. It is saved at {} \
             (pass that path as `change_image` to change it further).",
            if changing { "Changed the picture into" } else { "Generated" },
            meta.width,
            meta.height,
            meta.model,
            meta.elapsed_ms as f64 / 1000.0,
            meta.seed,
            meta.text.as_ref().map(|t| format!(", with the text \"{}\" written on it", t.text.trim())).unwrap_or_default(),
            meta.path
        ),
        images,
        warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_and_image_models_take_turns_when_both_dont_fit() {
        // The laptop that froze: an integrated GPU with a 36.2 GB share of RAM, a 29.3 GB chat model
        // and a 10 GB image model. One at a time.
        let igpu = 37043 * MIB;
        assert!(too_big_together(29 * GIB + 300 * MIB, 10 * GIB, igpu));
        // A small chat model fits next to the image model.
        assert!(!too_big_together(5 * GIB, 10 * GIB, igpu));
        // A 12 GB graphics card can't hold an 8 GB chat model and a 6 GB image model together.
        assert!(too_big_together(8 * GIB, 6 * GIB, 12 * GIB));
        // 15 December 2026: Gemma 4 26B (21.7 GB) and Z-Image small (6.2 GB) filled the 36.2 GB and
        // a picture crawled; by file size (30.9 GB with the margin) they had seemed to fit.
        assert!(too_big_together(21_700 * MIB, 6_200 * MIB, igpu));
        // A 4 GB chat model and the full Z-Image (10.4 GB) still share it.
        assert!(!too_big_together(4 * GIB, 10_400 * MIB, igpu));
    }

    #[test]
    fn request_selects_the_bundle_files_by_slot() {
        let b = bundle("z-image-turbo").unwrap();
        let req = GenRequest { prompt: " a red fox ".into(), width: Some(832), height: Some(1216), steps: Some(6), ..Default::default() };
        let body = request_body(&req, b, 42, "proj", None);
        assert_eq!(body["prompt"], "a red fox");
        assert_eq!(body["seed"], 42);
        assert_eq!(body["width"], 832);
        assert_eq!(body["sample_params"]["sample_steps"], 6);
        assert_eq!(body["model"]["recipe"], "z-image-turbo");
        assert_eq!(body["model"]["models"]["diffusion_model"], "diffusion_models/z_image_turbo-Q8_0.gguf");
        assert_eq!(body["model"]["models"]["llm"], "text_encoders/Qwen3-4B-Instruct-2507-Q8_0.gguf");
        assert_eq!(body["model"]["models"]["vae"], "vae/ae.safetensors");
        // Recipe defaults apply when the request doesn't say.
        let plain = request_body(&GenRequest { prompt: "x".into(), ..Default::default() }, b, 1, "none", None);
        assert!(plain.get("width").is_none() && plain.get("sample_params").is_none());
        assert!(plain.get("hires").is_none(), "one pass unless asked");
        assert_eq!(plain["vae_tiling_params"]["enabled"], true, "finished in tiles at every size");
    }

    #[test]
    fn making_a_picture_bigger_keeps_its_shape() {
        assert_eq!(bigger_size(512, 512, 2560).unwrap(), (2560, 2560));
        assert_eq!(bigger_size(640, 368, 3840).unwrap(), (3840, 2208));
        assert_eq!(bigger_size(768, 768, 1024).unwrap(), (1024, 1024));
        assert_eq!(bigger_size(416, 608, 1280).unwrap(), (880, 1280));
        // Not bigger, or too big: refused with the reason.
        assert!(bigger_size(1024, 1024, 768).unwrap_err().to_string().contains("already 1024×1024"));
        assert!(bigger_size(512, 512, 8192).unwrap_err().to_string().contains("longest side can be 4096"));
    }

    #[test]
    fn agents_choose_how_much_to_change() {
        assert_eq!(change_strength(Some("detail")), 0.5);
        assert_eq!(change_strength(Some(" Big ")), 0.82);
        assert_eq!(change_strength(Some("redraw")), 0.95);
        assert_eq!(change_strength(Some("small")), 0.7);
        assert_eq!(change_strength(None), 0.7);
        assert_eq!(change_strength(Some("something else")), 0.7);
    }

    #[test]
    fn a_change_keeps_the_size_up_to_one_megapixel() {
        assert_eq!(change_size(768, 768), (768, 768));
        assert_eq!(change_size(960, 544), (960, 544));
        // A 4K picture or a 12 MP photo comes back at about 1 MP, same shape.
        assert_eq!(change_size(3840, 2160), (1360, 768));
        let (w, h) = change_size(4000, 3000);
        assert!(w * h <= 1_100_000 && w % 16 == 0 && h % 16 == 0 && (w as f64 / h as f64 - 4.0 / 3.0).abs() < 0.02, "{w}×{h}");
        // Tiny pictures aren't drawn smaller than 256.
        assert_eq!(change_size(100, 100), (256, 256));
    }

    #[test]
    fn the_painted_area_goes_with_the_picture_at_its_size() {
        let picture = image::DynamicImage::ImageRgb8(image::RgbImage::from_pixel(400, 300, image::Rgb([30, 90, 200])));
        // Painted: the right half white, at the size it was shown at.
        let mut painted = image::GrayImage::new(200, 150);
        for (x, _, p) in painted.enumerate_pixels_mut() {
            p.0[0] = if x >= 100 { 255 } else { 0 };
        }
        let mask_url = png_data_url(&image::DynamicImage::ImageLuma8(painted)).unwrap();
        let s = prepare_source(&picture, Some(&mask_url), (416, 304), 0.7).unwrap();
        let init = image::load_from_memory(&decode_data_url(&s.init).unwrap()).unwrap();
        assert_eq!((init.width(), init.height()), (416, 304));
        let mask = image::load_from_memory(&decode_data_url(s.mask.as_deref().unwrap()).unwrap()).unwrap().to_luma8();
        assert_eq!(mask.dimensions(), (416, 304));
        assert!(mask.get_pixel(20, 150).0[0] < 20 && mask.get_pixel(400, 150).0[0] > 235, "left kept, right redrawn");
        assert!((s.strength - 0.7).abs() < 1e-6);
        // Nothing painted: the whole picture changes. Strength stays in range.
        let blank = png_data_url(&image::DynamicImage::ImageLuma8(image::GrayImage::new(50, 50))).unwrap();
        let s = prepare_source(&picture, Some(&blank), (400, 304), 3.0).unwrap();
        assert!(s.mask.is_none());
        assert_eq!(s.strength, 1.0);
        // Sent to sd-server as the starting picture.
        let b = bundle("z-image-turbo").unwrap();
        let body = request_body(&GenRequest { prompt: "x".into(), ..Default::default() }, b, 1, "none", Some(&s));
        assert!(body["init_image"].as_str().unwrap().starts_with("data:image/png;base64,"));
        assert_eq!(body["strength"], 1.0);
        assert!(body.get("mask_image").is_none());
    }

    #[test]
    fn progress_bars_leave_only_their_last_state_in_the_log() {
        let raw = "  |=====>          | 1/9 - 174.08s/it - ETA 23:12\x1b[K  |==========>     | 2/9 - 167.71s/it - ETA 19:56\x1b[K";
        assert_eq!(clean_log_line(raw).unwrap(), "  |==========>     | 2/9 - 167.71s/it - ETA 19:56");
        let redraw = "|##   | 40/452 - 1.18GB/s\r|#####| 452/452 - 1.71GB/s\x1b[K\r";
        assert_eq!(clean_log_line(redraw).unwrap(), "|#####| 452/452 - 1.71GB/s");
        assert_eq!(clean_log_line("\x1b[32m[I] loading tensors completed\x1b[0m").unwrap(), "[I] loading tensors completed");
        assert_eq!(clean_log_line("[I] plain line").unwrap(), "[I] plain line");
        assert!(clean_log_line("   \x1b[K").is_none());
    }

    #[test]
    fn leave_out_turns_on_guidance_for_the_fast_models() {
        let b = bundle("z-image-turbo").unwrap();
        // Filled in: guidance on, next to any steps asked for.
        let req = GenRequest { prompt: "a street".into(), negative_prompt: Some(" cars ".into()), steps: Some(6), ..Default::default() };
        let body = request_body(&req, b, 1, "none", None);
        assert_eq!(body["negative_prompt"], "cars");
        assert_eq!(body["sample_params"]["guidance"]["txt_cfg"], LEAVE_OUT_CFG);
        assert_eq!(body["sample_params"]["sample_steps"], 6);
        // Empty or blank: the model's own (fast) settings.
        for n in [None, Some("  ".to_string())] {
            let body = request_body(&GenRequest { prompt: "a street".into(), negative_prompt: n, ..Default::default() }, b, 1, "none", None);
            assert!(body.get("sample_params").is_none());
        }
    }

    #[test]
    fn qwen_gets_sizes_it_can_draw_and_room_for_exact_text() {
        let qwen = bundle("qwen-image-21-turbo").unwrap();
        let z = bundle("z-image-turbo").unwrap();
        let req = GenRequest {
            prompt: "a bakery storefront at night.".into(),
            width: Some(1280),
            height: Some(720),
            target_width: Some(3840),
            target_height: Some(2160),
            text: Some(crate::textart::TextOverlay { text: "Brutăria lui Ștefan".into(), position: "top".into(), ..Default::default() }),
            ..Default::default()
        };
        let sent = as_sent(&req, qwen);
        // Multiples of 32, a little bigger; the finished picture is trimmed back to 3840×2160.
        assert_eq!((sent.width, sent.height, sent.target_width, sent.target_height), (Some(1280), Some(736), Some(3840), Some(2176)));
        assert_eq!(exact_size(&req), Some((3840, 2160)));
        assert!(sent.prompt.starts_with("a bakery storefront at night. Leave clear, uncluttered space at the top"), "{}", sent.prompt);
        assert!(sent.prompt.contains("No text, letters, words"));
        // Z-Image takes these sizes as they are; no text, no change to the prompt.
        let plain = GenRequest { text: None, ..req.clone() };
        let z_sent = as_sent(&plain, z);
        assert_eq!((z_sent.height, z_sent.target_height, z_sent.prompt.as_str()), (Some(720), Some(2160), "a bakery storefront at night."));
        // The bundle's files add up to about 12 GB.
        assert!((12 * GIB..13 * GIB).contains(&qwen.size()), "{}", qwen.size());
    }

    /// With the real sd-server: a model file added after it started is unknown until the refresh
    /// that `generate` does before every picture (Qwen-Image downloaded while Z-Image had been used
    /// failed with "unknown model or incorrect category"). Run with
    /// `ALIENLINK_SD_SERVER=<path to sd-server> cargo test --lib files_added_later -- --ignored`.
    #[tokio::test]
    #[ignore]
    async fn files_added_later_are_found_after_a_refresh() {
        let exe = PathBuf::from(std::env::var("ALIENLINK_SD_SERVER").expect("set ALIENLINK_SD_SERVER"));
        let root = std::env::temp_dir().join(format!("alienlink-sd-{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(root.join("diffusion_models")).unwrap();
        std::fs::write(root.join("diffusion_models/first.gguf"), [0u8; 64]).unwrap();
        let port = crate::engine::free_port().unwrap();
        let mut child = tokio::process::Command::new(&exe)
            .arg("--model-dir")
            .arg(&root)
            .args(["--listen-ip", "127.0.0.1", "--listen-port", &port.to_string()])
            .current_dir(exe.parent().unwrap())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let http = reqwest::Client::new();
        let base = format!("http://127.0.0.1:{port}");
        let files = || async {
            let v: Value = http.get(format!("{base}/sdcpp/v1/model-files")).send().await.unwrap().json().await.unwrap();
            v["files"].as_array().unwrap().iter().map(|f| f["id"].as_str().unwrap().to_string()).collect::<Vec<_>>()
        };
        for _ in 0..50 {
            if http.get(format!("{base}/sdcpp/v1/capabilities")).send().await.is_ok() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
        let qwen = bundle("qwen-image-21-turbo").unwrap();
        let late = &qwen.files[0];
        std::fs::write(root.join(late.dir).join(late.file_name()), [0u8; 64]).unwrap();
        assert!(!files().await.contains(&late.model_id()), "not listed before a refresh");
        refresh_model_files(&http, &base).await;
        assert!(files().await.contains(&late.model_id()), "listed after the refresh, under the id requests use");
        let _ = child.start_kill();
        let _ = child.wait().await;
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn the_catalogue_is_consistent() {
        let mut ids: Vec<&str> = BUNDLES.iter().map(|b| b.id).collect();
        ids.sort();
        ids.dedup();
        assert_eq!(ids.len(), BUNDLES.len(), "ids are unique");
        for b in BUNDLES {
            assert!(!b.best_for.is_empty() && !b.description.is_empty() && b.size_multiple >= 16, "{}", b.id);
            assert!(b.files.iter().any(|f| f.slot == "diffusion_model") && b.files.iter().any(|f| f.slot == "llm"), "{}", b.id);
            // Every recipe that takes a VAE gets one (sd-server refuses the request otherwise).
            assert!(b.files.iter().any(|f| f.slot == "vae"), "{} has a VAE", b.id);
        }
        // The models agents send quoted words to really write them; FLUX.2 Klein doesn't.
        for id in TEXT_MODELS {
            assert!(bundle(id).unwrap().scene_text, "{id}");
        }
        assert!(!bundle("flux2-klein-4b").unwrap().scene_text);
        // No current model uses guidance, so "Leave out" turns it on for all of them (slower).
        assert!(BUNDLES.iter().all(|b| !b.guidance));
        // One file name means one file: bundles sharing a name share the same download.
        for a in BUNDLES.iter().flat_map(|b| b.files) {
            for b in BUNDLES.iter().flat_map(|b| b.files) {
                if a.dir == b.dir && a.file_name() == b.file_name() {
                    assert_eq!((a.repo, a.path, a.size_mb), (b.repo, b.path, b.size_mb), "{}", a.file_name());
                }
            }
        }
    }

    #[test]
    fn agents_get_the_model_they_ask_for_or_a_sensible_one() {
        let all = ["z-image-turbo", "ernie-image-turbo", "flux2-klein-4b", "qwen-image-21-turbo"];
        let z_only = ["z-image-turbo"];
        let pick = |asked: Option<&str>, prompt: &str, default: Option<&str>, installed: &[&str]| pick_agent_model(asked, prompt, default, installed);
        // Asked for by id or name.
        assert_eq!(pick(Some("flux2-klein-4b"), "a cat", None, &all).unwrap().as_deref(), Some("flux2-klein-4b"));
        assert_eq!(pick(Some("ERNIE Image Turbo"), "a cat", None, &all).unwrap().as_deref(), Some("ernie-image-turbo"));
        // Not downloaded, or no such model: the agent is told what it can use.
        let e = pick(Some("ernie-image-turbo"), "a cat", None, &z_only).unwrap_err().to_string();
        assert!(e.contains("isn't downloaded") && e.contains("`z-image-turbo`"), "{e}");
        assert!(pick(Some("dall-e"), "a cat", None, &all).unwrap_err().to_string().contains("no image model `dall-e`"));
        // The user's default, when downloaded; quoted words pick a model that writes them well.
        assert_eq!(pick(None, "a cat", Some("flux2-klein-4b"), &all).unwrap().as_deref(), Some("flux2-klein-4b"));
        assert_eq!(pick(Some("auto"), "a sign that reads \"OPEN\"", None, &all).unwrap().as_deref(), Some("ernie-image-turbo"));
        assert_eq!(pick(None, "a sign that reads \"OPEN\"", None, &["z-image-turbo", "qwen-image-21-turbo"]).unwrap().as_deref(), Some("qwen-image-21-turbo"));
        assert_eq!(pick(None, "a cat", Some("ernie-image-turbo"), &z_only).unwrap().as_deref(), Some("z-image-turbo"), "default not downloaded");
        assert_eq!(pick(None, "a cat", None, &all).unwrap().as_deref(), Some("z-image-turbo"));
        assert_eq!(pick(None, "a cat", None, &[]).unwrap(), None);
    }

    #[test]
    fn deleting_a_model_keeps_files_another_one_uses() {
        let ernie = bundle("ernie-image-turbo").unwrap();
        let klein = bundle("flux2-klein-4b").unwrap();
        let names = |files: Vec<&BundleFile>| files.iter().map(|f| f.file_name()).collect::<Vec<_>>();
        // FLUX.2 Klein still needs the VAE they share.
        assert_eq!(names(files_only_in(ernie, &[klein])), ["ernie-image-turbo-Q8_0.gguf", "Ministral-3-3B-Instruct-2512-Q4_K_M.gguf"]);
        assert_eq!(names(files_only_in(ernie, &[])).len(), 3, "alone, all its files go");
    }

    #[tokio::test]
    async fn delete_forever_removes_the_files_from_disk() {
        let root = std::env::temp_dir().join(format!("alienlink-imgdel-{}", uuid::Uuid::new_v4().simple()));
        let images = Images::new(root.clone());
        let klein = bundle("flux2-klein-4b").unwrap();
        let ernie = bundle("ernie-image-turbo").unwrap();
        for f in klein.files.iter().chain(ernie.files) {
            let p = images.models_dir().join(f.dir).join(f.file_name());
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(&p, [7u8; 100]).unwrap();
            std::fs::write(crate::download::checksum_record(&p), "a".repeat(64)).unwrap();
        }
        assert!(images.bundle_installed(klein) && images.bundle_installed(ernie));
        let freed = images.delete_bundle("flux2-klein-4b").await.unwrap();
        assert_eq!(freed, 2 * 100 + 2 * 64, "two files and their checksum records");
        assert!(!images.bundle_installed(klein));
        assert!(images.bundle_installed(ernie), "the shared VAE stays for ERNIE");
        let vae = images.models_dir().join("vae").join(FLUX2_VAE.file_name());
        assert!(vae.is_file());
        // Gone from the folder itself, not moved anywhere else in it.
        let left: Vec<String> = walkdir::WalkDir::new(&root).into_iter().filter_map(Result::ok).filter(|e| e.file_type().is_file()).map(|e| e.file_name().to_string_lossy().into_owned()).collect();
        assert!(!left.iter().any(|n| n.contains("flux-2-klein") || n.contains("Qwen3-4B-Q8_0")), "{left:?}");
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn spots_words_meant_for_the_scene() {
        assert!(has_quoted_text("a neon sign above the door that reads \"OPEN\""));
        assert!(has_quoted_text("a poster saying \u{201c}Grand Opening\u{201d}"));
        assert!(!has_quoted_text("a quiet beach at sunset"));
        assert!(!has_quoted_text("a \"\" empty quote and \"123\""));
    }

    #[test]
    fn big_sizes_keep_the_shape() {
        assert_eq!(target_size(base_size("wide"), "4k"), Some((3840, 2160)));
        assert_eq!(target_size(base_size("wide"), "2k"), Some((2560, 1440)));
        assert_eq!(target_size(base_size("ultrawide"), "4k"), Some((3840, 1600)));
        assert_eq!(target_size(base_size("ultrawide"), "2k"), Some((2560, 1072)));
        assert_eq!(target_size(base_size("square"), "4k"), Some((3840, 3840)));
        assert_eq!(target_size(base_size("portrait"), "2k"), Some((1744, 2560)));
        assert_eq!(target_size(base_size("landscape"), "4k"), Some((3840, 2624)));
        assert_eq!(target_size(base_size("square"), "standard"), None);
        assert_eq!(target_size(base_size("square"), "quick"), None);
        // Quick: three quarters of each side, multiples of 16; the Images page lists the same.
        assert_eq!(draw_size("square", "quick"), (768, 768));
        assert_eq!(draw_size("portrait", "quick"), (624, 912));
        assert_eq!(draw_size("landscape", "quick"), (912, 624));
        assert_eq!(draw_size("wide", "quick"), (960, 544));
        assert_eq!(draw_size("ultrawide", "quick"), (1152, 480));
        assert_eq!(draw_size("wide", "4k"), (1280, 720), "2K and 4K are drawn at the base size");
        // Draft: half of each side.
        assert_eq!(draw_size("square", "draft"), (512, 512));
        assert_eq!(draw_size("portrait", "draft"), (416, 608));
        assert_eq!(draw_size("landscape", "draft"), (608, 416));
        assert_eq!(draw_size("wide", "draft"), (640, 368));
        assert_eq!(draw_size("ultrawide", "draft"), (768, 320));
        assert_eq!(target_size(base_size("square"), "draft"), None);
        // Every base and target side is a multiple of 16, as the image models need.
        for shape in ["square", "portrait", "landscape", "wide", "ultrawide", "small"] {
            let (w, h) = base_size(shape);
            assert!(w % 16 == 0 && h % 16 == 0 && (500_000..1_200_000).contains(&(w * h)), "{shape}");
            for size in ["2k", "4k"] {
                let (tw, th) = target_size((w, h), size).unwrap();
                assert!(tw % 16 == 0 && th % 16 == 0 && tw.max(th) <= MAX_SIDE, "{shape} {size}");
            }
        }
    }

    #[test]
    fn a_4k_request_draws_small_then_adds_detail_at_full_size() {
        let b = bundle("z-image-turbo").unwrap();
        let req = GenRequest {
            prompt: "a mountain lake at dawn".into(),
            width: Some(1280),
            height: Some(720),
            target_width: Some(3840),
            target_height: Some(2160),
            ..Default::default()
        };
        assert_eq!(checked_target(&req).unwrap(), Some((3840, 2160)));
        let body = request_body(&req, b, 7, "none", None);
        assert_eq!((body["width"].as_u64(), body["height"].as_u64()), (Some(1280), Some(720)), "drawn at the model's size");
        assert_eq!(body["hires"]["enabled"], true);
        assert_eq!((body["hires"]["target_width"].as_u64(), body["hires"]["target_height"].as_u64()), (Some(3840), Some(2160)));
        assert_eq!(body["hires"]["upscaler"], "Lanczos");
        assert_eq!(body["vae_tiling_params"]["enabled"], true);

        // Too big, and "bigger" that isn't: refused, and a plain one-pass picture.
        let huge = GenRequest { target_width: Some(8192), target_height: Some(4320), ..req.clone() };
        assert!(checked_target(&huge).unwrap_err().to_string().contains("largest side can be 4096"));
        let same = GenRequest { target_width: Some(1280), target_height: Some(720), ..req };
        assert_eq!(checked_target(&same).unwrap(), None);
    }

    #[test]
    fn picks_the_mac_build() {
        let asset = |name: &str| GhAsset { name: name.into(), size: 1, browser_download_url: String::new(), digest: None };
        let release = GhRelease {
            tag_name: "master-1141-e637c7b".into(),
            assets: vec![
                asset("cudart-sd-bin-win-cu12-x64.zip"),
                asset("sd-master-e637c7b-bin-Darwin-macOS-26.7.2-arm64.zip"),
                asset("sd-master-e637c7b-bin-Linux-Ubuntu-26.04-x86_64-vulkan.zip"),
                asset("sd-master-e637c7b-bin-Linux-Ubuntu-26.04-x86_64.zip"),
                asset("sd-master-e637c7b-bin-win-cpu-x64.zip"),
                asset("sd-master-e637c7b-bin-win-cuda12-x64.zip"),
                asset("sd-master-e637c7b-bin-win-vulkan-x64.zip"),
            ],
        };
        let names = |b: &str| pick_assets(&release, b).unwrap().into_iter().map(|a| a.name).collect::<Vec<_>>();
        if cfg!(target_os = "macos") {
            assert_eq!(names("metal"), ["sd-master-e637c7b-bin-Darwin-macOS-26.7.2-arm64.zip"]);
        } else if cfg!(windows) {
            assert_eq!(names("cuda"), ["sd-master-e637c7b-bin-win-cuda12-x64.zip", "cudart-sd-bin-win-cu12-x64.zip"]);
            assert_eq!(names("vulkan"), ["sd-master-e637c7b-bin-win-vulkan-x64.zip"]);
            assert_eq!(names("cpu"), ["sd-master-e637c7b-bin-win-cpu-x64.zip"]);
        } else {
            assert_eq!(names("cpu"), ["sd-master-e637c7b-bin-Linux-Ubuntu-26.04-x86_64.zip"]);
        }
    }

    /// End to end with the real engine: set ALIENLINK_IMAGES_ROOT to a folder holding
    /// image-engine/current (an sd-server build) and image-models (the small bundle), then run
    /// `cargo test --lib real_picture -- --ignored --nocapture`.
    #[tokio::test]
    #[ignore]
    async fn generates_a_real_picture() {
        let root = PathBuf::from(std::env::var("ALIENLINK_IMAGES_ROOT").expect("set ALIENLINK_IMAGES_ROOT"));
        let state = AppState::new(root).unwrap();
        let req = GenRequest {
            prompt: "a red fox sitting in fresh snow, photo".into(),
            width: Some(512),
            height: Some(512),
            steps: Some(4),
            model: Some("z-image-turbo-small".into()),
            ..Default::default()
        };
        let result = generate(&state, req, |e| println!("{e:?}")).await;
        if result.is_err() {
            println!("--- sd-server log ---\n{}", state.images.log_tail(30));
        }
        let (meta, png) = result.unwrap();
        println!("{meta:?}");
        assert_eq!(png_size(&png), Some((512, 512)));
        assert!(Path::new(&meta.path).is_file());
        assert_eq!(state.images.gallery().first().map(|g| g.id.clone()), Some(meta.id.clone()));
        state.images.stop();
    }

    #[test]
    fn reads_the_macos_version_a_build_needs() {
        assert_eq!(asset_macos_major("sd-master-e637c7b-bin-Darwin-macOS-26.7.2-arm64.zip"), Some(26));
        assert_eq!(asset_macos_major("sd-master-ead6bf5-bin-Darwin-macOS-15.7.1-arm64.zip"), Some(15));
        assert_eq!(asset_macos_major("sd-master-e637c7b-bin-win-cuda12-x64.zip"), None);
    }

    #[test]
    fn reads_png_size() {
        let mut png = b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR".to_vec();
        png.extend(832u32.to_be_bytes());
        png.extend(1216u32.to_be_bytes());
        assert_eq!(png_size(&png), Some((832, 1216)));
        assert_eq!(png_size(b"not a png"), None);
    }
}
