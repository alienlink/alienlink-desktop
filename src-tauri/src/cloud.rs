//! Cloud AI services chats can go to instead of a model on this computer (Settings › Engine):
//! ChatGPT (OpenAI), Gemini, Claude, OpenRouter, Mistral, Groq, xAI, DeepSeek and Cloudflare.
//!
//! All but Claude take the OpenAI-style requests AlienLink already sends to llama-server, minus
//! the settings only llama.cpp knows. Claude goes through Anthropic's own Messages API: requests
//! are translated here, and its streamed answer is read back in `agent::stream_anthropic`.
//! API keys live in the operating system's credential store, never in the settings file.

use anyhow::Context as _;
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;

/// A cloud AI service.
#[derive(Debug, PartialEq)]
pub struct Provider {
    pub id: &'static str,
    pub name: &'static str,
    /// Requests go to `{api_base}/chat/completions` (Claude: `/messages`); models are listed at
    /// `{api_base}/models`.
    pub api_base: &'static str,
    /// Anthropic's Messages API instead of the OpenAI-style one.
    pub anthropic: bool,
    /// Where to create an API key.
    pub keys_url: &'static str,
    /// The model used when none is chosen; None: the user picks one from the list.
    pub default_model: Option<&'static str>,
    /// Context assumed when the service doesn't say (tokens).
    pub ctx: u32,
}

pub const PROVIDERS: &[Provider] = &[
    Provider {
        id: "openai",
        name: "ChatGPT (OpenAI)",
        api_base: "https://api.openai.com/v1",
        anthropic: false,
        keys_url: "https://platform.openai.com/api-keys",
        default_model: None,
        ctx: 128_000,
    },
    Provider {
        id: "anthropic",
        name: "Claude (Anthropic)",
        api_base: "https://api.anthropic.com/v1",
        anthropic: true,
        keys_url: "https://platform.claude.com/settings/keys",
        default_model: Some("claude-opus-5-5"),
        ctx: 200_000,
    },
    Provider {
        id: "gemini",
        name: "Google Gemini",
        api_base: "https://generativelanguage.googleapis.com/v1beta/openai",
        anthropic: false,
        keys_url: "https://aistudio.google.com/apikey",
        default_model: None,
        ctx: 128_000,
    },
    Provider {
        id: "openrouter",
        name: "OpenRouter",
        api_base: "https://openrouter.ai/api/v1",
        anthropic: false,
        keys_url: "https://openrouter.ai/keys",
        // OpenRouter's router: it picks a model for each request.
        default_model: Some("openrouter/auto"),
        ctx: 128_000,
    },
    Provider {
        id: "mistral",
        name: "Mistral",
        api_base: "https://api.mistral.ai/v1",
        anthropic: false,
        keys_url: "https://console.mistral.ai/api-keys",
        // Mistral's alias for its newest large model.
        default_model: Some("mistral-large-latest"),
        ctx: 128_000,
    },
    Provider {
        id: "groq",
        name: "Groq",
        api_base: "https://api.groq.com/openai/v1",
        anthropic: false,
        keys_url: "https://console.groq.com/keys",
        default_model: None,
        ctx: 128_000,
    },
    Provider {
        id: "xai",
        name: "xAI Grok",
        api_base: "https://api.x.ai/v1",
        anthropic: false,
        keys_url: "https://console.x.ai",
        default_model: None,
        ctx: 128_000,
    },
    Provider {
        id: "deepseek",
        name: "DeepSeek",
        api_base: "https://api.deepseek.com/v1",
        anthropic: false,
        keys_url: "https://platform.deepseek.com/api_keys",
        // DeepSeek's alias for its current chat model.
        default_model: Some("deepseek-chat"),
        ctx: 64_000,
    },
    Provider {
        id: "cloudflare",
        name: "Cloudflare Workers AI",
        // The account's own address: the account ID is saved with the token ("ID:token", see
        // `endpoint`). Free: 10,000 "neurons" a day, pictures (FLUX) included.
        api_base: "https://api.cloudflare.com/client/v4/accounts/{account}/ai/v1",
        anthropic: false,
        keys_url: "https://dash.cloudflare.com/profile/api-tokens",
        default_model: Some("@cf/meta/llama-3.3-70b-instruct-fp8-fast"),
        ctx: 24_000,
    },
];

pub fn provider(id: &str) -> Option<&'static Provider> {
    PROVIDERS.iter().find(|p| p.id == id)
}

/// Whether a service's address includes the user's account ID (Cloudflare), saved with the key.
pub fn needs_account(p: &Provider) -> bool {
    p.api_base.contains("{account}")
}

/// A service's API address and the token requests carry, from its saved key. Cloudflare's is
/// saved as "account ID:token" (its address includes the account); the others are the key itself.
pub fn endpoint(p: &Provider, key: &str) -> (String, String) {
    if !needs_account(p) {
        return (p.api_base.to_string(), key.trim().to_string());
    }
    let (account, token) = key.trim().split_once(':').unwrap_or(("", key.trim()));
    (p.api_base.replace("{account}", account.trim()), token.trim().to_string())
}

/// Where a service lists its chat models. Cloudflare has no `/models`: its model search, for text
/// generation models.
pub fn models_url(p: &Provider, base: &str) -> String {
    match p.id {
        "anthropic" => format!("{base}/models?limit=1000"),
        "cloudflare" => format!("{}/models/search?task=Text%20Generation&per_page=500", base.trim_end_matches("/v1")),
        _ => format!("{base}/models"),
    }
}

/// Programs on this computer that can be backups: no key, no quota. (id, name, usual address)
pub const LOCAL_PROGRAMS: &[(&str, &str, &str)] = &[
    ("ollama", "Ollama", "http://127.0.0.1:11434"),
    ("lmstudio", "LM Studio", "http://127.0.0.1:1234"),
    ("local", "Program on this computer", ""),
];

/// Context assumed for a program on this computer used as a backup (Ollama and LM Studio hold
/// what they were set to; this is a common setting).
pub const LOCAL_PROGRAM_CTX: u32 = 32_768;

// ---------- pictures ----------

/// Whether a service can draw pictures through its API: ChatGPT (gpt-image), Gemini (Imagen,
/// through its OpenAI-compatible endpoint, billed accounts only) and xAI (Grok's image model) at
/// `/images/generations`; Cloudflare (FLUX, free daily allowance) at its own `/ai/run/<model>`.
/// Claude, Groq, DeepSeek, Mistral and OpenRouter can't.
pub fn draws(p: &Provider) -> bool {
    matches!(p.id, "openai" | "gemini" | "xai" | "cloudflare")
}

/// Cloudflare's picture model: FLUX.1 schnell (fast, about 1024 × 1024, square only).
pub const CLOUDFLARE_IMAGE_MODEL: &str = "@cf/black-forest-labs/flux-1-schnell";

/// The picture in Cloudflare's answer (`result.image`, base64 JPEG).
pub fn cloudflare_image(v: &Value) -> Option<Vec<u8>> {
    use base64::Engine as _;
    let b64 = v.pointer("/result/image")?.as_str()?;
    base64::engine::general_purpose::STANDARD.decode(b64.trim()).ok()
}

/// The image model to draw with, from the service's model list (all models, not only chat
/// ones): the newest gpt-image, Imagen or Grok image model; the service's usual one when the
/// list has none.
pub fn image_model(p: &Provider, ids: &[String]) -> String {
    let (family, usual): (&[&str], &str) = match p.id {
        "openai" => (&["gpt-image-"], "gpt-image-1"),
        "gemini" => (&["imagen-"], "imagen-4.0-generate-001"),
        "xai" => (&["grok-2-image", "grok-image", "grok-imagine"], "grok-2-image"),
        "cloudflare" => return CLOUDFLARE_IMAGE_MODEL.to_string(),
        _ => (&[], ""),
    };
    static NUM: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| regex::Regex::new(r"\d+(?:\.\d+)?").unwrap());
    let version = |id: &str| -> i64 { NUM.find(id).and_then(|m| m.as_str().parse::<f64>().ok()).map_or(0, |v| (v * 100.0) as i64) };
    ids.iter()
        .map(|id| id.strip_prefix("models/").unwrap_or(id))
        .filter(|id| family.iter().any(|f| id.starts_with(f)))
        // Imagen's "ultra" costs several times more; "fast" is fine.
        .filter(|id| !id.contains("ultra") && !id.contains("preview") && !id.contains("exp"))
        .max_by_key(|id| (version(id), std::cmp::Reverse(id.len())))
        .map_or_else(|| usual.to_string(), str::to_string)
}

/// A picture request (`/images/generations`): one picture, as base64. ChatGPT takes a size by
/// shape; Imagen and Grok choose their own (about square).
pub fn image_request(p: &Provider, model: &str, prompt: &str, aspect: &str) -> Value {
    let mut body = json!({ "model": model, "prompt": prompt, "n": 1 });
    if p.id == "openai" {
        body["size"] = json!(match aspect {
            "portrait" => "1024x1536",
            "landscape" | "wide" | "ultrawide" => "1536x1024",
            _ => "1024x1024",
        });
    } else {
        body["response_format"] = json!("b64_json");
    }
    body
}

/// The picture in a `/images/generations` answer (`data[0].b64_json`).
pub fn image_from_answer(v: &Value) -> Option<Vec<u8>> {
    use base64::Engine as _;
    let b64 = v.pointer("/data/0/b64_json")?.as_str()?;
    base64::engine::general_purpose::STANDARD.decode(b64.trim()).ok()
}

// ---------- API keys ----------

const KEYRING_SERVICE: &str = "net.alienlink.desktop";

fn key_entry(provider: &str) -> anyhow::Result<keyring::Entry> {
    keyring::Entry::new(KEYRING_SERVICE, &format!("api-key:{provider}")).context("couldn't open the credential store")
}

/// Keeps a service's API key in Windows Credential Manager / the macOS Keychain.
pub fn save_key(provider: &str, key: &str) -> anyhow::Result<()> {
    let key = key.trim();
    anyhow::ensure!(!key.is_empty(), "the API key is empty");
    key_entry(provider)?.set_password(key).context("couldn't save the API key in the credential store")
}

/// The saved API key for a service, if any.
pub fn load_key(provider: &str) -> Option<String> {
    key_entry(provider).ok()?.get_password().ok().filter(|k| !k.trim().is_empty())
}

/// Removes a service's saved API key (no error when there is none).
pub fn delete_key(provider: &str) -> anyhow::Result<()> {
    match key_entry(provider)?.delete_credential() {
        Ok(()) | Err(keyring::Error::NoEntry) => Ok(()),
        Err(e) => Err(anyhow::anyhow!("couldn't remove the API key: {e}")),
    }
}

// ---------- model lists ----------

/// Model ids from a service's `/models` answer, as requests name them (Gemini lists
/// "models/gemini-…"; requests take the name without "models/"), sorted, without models that
/// can't chat (embeddings, speech, images, moderation).
pub fn chat_model_ids(v: &Value) -> Vec<String> {
    // Cloudflare's model search: `result`, where `id` is a number-like code and `name` the model.
    let cloudflare = v.get("result").is_some_and(Value::is_array);
    let mut ids: Vec<String> = v
        .get("data")
        .or_else(|| v.get("models"))
        .or_else(|| v.get("result"))
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|m| if cloudflare { m.get("name") } else { m.get("id").or_else(|| m.get("name")) }?.as_str())
        .map(|id| id.strip_prefix("models/").unwrap_or(id).to_string())
        .filter(|id| {
            let l = id.to_lowercase();
            !["embed", "tts", "whisper", "transcribe", "audio", "realtime", "dall-e", "image", "moderation", "davinci", "babbage", "aqa"]
                .iter()
                .any(|w| l.contains(w))
        })
        .collect();
    ids.sort();
    ids.dedup();
    ids
}

/// A model to use when none is chosen, from a service's list: its default (Claude), OpenRouter's
/// automatic router, or the newest full-size model of the service's own family (the highest
/// version number; plain names before dated snapshots and previews; no mini/nano/lite, audio,
/// search or coding-only variants). Gemini prefers Flash, which has the most generous free tier.
/// None when nothing in the list fits.
pub fn auto_model(provider: &Provider, ids: &[String]) -> Option<String> {
    if let Some(d) = provider.default_model {
        return Some(d.to_string());
    }
    let family: &[&str] = match provider.id {
        "openai" => &["gpt-"],
        "gemini" => &["gemini-"],
        "xai" => &["grok-"],
        "groq" => &["llama-", "openai/gpt-oss", "qwen", "moonshotai/"],
        _ => &[],
    };
    // "-mini", not "mini": "gemini" has those letters too.
    let skip = ["-mini", "-nano", "-lite", "audio", "realtime", "search", "transcribe", "tts", "image", "codex", "guard", "embed", "instruct"];
    let version = |id: &str| -> f64 {
        static NUM: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| regex::Regex::new(r"\d+(?:\.\d+)?").unwrap());
        NUM.find(id).and_then(|m| m.as_str().parse().ok()).unwrap_or(0.0)
    };
    ids.iter()
        .filter(|id| family.iter().any(|f| id.starts_with(f)))
        .filter(|id| !skip.iter().any(|s| id.contains(s)))
        .max_by(|a, b| {
            let key = |id: &str| {
                (
                    provider.id != "gemini" || id.contains("flash"),
                    (version(id) * 100.0) as i64,
                    !id.contains("preview") && !id.contains("exp"),
                    // A plain alias ("gpt-x") before a dated snapshot ("gpt-x-2026-05-01").
                    std::cmp::Reverse(id.len()),
                )
            };
            key(a).cmp(&key(b))
        })
        .cloned()
}

/// The context window Anthropic's `/models` reports for `model` (`max_input_tokens`).
pub fn anthropic_context(v: &Value, model: &str) -> Option<u32> {
    v.get("data")?
        .as_array()?
        .iter()
        .find(|m| m.get("id").and_then(Value::as_str) == Some(model))?
        .get("max_input_tokens")?
        .as_u64()
        .map(|n| n.min(u64::from(u32::MAX)) as u32)
}

/// Whether text is an API key rather than a model name (pasted into the wrong box): a known key
/// prefix (OpenAI `sk-`, Anthropic `sk-ant-`, Google `AIza`, Groq `gsk_`, xAI `xai-`) with a long
/// random tail, or a long string with none of the dots, slashes or colons model names have.
pub fn looks_like_key(s: &str) -> bool {
    let s = s.trim();
    let prefixed = ["sk-", "sk_", "AIza", "gsk_", "xai-", "pplx-"].iter().any(|p| s.starts_with(p)) && s.len() >= 24;
    let random = s.len() >= 40 && !s.contains(['.', '/', ':', ' ']);
    prefixed || random
}

/// Clears any Model box (the main service's or a backup's) holding an API key instead of a model
/// name, so it's never saved in the settings file or sent as a model name. Returns whether one did.
pub fn clear_keys_from_models(s: &mut crate::settings::Settings) -> bool {
    let e = &mut s.external_engine;
    let mut cleared = false;
    for model in std::iter::once(&mut e.model).chain(e.backups.iter_mut().map(|b| &mut b.model)) {
        if looks_like_key(model) {
            model.clear();
            cleared = true;
        }
    }
    cleared
}

/// Text with anything that looks like an API key replaced by its first few characters, so a key
/// never shows in an error, a chat or a log.
pub fn hide_keys(text: &str) -> String {
    static KEY: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
        regex::Regex::new(r"(sk-ant-|sk-proj-|sk-|AIza|gsk_|xai-|pplx-)[A-Za-z0-9_\-]{12,}").unwrap()
    });
    KEY.replace_all(text, "${1}…(hidden)").into_owned()
}

/// A service's error answer as one readable sentence: its message (OpenAI-style
/// `{error: {message}}`, Gemini's list of those, or a plain `message`), else the text itself,
/// shortened.
pub fn error_text(body: &str) -> String {
    let message = serde_json::from_str::<Value>(body).ok().and_then(|v| {
        ["/error/message", "/0/error/message", "/errors/0/message", "/message", "/error"]
            .iter()
            .find_map(|p| v.pointer(p).and_then(Value::as_str).map(str::to_string))
    });
    hide_keys(&crate::util::truncate(message.as_deref().unwrap_or(body).trim(), 400))
}

// ---------- running out of quota ----------

/// A cloud service turned a request away for a reason another service can take over: its quota
/// or free tier is used up, it's rate-limiting, or it's overloaded. The agent loop moves on to
/// the next backup service (`agent::stream_with_backups`) and leaves this one out until `wait`.
#[derive(Debug)]
pub struct OutOfQuota {
    pub provider: &'static Provider,
    pub wait: std::time::Duration,
    /// Why, in a few words ("is out of quota", "is limiting requests", "is overloaded").
    pub reason: &'static str,
    /// What the service said, for when there's no backup left.
    pub message: String,
}

impl OutOfQuota {
    /// "Google Gemini is limiting requests (tried again in 1 min)".
    pub fn summary(&self) -> String {
        format!("{} {} (tried again in {})", self.provider.name, self.reason, short_duration(self.wait))
    }
}

impl std::fmt::Display for OutOfQuota {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.summary(), self.message)
    }
}

/// "45 s", "2 min", "1 h".
fn short_duration(d: std::time::Duration) -> String {
    let s = d.as_secs();
    if s < 90 {
        format!("{s} s")
    } else if s < 5400 {
        format!("{} min", (s + 30) / 60)
    } else {
        format!("{} h", (s + 1800) / 3600)
    }
}

/// Why a "not now" answer came (see `quota_wait`), in a few words for the chat.
pub fn quota_reason(status: u16, body: &str) -> &'static str {
    let l = body.to_lowercase();
    let billing = ["insufficient_quota", "exceeded your current quota", "credit balance", "billing", "payment required", "quota exceeded", "out of credits", "insufficient credits", "insufficient balance", "resource_exhausted"]
        .iter()
        .any(|w| l.contains(w));
    if l.contains("daily free allocation") {
        return "hit its free-tier limit";
    }
    match status {
        402 => "is out of credit",
        529 | 503 => "is overloaded",
        _ if billing && (l.contains("per minute") || l.contains("per day") || l.contains("rate")) => "hit its free-tier limit",
        _ if billing => "is out of quota",
        _ => "is limiting requests",
    }
}

impl std::error::Error for OutOfQuota {}

/// How long to leave a service out after an error answer, when the error means "not now" rather
/// than "this request is wrong": None for every other error.
/// - out of quota, credit or billing (OpenAI's `insufficient_quota`, Anthropic's "credit balance
///   is too low", 402 Payment Required, a 403 about quota or billing): an hour, unless the
///   service says when to come back;
/// - rate-limited (429, Gemini's `RESOURCE_EXHAUSTED`): as `Retry-After` says, else a minute;
/// - overloaded or briefly unavailable (529, 503): as `Retry-After` says, else 30 seconds.
pub fn quota_wait(status: u16, retry_after: Option<&str>, body: &str) -> Option<std::time::Duration> {
    use std::time::Duration;
    let l = body.to_lowercase();
    // The header, or Gemini's `"retryDelay": "36s"` in the answer.
    static DELAY: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| regex::Regex::new(r#""retrydelay"\s*:\s*"(\d+)(?:\.\d+)?s""#).unwrap());
    let said = retry_after
        .and_then(|r| r.trim().parse::<u64>().ok())
        .or_else(|| DELAY.captures(&l).and_then(|c| c[1].parse().ok()))
        .map(|s| Duration::from_secs(s.clamp(1, 24 * 3600)));
    let billing = ["insufficient_quota", "exceeded your current quota", "credit balance", "billing", "payment required", "quota exceeded", "out of credits", "insufficient credits", "insufficient balance"]
        .iter()
        .any(|w| l.contains(w));
    // Cloudflare's daily free allowance ("You have used up your daily free allocation of 10,000
    // neurons", 429 code 3036): back at midnight UTC, when it resets.
    if l.contains("daily free allocation") {
        return Some(said.unwrap_or_else(until_utc_midnight));
    }
    // A limit per minute (free tiers): back in about a minute, not an hour.
    if l.contains("per minute") && matches!(status, 429 | 400 | 403) {
        return Some(said.unwrap_or(Duration::from_secs(60)));
    }
    match status {
        402 => Some(said.unwrap_or(Duration::from_secs(3600))),
        429 if billing => Some(said.unwrap_or(Duration::from_secs(3600))),
        429 => Some(said.unwrap_or(Duration::from_secs(60))),
        529 | 503 => Some(said.unwrap_or(Duration::from_secs(30))),
        400 | 403 if billing || l.contains("resource_exhausted") => Some(said.unwrap_or(Duration::from_secs(3600))),
        _ => None,
    }
}

/// Time left until 00:00 UTC (at least a minute), when daily free allowances reset.
fn until_utc_midnight() -> std::time::Duration {
    let now = chrono::Utc::now();
    let midnight = (now.date_naive() + chrono::Days::new(1)).and_hms_opt(0, 0, 0).unwrap().and_utc();
    std::time::Duration::from_secs((midnight - now).num_seconds().max(60) as u64)
}

// ---------- OpenAI-style services ----------

/// Request fields the OpenAI-style cloud services take. The rest of what AlienLink sends
/// llama-server (top-k, min-p, repeat penalty, chat-template switches, a thinking budget) is
/// llama.cpp's own, and some services refuse a request with a field they don't know.
const OPENAI_FIELDS: &[&str] = &["model", "messages", "stream", "stream_options", "temperature", "top_p", "tools", "tool_choice", "max_tokens"];

/// Message fields every OpenAI-style service takes.
const MESSAGE_FIELDS: &[&str] = &["role", "content", "tool_calls", "tool_call_id"];

/// A request for an OpenAI-style cloud service, from the one AlienLink builds for llama-server.
pub fn openai_body(body: &Value, provider: &Provider) -> Value {
    let mut out = Map::new();
    for key in OPENAI_FIELDS {
        if let Some(v) = body.get(*key) {
            out.insert((*key).to_string(), v.clone());
        }
    }
    if let Some(Value::Array(messages)) = out.get_mut("messages") {
        for m in messages.iter_mut() {
            if let Value::Object(o) = m {
                o.retain(|k, _| MESSAGE_FIELDS.contains(&k.as_str()));
            }
            thought_signatures(m, provider);
        }
    }
    // Cloudflare's models stop after a few hundred tokens unless told otherwise.
    if provider.id == "cloudflare" && !out.contains_key("max_tokens") {
        out.insert("max_tokens".into(), json!(4096));
    }
    // OpenAI's newer models take only `max_completion_tokens`.
    if provider.id == "openai" {
        if let Some(n) = out.remove("max_tokens") {
            out.insert("max_completion_tokens".into(), n);
        }
    }
    // The chat's thinking setting (Off / Low / Medium / High), which llama.cpp gets as
    // chat-template switches, as `reasoning_effort` for the services that take it: without it
    // their models think as much as they like on every step. "Off" is Gemini's "none" and OpenAI's
    // "minimal". A model that refuses the field gets the request again without it.
    if let Some(effort) = reasoning_effort(body, provider) {
        out.insert("reasoning_effort".into(), json!(effort));
    }
    Value::Object(out)
}

/// Google's stand-in signature for tool calls Gemini didn't make (another service's, earlier in
/// the chat): accepted in place of a real one ("thought signatures" in Google's docs).
pub const GEMINI_NO_SIGNATURE: &str = "skip_thought_signature_validator";

/// An assistant message's tool calls with Gemini's thought signatures (`extra_content.google`):
/// for Gemini, its own kept as they came, and the stand-in on the first call of a step that has
/// none (Gemini 3 refuses a request whose step lacks one: "Function call is missing a
/// thought_signature"); for every other service, none.
fn thought_signatures(message: &mut Value, provider: &Provider) {
    let Some(calls) = message.get_mut("tool_calls").and_then(Value::as_array_mut) else { return };
    if provider.id != "gemini" {
        for c in calls.iter_mut() {
            if let Some(o) = c.as_object_mut() {
                o.remove("extra_content");
            }
        }
        return;
    }
    let signed = calls.iter().any(|c| c.pointer("/extra_content/google/thought_signature").is_some());
    if let (false, Some(first)) = (signed, calls.first_mut()) {
        first["extra_content"] = json!({ "google": { "thought_signature": GEMINI_NO_SIGNATURE } });
    }
}

/// `reasoning_effort` for OpenAI and Gemini from the chat's thinking setting; None when the
/// setting is the model's own default, or the service doesn't take it.
fn reasoning_effort(body: &Value, provider: &Provider) -> Option<&'static str> {
    if !matches!(provider.id, "openai" | "gemini") {
        return None;
    }
    // Gemini 3 thinks at its highest level unless told otherwise: a Flash step took 85-99 s on
    // 15 December 2026. Default here means low; Medium and High are a click away.
    let Some(kwargs) = body.get("chat_template_kwargs") else {
        return (provider.id == "gemini").then_some("low");
    };
    if kwargs.get("enable_thinking").and_then(Value::as_bool) == Some(false) {
        return Some(if provider.id == "gemini" { "none" } else { "minimal" });
    }
    match kwargs.get("reasoning_effort").and_then(Value::as_str)? {
        "low" => Some("low"),
        "medium" => Some("medium"),
        "high" => Some("high"),
        _ => None,
    }
}

/// A 400 saying a message's content must be plain text (Groq for a model that can't see pictures:
/// "messages[6].content must be a string"): every message with parts (text and pictures) becomes
/// its text, each picture a short note. Returns whether anything changed, so the request is sent
/// again once.
pub fn flatten_if_text_only(body: &mut Value, error: &Value) -> bool {
    let text = error.to_string().to_lowercase();
    if !(text.contains("must be a string") || text.contains("image input") || text.contains("does not support image")) {
        return false;
    }
    let mut changed = false;
    for m in body.get_mut("messages").and_then(Value::as_array_mut).into_iter().flatten() {
        let Some(parts) = m.get("content").and_then(Value::as_array) else { continue };
        let pictures = parts.iter().filter(|p| p["type"] == "image_url").count();
        let mut text: Vec<String> = parts.iter().filter_map(|p| p["text"].as_str().map(str::to_string)).collect();
        if pictures > 0 {
            text.push(format!(
                "[{pictures} picture{} not shown: this model can't see pictures]",
                if pictures == 1 { "" } else { "s" }
            ));
        }
        m["content"] = json!(text.join("\n\n"));
        changed = true;
    }
    changed
}

/// A 400 that names a field the model doesn't take ("Unsupported parameter: 'temperature'"),
/// handled by sending the request again without it: fields like `temperature` or `top_p` are
/// refused by some models (reasoning models) and taken by others. Returns whether a field was
/// removed. Only optional fields are ever removed.
pub fn drop_rejected_field(body: &mut Value, error: &Value) -> bool {
    let error = match error {
        Value::Array(a) => a.first().unwrap_or(&Value::Null),
        e => e,
    };
    let err = error.get("error").unwrap_or(error);
    let mut named: Vec<String> = Vec::new();
    if let Some(p) = err.get("param").and_then(Value::as_str) {
        named.push(p.to_string());
    }
    let message = err.get("message").and_then(Value::as_str).unwrap_or_default();
    for field in ["temperature", "top_p", "stream_options", "max_tokens", "max_completion_tokens", "tool_choice", "reasoning_effort"] {
        let quoted = [format!("'{field}'"), format!("\"{field}\""), format!("`{field}`"), format!(": {field}")];
        if quoted.iter().any(|q| message.contains(q.as_str())) {
            named.push(field.to_string());
        }
    }
    let Some(o) = body.as_object_mut() else { return false };
    let removable = ["temperature", "top_p", "stream_options", "max_tokens", "max_completion_tokens", "tool_choice", "reasoning_effort"];
    named.iter().any(|n| removable.contains(&n.as_str()) && o.remove(n.as_str()).is_some())
}

// ---------- Claude (Anthropic Messages API) ----------

pub const ANTHROPIC_VERSION: &str = "2023-06-01";
/// Lets requests set `thinking.block_binding` (see `anthropic_body`).
const BETA_THINKING_BINDING: &str = "thinking-binding-controls-2026-08-01";
/// Server-side refusal fallbacks (`fallbacks: "default"`).
const BETA_FALLBACK: &str = "server-side-fallback-2026-07-01";

/// Whether a Claude model takes adaptive thinking (`thinking: {type: "adaptive"}`) and
/// `output_config.effort`: Claude 4.6 and later. Older models (Haiku 4.5, Sonnet 4.5, Opus 4.5
/// and earlier, Claude 3) are sent neither.
pub fn adaptive_thinking(model: &str) -> bool {
    let m = model.to_lowercase();
    let old = m.starts_with("claude-3")
        || ["-4-0", "-4-1", "-4-5", "-4-2", "claude-opus-4-2", "claude-sonnet-4-2"].iter().any(|v| m.contains(v))
        || m == "claude-opus-4"
        || m == "claude-sonnet-4";
    !old
}

/// Models whose requests carry server-side refusal fallbacks by default: when Claude declines,
/// Anthropic re-runs the request on its recommended fallback model instead of returning the
/// refusal.
fn server_fallbacks(model: &str) -> bool {
    let m = model.to_lowercase();
    ["claude-opus-5-5", "claude-opus-5", "claude-fable-5-1", "claude-fable-5-2", "claude-sonnet-5-5"]
        .iter()
        .any(|id| m == *id)
}

/// Upper bound on a reply's length; streaming makes this safe (Claude's models take up to 128K).
const ANTHROPIC_MAX_TOKENS: u64 = 64_000;

/// A Claude request (Messages API) from the OpenAI-style one AlienLink builds, with the
/// `anthropic-beta` values it needs:
/// - system messages become the top-level `system`; tool results go back as `tool_result`
///   blocks in a user message, consecutive ones together; pictures as base64 `image` blocks;
/// - an assistant turn Claude wrote is sent back exactly as it came (`_raw`, saved with the
///   message), so its thinking blocks stay valid; others are rebuilt from text and tool calls;
/// - adaptive thinking, shown summarized in the chat's reasoning panel, with
///   `prefix_mismatch_behavior: "drop_block"`: AlienLink shortens old history to fit the context
///   and adds one-off notes, which would otherwise make earlier thinking blocks fail Anthropic's
///   history check; with drop_block those blocks are skipped instead of failing the request;
/// - effort from the chat's thinking setting; no temperature or top-p (current models refuse
///   them); automatic prompt caching; server-side refusal fallbacks where offered.
pub fn anthropic_body(body: &Value) -> (Value, Vec<&'static str>) {
    let model = body.get("model").and_then(Value::as_str).unwrap_or_default().to_string();
    let mut system: Vec<String> = Vec::new();
    let mut messages: Vec<Value> = Vec::new();
    // Tool calls an assistant turn made, so results can be matched to them.
    let mut open_calls: Vec<String> = Vec::new();
    for m in body.get("messages").and_then(Value::as_array).into_iter().flatten() {
        match m.get("role").and_then(Value::as_str).unwrap_or_default() {
            "system" => system.push(text_of(m.get("content"))),
            "assistant" => {
                let content = match m.get("_raw").filter(|r| r.as_array().is_some_and(|a| !a.is_empty())) {
                    Some(raw) => replay_blocks(raw),
                    None => assistant_blocks(m),
                };
                open_calls = content
                    .iter()
                    .filter(|b| b.get("type").and_then(Value::as_str) == Some("tool_use"))
                    .filter_map(|b| b.get("id").and_then(Value::as_str).map(String::from))
                    .collect();
                if !content.is_empty() {
                    messages.push(json!({ "role": "assistant", "content": content }));
                }
            }
            "tool" => {
                let id = m.get("tool_call_id").and_then(Value::as_str).unwrap_or_default().to_string();
                // A result whose call isn't in the turn before it (shortened away) can't be sent.
                if !open_calls.contains(&id) {
                    continue;
                }
                let result = json!({ "type": "tool_result", "tool_use_id": id, "content": text_of(m.get("content")) });
                match messages.last_mut() {
                    Some(last) if last["role"] == "user" && is_tool_results(last) => {
                        last["content"].as_array_mut().unwrap().push(result);
                    }
                    _ => messages.push(json!({ "role": "user", "content": [result] })),
                }
            }
            _ => {
                let content = user_blocks(m.get("content"));
                if !content.is_empty() {
                    messages.push(json!({ "role": "user", "content": content }));
                }
            }
        }
    }
    // The first message must be the user's.
    if messages.first().is_some_and(|m| m["role"] != "user") {
        messages.insert(0, json!({ "role": "user", "content": "(The conversation continues.)" }));
    }
    let max_tokens = body
        .get("max_completion_tokens")
        .or_else(|| body.get("max_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(16_000)
        .clamp(1, ANTHROPIC_MAX_TOKENS);
    let mut out = json!({
        "model": model,
        "max_tokens": max_tokens,
        "stream": true,
        "messages": messages,
        "cache_control": { "type": "ephemeral" },
    });
    let system = system.into_iter().filter(|s| !s.trim().is_empty()).collect::<Vec<_>>().join("\n\n");
    if !system.is_empty() {
        out["system"] = json!(system);
    }
    let tools: Vec<Value> = body
        .get("tools")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|t| {
            let f = t.get("function")?;
            Some(json!({
                "name": f.get("name")?,
                "description": f.get("description").and_then(Value::as_str).unwrap_or_default(),
                "input_schema": f.get("parameters").cloned().unwrap_or_else(|| json!({ "type": "object", "properties": {} })),
            }))
        })
        .collect();
    if !tools.is_empty() {
        out["tools"] = Value::Array(tools);
        if body.get("tool_choice").and_then(Value::as_str) == Some("none") {
            out["tool_choice"] = json!({ "type": "none" });
        }
    }
    let mut betas = Vec::new();
    if adaptive_thinking(&model) {
        out["thinking"] = json!({
            "type": "adaptive",
            "display": "summarized",
            "block_binding": { "prefix_mismatch_behavior": "drop_block" },
        });
        betas.push(BETA_THINKING_BINDING);
        // The chat's thinking setting, as llama.cpp's chat-template switches carry it.
        let kwargs = body.get("chat_template_kwargs");
        let effort = match (kwargs.and_then(|k| k.get("enable_thinking")).and_then(Value::as_bool), kwargs.and_then(|k| k.get("reasoning_effort")).and_then(Value::as_str)) {
            (Some(false), _) => Some("low"),
            (_, Some(e @ ("low" | "medium" | "high"))) => Some(e),
            _ => None,
        };
        if let Some(e) = effort {
            out["output_config"] = json!({ "effort": e });
        }
    }
    if server_fallbacks(&model) {
        out["fallbacks"] = json!("default");
        betas.push(BETA_FALLBACK);
    }
    (out, betas)
}

fn is_tool_results(m: &Value) -> bool {
    m["content"].as_array().is_some_and(|c| !c.is_empty() && c.iter().all(|b| b["type"] == "tool_result"))
}

/// A message's text, whether its content is a string or OpenAI-style parts.
fn text_of(content: Option<&Value>) -> String {
    match content {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

/// A user message's content as Claude content blocks: text, and pictures (data URLs as base64,
/// web addresses as URL images).
fn user_blocks(content: Option<&Value>) -> Vec<Value> {
    match content {
        Some(Value::String(s)) if !s.trim().is_empty() => vec![json!({ "type": "text", "text": s })],
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|p| match p.get("type").and_then(Value::as_str) {
                Some("text") => p.get("text").and_then(Value::as_str).filter(|t| !t.trim().is_empty()).map(|t| json!({ "type": "text", "text": t })),
                Some("image_url") => {
                    let url = p.pointer("/image_url/url").and_then(Value::as_str)?;
                    Some(match data_url(url) {
                        Some((media_type, data)) => json!({ "type": "image", "source": { "type": "base64", "media_type": media_type, "data": data } }),
                        None => json!({ "type": "image", "source": { "type": "url", "url": url } }),
                    })
                }
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    }
}

/// `data:image/png;base64,AAAA` as ("image/png", "AAAA").
fn data_url(url: &str) -> Option<(&str, &str)> {
    let rest = url.strip_prefix("data:")?;
    let (meta, data) = rest.split_once(',')?;
    let media_type = meta.strip_suffix(";base64")?;
    Some((media_type, data))
}

/// An assistant turn not written by Claude (or from before Claude was used), as content blocks:
/// its text, then its tool calls.
fn assistant_blocks(m: &Value) -> Vec<Value> {
    let mut out = Vec::new();
    let text = text_of(m.get("content"));
    if !text.trim().is_empty() {
        out.push(json!({ "type": "text", "text": text }));
    }
    for c in m.get("tool_calls").and_then(Value::as_array).into_iter().flatten() {
        let args = c.pointer("/function/arguments").and_then(Value::as_str).unwrap_or("{}");
        let input = serde_json::from_str::<Value>(if args.trim().is_empty() { "{}" } else { args })
            .ok()
            .filter(Value::is_object)
            .unwrap_or_else(|| json!({}));
        out.push(json!({
            "type": "tool_use",
            "id": c.get("id").and_then(Value::as_str).unwrap_or_default(),
            "name": c.pointer("/function/name").and_then(Value::as_str).unwrap_or_default(),
            "input": input,
        }));
    }
    out
}

/// Block types Claude's answers carry that are sent back as they are.
const KNOWN_BLOCKS: &[&str] = &["text", "thinking", "redacted_thinking", "tool_use", "fallback"];

/// An assistant turn Claude wrote, as it's sent back. Normally unchanged. When it fell back to
/// another model partway (a `fallback` block), what the declined model wrote before the last
/// switch point is sent back only as text: its thinking and tool calls are left out, the
/// `fallback` block stays where it was (Anthropic checks the thinking around it by its position).
/// Block types AlienLink doesn't know are left out.
pub fn replay_blocks(raw: &Value) -> Vec<Value> {
    let blocks = raw.as_array().cloned().unwrap_or_default();
    let last_fallback = blocks.iter().rposition(|b| b["type"] == "fallback");
    blocks
        .into_iter()
        .enumerate()
        .filter(|(i, b)| {
            let kind = b["type"].as_str().unwrap_or_default();
            if !KNOWN_BLOCKS.contains(&kind) {
                return false;
            }
            match last_fallback {
                Some(f) if *i < f => matches!(kind, "text" | "fallback"),
                _ => true,
            }
        })
        .map(|(_, b)| b)
        .collect()
}

/// One piece of a streamed Claude answer, for the chat as it arrives.
#[derive(Debug, PartialEq)]
pub enum StreamPiece {
    Text(String),
    Thinking(String),
}

/// Reads Claude's streamed answer (server-sent events) into the content blocks it's made of.
#[derive(Default, Debug)]
pub struct AnthropicStream {
    /// Content blocks by their index in the answer.
    blocks: BTreeMap<u64, Value>,
    /// A tool call's arguments as they stream in (JSON text), by block index.
    partial_json: BTreeMap<u64, String>,
    pub stop_reason: Option<String>,
    /// The whole prompt in tokens, cached parts included.
    pub input_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
    /// An error event's message.
    pub error: Option<String>,
}

impl AnthropicStream {
    /// Takes one event (the JSON after `data:`); returns what to show in the chat now.
    pub fn event(&mut self, v: &Value) -> Option<StreamPiece> {
        let index = v.get("index").and_then(Value::as_u64).unwrap_or(0);
        match v.get("type").and_then(Value::as_str).unwrap_or_default() {
            "message_start" => {
                if let Some(u) = v.pointer("/message/usage") {
                    let n = |k: &str| u.get(k).and_then(Value::as_u64).unwrap_or(0);
                    self.input_tokens = Some(n("input_tokens") + n("cache_read_input_tokens") + n("cache_creation_input_tokens"));
                }
                None
            }
            "content_block_start" => {
                let mut block = v.get("content_block").cloned().unwrap_or_default();
                if block["type"] == "tool_use" && block.get("input").is_none() {
                    block["input"] = json!({});
                }
                self.blocks.insert(index, block);
                None
            }
            "content_block_delta" => {
                let delta = v.get("delta")?;
                let block = self.blocks.entry(index).or_insert_with(|| json!({ "type": "text", "text": "" }));
                match delta.get("type").and_then(Value::as_str).unwrap_or_default() {
                    "text_delta" => {
                        let t = delta.get("text").and_then(Value::as_str).unwrap_or_default();
                        append(block, "text", t);
                        (!t.is_empty()).then(|| StreamPiece::Text(t.to_string()))
                    }
                    "thinking_delta" => {
                        let t = delta.get("thinking").and_then(Value::as_str).unwrap_or_default();
                        append(block, "thinking", t);
                        (!t.is_empty()).then(|| StreamPiece::Thinking(t.to_string()))
                    }
                    "signature_delta" => {
                        append(block, "signature", delta.get("signature").and_then(Value::as_str).unwrap_or_default());
                        None
                    }
                    "input_json_delta" => {
                        let part = delta.get("partial_json").and_then(Value::as_str).unwrap_or_default();
                        self.partial_json.entry(index).or_default().push_str(part);
                        None
                    }
                    _ => None,
                }
            }
            "content_block_stop" => {
                if let Some(text) = self.partial_json.remove(&index) {
                    if let Some(block) = self.blocks.get_mut(&index) {
                        // Arguments cut off mid-way stay unparsed: the call is left out (see `finish`).
                        block["input"] = serde_json::from_str::<Value>(if text.trim().is_empty() { "{}" } else { &text })
                            .unwrap_or_else(|_| json!({ "_unparsed": text }));
                    }
                }
                None
            }
            "message_delta" => {
                if let Some(r) = v.pointer("/delta/stop_reason").and_then(Value::as_str) {
                    self.stop_reason = Some(r.to_string());
                }
                if let Some(n) = v.pointer("/usage/output_tokens").and_then(Value::as_u64) {
                    self.output_tokens = Some(n);
                }
                None
            }
            "error" => {
                self.error = Some(v.pointer("/error/message").and_then(Value::as_str).unwrap_or("Claude returned an error").to_string());
                None
            }
            _ => None,
        }
    }

    /// The answer's content blocks (saved with the message and sent back as they are) and the
    /// tool calls to run as (id, name, arguments as JSON text): only those after the last
    /// fallback switch point, with complete arguments.
    pub fn finish(mut self) -> (Vec<Value>, Vec<(String, String, String)>) {
        // A stream that ended before a block's stop event: keep what arrived.
        for (index, text) in std::mem::take(&mut self.partial_json) {
            if let Some(block) = self.blocks.get_mut(&index) {
                block["input"] = serde_json::from_str::<Value>(&text).unwrap_or_else(|_| json!({ "_unparsed": text }));
            }
        }
        let blocks: Vec<Value> = self.blocks.into_values().collect();
        let start = blocks.iter().rposition(|b| b["type"] == "fallback").map_or(0, |i| i + 1);
        let calls = blocks[start..]
            .iter()
            .filter(|b| b["type"] == "tool_use" && b["input"].is_object() && b["input"].get("_unparsed").is_none())
            .map(|b| {
                (
                    b["id"].as_str().unwrap_or_default().to_string(),
                    b["name"].as_str().unwrap_or_default().to_string(),
                    b["input"].to_string(),
                )
            })
            .collect();
        (blocks, calls)
    }
}

fn append(block: &mut Value, key: &str, text: &str) {
    let cur = block.get(key).and_then(Value::as_str).unwrap_or_default().to_string();
    block[key] = json!(format!("{cur}{text}"));
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Writes, reads and removes a test entry in the real credential store (Windows Credential
    /// Manager / macOS Keychain). Ignored by default; run with `--ignored`.
    #[test]
    #[ignore]
    fn keys_round_trip_through_the_credential_store() {
        let id = "alienlink-selftest";
        save_key(id, " test-key-123 ").unwrap();
        assert_eq!(load_key(id).as_deref(), Some("test-key-123"));
        delete_key(id).unwrap();
        assert_eq!(load_key(id), None);
        delete_key(id).unwrap(); // gone already: still fine
    }

    #[test]
    fn cloudflare_carries_its_account_in_the_address() {
        let cf = provider("cloudflare").unwrap();
        let (base, token) = endpoint(cf, " 0123abcd : tok-en_1 ");
        assert_eq!(base, "https://api.cloudflare.com/client/v4/accounts/0123abcd/ai/v1");
        assert_eq!(token, "tok-en_1");
        assert_eq!(models_url(cf, &base), "https://api.cloudflare.com/client/v4/accounts/0123abcd/ai/models/search?task=Text%20Generation&per_page=500");
        // Other services: their own address and the key as it is.
        let groq = provider("groq").unwrap();
        assert_eq!(endpoint(groq, "gsk_x"), (groq.api_base.to_string(), "gsk_x".to_string()));
        assert!(draws(cf) && !draws(groq));
        // Its model search names models by `name` (`id` is a code).
        let list = json!({ "success": true, "result": [
            { "id": "f1e2", "name": "@cf/meta/llama-3.3-70b-instruct-fp8-fast" },
            { "id": "a9b8", "name": "@cf/baai/bge-m3-embed" },
        ]});
        assert_eq!(chat_model_ids(&list), vec!["@cf/meta/llama-3.3-70b-instruct-fp8-fast"]);
        // A picture answer.
        assert_eq!(cloudflare_image(&json!({ "result": { "image": "aGk=" } })), Some(b"hi".to_vec()));
        // Its replies aren't cut short.
        assert_eq!(openai_body(&json!({ "messages": [] }), cf)["max_tokens"], 4096);
    }

    #[test]
    fn gemini_gets_its_thought_signatures_back() {
        // 16 December 2026: Groq read two web pages, then the chat moved to Gemini: 400 "Function
        // call is missing a thought_signature in functionCall parts".
        let call = |id: &str, sig: Option<&str>| {
            let mut c = json!({ "id": id, "type": "function", "function": { "name": "web_fetch", "arguments": "{}" } });
            if let Some(s) = sig {
                c["extra_content"] = json!({ "google": { "thought_signature": s } });
            }
            c
        };
        let body = json!({ "messages": [
            { "role": "assistant", "content": "", "tool_calls": [call("a", None), call("b", None)] },
            { "role": "assistant", "content": "", "tool_calls": [call("c", Some("REAL")), call("d", None)] },
        ]});
        let gemini = openai_body(&body, provider("gemini").unwrap());
        let sig = |m: usize, c: usize| gemini["messages"][m]["tool_calls"][c].pointer("/extra_content/google/thought_signature").cloned();
        // Another model's calls: the stand-in on the first call of the step.
        assert_eq!(sig(0, 0), Some(json!(GEMINI_NO_SIGNATURE)));
        assert_eq!(sig(0, 1), None);
        // Gemini's own: as it sent them.
        assert_eq!((sig(1, 0), sig(1, 1)), (Some(json!("REAL")), None));
        // Other services get no signatures.
        let groq = openai_body(&body, provider("groq").unwrap());
        assert!(groq["messages"][1]["tool_calls"][0].get("extra_content").is_none());
    }

    #[test]
    fn text_only_models_get_pictures_as_a_note() {
        // 16 December 2026: Groq, openai/gpt-oss-120b, after an agent drew a picture.
        let error = json!({ "error": { "message": "messages[6].content must be a string", "type": "invalid_request_error" } });
        let mut body = json!({ "messages": [
            { "role": "system", "content": "sys" },
            { "role": "user", "content": [
                { "type": "text", "text": "[Images returned by the tools above (generate_image)]" },
                { "type": "image_url", "image_url": { "url": "data:image/png;base64,AAAA" } },
            ]},
        ]});
        assert!(flatten_if_text_only(&mut body, &error));
        assert_eq!(body["messages"][0]["content"], "sys");
        assert_eq!(
            body["messages"][1]["content"],
            "[Images returned by the tools above (generate_image)]\n\n[1 picture not shown: this model can't see pictures]"
        );
        // Done once: nothing left to change, so it isn't sent again for this.
        assert!(!flatten_if_text_only(&mut body, &error));
        // Other 400s aren't touched.
        assert!(!flatten_if_text_only(&mut body, &json!({ "error": { "message": "Unsupported parameter: 'temperature'" } })));
    }

    #[test]
    fn cloudflare_daily_allowance_waits_until_midnight_utc() {
        let body = r#"{"errors":[{"message":"3036: You have used up your daily free allocation of 10,000 neurons. Please upgrade to Cloudflare's Workers Paid plan if you would like to continue usage.","code":3036}],"success":false}"#;
        let wait = quota_wait(429, None, body).unwrap();
        assert!(wait.as_secs() >= 60 && wait.as_secs() <= 24 * 3600, "{wait:?}");
        assert_eq!(quota_reason(429, body), "hit its free-tier limit");
        assert!(error_text(body).starts_with("3036: You have used up your daily free allocation"));
    }

    #[test]
    fn every_service_has_a_working_address() {
        for p in PROVIDERS {
            assert!(p.api_base.starts_with("https://") && !p.api_base.ends_with('/'), "{}", p.id);
            assert!(p.keys_url.starts_with("https://"), "{}", p.id);
            assert_eq!(provider(p.id), Some(p));
        }
        assert_eq!(PROVIDERS.iter().filter(|p| p.anthropic).count(), 1);
        assert_eq!(provider("anthropic").unwrap().default_model, Some("claude-opus-5-5"));
    }

    #[test]
    fn pictures_go_to_services_that_can_draw() {
        let p = |id| provider(id).unwrap();
        assert!(draws(p("openai")) && draws(p("gemini")) && draws(p("xai")));
        assert!(!draws(p("anthropic")) && !draws(p("groq")) && !draws(p("deepseek")));
        let ids = |l: &[&str]| l.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(image_model(p("openai"), &ids(&["gpt-5", "gpt-image-1", "gpt-image-1.5", "dall-e-3"])), "gpt-image-1.5");
        assert_eq!(image_model(p("gemini"), &ids(&["models/imagen-3.0-generate-002", "models/imagen-4.0-generate-001", "models/imagen-4.0-ultra-generate-001", "models/gemini-2.5-flash"])), "imagen-4.0-generate-001");
        assert_eq!(image_model(p("openai"), &[]), "gpt-image-1", "the usual one when the list has none");
        // ChatGPT gets a size by shape; the others a base64 answer.
        assert_eq!(image_request(p("openai"), "gpt-image-1", "a drone", "wide")["size"], "1536x1024");
        assert_eq!(image_request(p("gemini"), "imagen-4.0-generate-001", "a drone", "square")["response_format"], "b64_json");
        let png = image_from_answer(&json!({ "data": [{ "b64_json": "iVBORw0KGgo=" }] })).unwrap();
        assert_eq!(&png[..4], b"\x89PNG");
        assert!(image_from_answer(&json!({ "data": [{ "url": "https://x" }] })).is_none());
    }

    #[test]
    fn keys_are_never_models_and_never_shown() {
        let key = "sk-proj-u_1wt9FAKEFAKEFAKEFAKEFAKE_xyz-123";
        assert!(looks_like_key(key) && looks_like_key(" AIzaSyFAKEFAKEFAKEFAKEFAKEFAKE12 ") && looks_like_key("gsk_FAKEFAKEFAKEFAKEFAKEFAKE"));
        for model in ["gpt-5.1", "claude-opus-5-5", "gemini-2.5-flash", "openrouter/auto", "llama3.2:3b", "Qwen3-Coder-30B-A3B-Instruct-UD-TQ1_0", "deepseek-chat"] {
            assert!(!looks_like_key(model), "{model}");
        }
        let shown = hide_keys(&format!("The model `{key}` does not exist"));
        assert_eq!(shown, "The model `sk-proj-…(hidden)` does not exist");
        assert!(!error_text(&format!(r#"{{"error":{{"message":"bad {key}"}}}}"#)).contains("u_1wt9"));
    }

    #[test]
    fn error_answers_read_as_a_sentence() {
        let gemini = r#"{"error":{"code":400,"message":"Invalid JSON payload received. Unknown name \"limit\": Cannot bind query parameter.","status":"INVALID_ARGUMENT","details":[{"@type":"type.googleapis.com/google.rpc.BadRequest"}]}}"#;
        assert_eq!(error_text(gemini), "Invalid JSON payload received. Unknown name \"limit\": Cannot bind query parameter.");
        assert_eq!(error_text(r#"[{"error":{"message":"API key not valid"}}]"#), "API key not valid");
        assert_eq!(error_text("Service Unavailable"), "Service Unavailable");
    }

    #[test]
    fn out_of_quota_answers_are_told_apart_from_bad_requests() {
        use std::time::Duration;
        // OpenAI's used-up quota: an hour; its rate limit: as Retry-After says, else a minute.
        let quota = r#"{"error":{"message":"You exceeded your current quota","type":"insufficient_quota"}}"#;
        assert_eq!(quota_wait(429, None, quota), Some(Duration::from_secs(3600)));
        assert_eq!(quota_wait(429, Some("20"), r#"{"error":{"message":"Rate limit reached"}}"#), Some(Duration::from_secs(20)));
        assert_eq!(quota_wait(429, None, "slow down"), Some(Duration::from_secs(60)));
        // Anthropic: no credit left (a 400), overloaded (529).
        assert_eq!(quota_wait(400, None, r#"{"error":{"message":"Your credit balance is too low to access the Anthropic API."}}"#), Some(Duration::from_secs(3600)));
        assert_eq!(quota_wait(529, None, "Overloaded"), Some(Duration::from_secs(30)));
        // Payment required; Gemini's exhausted free tier.
        assert!(quota_wait(402, None, "").is_some());
        assert!(quota_wait(403, None, r#"[{"error":{"status":"RESOURCE_EXHAUSTED"}}]"#).is_some());
        // A request that's simply wrong, or a bad key: no switching.
        assert_eq!(quota_wait(400, None, r#"{"error":{"message":"Unsupported parameter: 'top_k'"}}"#), None);
        assert_eq!(quota_wait(401, None, "invalid api key"), None);
        assert_eq!(quota_wait(500, None, "server error"), None);
        // The reason, in a few words, and when it's tried again.
        assert_eq!(quota_reason(429, quota), "is out of quota");
        assert_eq!(quota_reason(429, r#"{"error":{"message":"Quota exceeded for requests per minute","status":"RESOURCE_EXHAUSTED"}}"#), "hit its free-tier limit");
        assert_eq!(quota_reason(429, "slow down"), "is limiting requests");
        assert_eq!(quota_reason(529, "Overloaded"), "is overloaded");
        // Gemini's free tier, per minute: as long as it says (retryDelay), not an hour.
        let per_minute = r#"{"error":{"code":429,"message":"Quota exceeded for metric: generate_content_free_tier_requests, limit: 10 per minute","status":"RESOURCE_EXHAUSTED","details":[{"@type":"type.googleapis.com/google.rpc.RetryInfo","retryDelay":"36s"}]}}"#;
        assert_eq!(quota_wait(429, None, per_minute), Some(Duration::from_secs(36)));
        assert_eq!(quota_wait(429, None, "Quota exceeded: 10 requests per minute"), Some(Duration::from_secs(60)));
        let q = OutOfQuota { provider: provider("gemini").unwrap(), wait: Duration::from_secs(60), reason: "is limiting requests", message: String::new() };
        assert_eq!(q.summary(), "Google Gemini is limiting requests (tried again in 60 s)");
        assert_eq!(short_duration(Duration::from_secs(3600)), "60 min");
        assert_eq!(short_duration(Duration::from_secs(7200)), "2 h");
    }

    #[test]
    fn llama_only_settings_stay_home() {
        let body = json!({
            "model": "gpt-x", "stream": true, "temperature": 0.2, "top_k": 40, "min_p": 0.05,
            "chat_template_kwargs": { "enable_thinking": false }, "reasoning_budget_tokens": 512, "max_tokens": 4000,
            "messages": [
                { "role": "assistant", "content": "hi", "_raw": [{ "type": "text", "text": "hi" }] },
                { "role": "tool", "tool_call_id": "c1", "name": "read_file", "content": "ok" },
            ],
        });
        let sent = openai_body(&body, provider("openai").unwrap());
        assert_eq!(sent["max_completion_tokens"], 4000);
        for gone in ["top_k", "min_p", "chat_template_kwargs", "reasoning_budget_tokens", "max_tokens"] {
            assert!(sent.get(gone).is_none(), "{gone}");
        }
        assert!(sent["messages"][0].get("_raw").is_none() && sent["messages"][1].get("name").is_none());
        // Others keep max_tokens.
        assert_eq!(openai_body(&body, provider("gemini").unwrap())["max_tokens"], 4000);
        // Thinking off: Gemini's "none", OpenAI's "minimal"; a level as it is; the default: nothing.
        assert_eq!(openai_body(&body, provider("gemini").unwrap())["reasoning_effort"], "none");
        assert_eq!(sent["reasoning_effort"], "minimal");
        let high = json!({ "model": "g", "messages": [], "chat_template_kwargs": { "enable_thinking": true, "reasoning_effort": "high" } });
        assert_eq!(openai_body(&high, provider("gemini").unwrap())["reasoning_effort"], "high");
        // Default: Gemini thinks at "low" (its own default is the highest); OpenAI as it is.
        assert_eq!(openai_body(&json!({ "model": "g", "messages": [] }), provider("gemini").unwrap())["reasoning_effort"], "low");
        assert!(openai_body(&json!({ "model": "g", "messages": [] }), provider("openai").unwrap()).get("reasoning_effort").is_none());
        assert!(openai_body(&high, provider("deepseek").unwrap()).get("reasoning_effort").is_none(), "not every service takes it");
        // A model that refuses it gets the request again without it.
        let mut b = openai_body(&high, provider("openai").unwrap());
        assert!(drop_rejected_field(&mut b, &json!({ "error": { "param": "reasoning_effort" } })));
    }

    #[test]
    fn a_refused_optional_field_is_dropped_once() {
        let mut body = json!({ "model": "o9", "temperature": 0.2, "messages": [] });
        let err = json!({ "error": { "message": "Unsupported value: 'temperature' does not support 0.2 with this model.", "param": "temperature" } });
        assert!(drop_rejected_field(&mut body, &err));
        assert!(body.get("temperature").is_none());
        assert!(!drop_rejected_field(&mut body, &err), "nothing left to drop");
        // Gemini wraps errors in a list; required fields are never dropped.
        let mut body = json!({ "model": "g", "messages": [], "stream_options": {} });
        assert!(drop_rejected_field(&mut body, &json!([{ "error": { "message": "Invalid JSON payload received. Unknown name \"stream_options\"" } }])));
        assert!(!drop_rejected_field(&mut body, &json!({ "error": { "param": "messages" } })));
    }

    #[test]
    fn a_chat_becomes_a_claude_request() {
        let body = json!({
            "model": "claude-opus-5-5", "max_tokens": 200000, "temperature": 0.2, "top_k": 20,
            "chat_template_kwargs": { "enable_thinking": true, "reasoning_effort": "high" },
            "tools": [{ "type": "function", "function": { "name": "read_file", "description": "Read", "parameters": { "type": "object", "properties": { "path": { "type": "string" } } } } }],
            "messages": [
                { "role": "system", "content": "You are AlienLink." },
                { "role": "user", "content": [{ "type": "text", "text": "What's in it?" }, { "type": "image_url", "image_url": { "url": "data:image/png;base64,AAAA" } }] },
                { "role": "assistant", "content": "", "tool_calls": [
                    { "id": "c1", "type": "function", "function": { "name": "read_file", "arguments": "{\"path\":\"a.txt\"}" } },
                    { "id": "c2", "type": "function", "function": { "name": "read_file", "arguments": "{\"path\":\"b.txt\"}" } },
                ] },
                { "role": "tool", "tool_call_id": "c1", "content": "A" },
                { "role": "tool", "tool_call_id": "c2", "content": "B" },
                { "role": "tool", "tool_call_id": "gone", "content": "from a shortened turn" },
            ],
        });
        let (req, betas) = anthropic_body(&body);
        assert_eq!(req["system"], "You are AlienLink.");
        assert_eq!(req["max_tokens"], ANTHROPIC_MAX_TOKENS);
        assert!(req.get("temperature").is_none() && req.get("top_k").is_none(), "current models refuse sampling values");
        assert_eq!(req["thinking"]["type"], "adaptive");
        assert_eq!(req["thinking"]["block_binding"]["prefix_mismatch_behavior"], "drop_block");
        assert_eq!(req["output_config"]["effort"], "high");
        assert_eq!(req["fallbacks"], "default");
        assert_eq!(betas, vec![BETA_THINKING_BINDING, BETA_FALLBACK]);
        assert_eq!(req["tools"][0]["input_schema"]["properties"]["path"]["type"], "string");
        let msgs = req["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 3, "user, assistant, one user message with both results");
        assert_eq!(msgs[0]["content"][1]["source"]["media_type"], "image/png");
        assert_eq!(msgs[1]["content"][0]["input"]["path"], "a.txt");
        let results = msgs[2]["content"].as_array().unwrap();
        assert_eq!(results.len(), 2, "the result whose call was shortened away is left out");
        assert_eq!(results[1]["tool_use_id"], "c2");
    }

    #[test]
    fn claudes_own_turns_go_back_unchanged() {
        let raw = json!([
            { "type": "thinking", "thinking": "Check the file.", "signature": "sig" },
            { "type": "text", "text": "Reading it." },
            { "type": "tool_use", "id": "t1", "name": "read_file", "input": { "path": "a" } },
        ]);
        let body = json!({ "model": "claude-sonnet-5-5", "messages": [
            { "role": "user", "content": "go" },
            { "role": "assistant", "content": "Reading it.", "_raw": raw },
            { "role": "tool", "tool_call_id": "t1", "content": "A" },
        ] });
        let (req, _) = anthropic_body(&body);
        assert_eq!(req["messages"][1]["content"], raw);
        assert_eq!(req["messages"][2]["content"][0]["tool_use_id"], "t1");
        // An older model: no thinking settings, no betas, effort left out.
        let (req, betas) = anthropic_body(&json!({ "model": "claude-haiku-4-5", "messages": [{ "role": "user", "content": "hi" }] }));
        assert!(req.get("thinking").is_none() && req.get("output_config").is_none() && betas.is_empty());
        // Starting with an assistant turn: a user message goes first.
        let (req, _) = anthropic_body(&json!({ "model": "claude-opus-5-5", "messages": [{ "role": "assistant", "content": "Hello" }] }));
        assert_eq!(req["messages"][0]["role"], "user");
    }

    #[test]
    fn before_a_fallback_only_text_goes_back() {
        let raw = json!([
            { "type": "thinking", "thinking": "", "signature": "a" },
            { "type": "text", "text": "Part one. " },
            { "type": "tool_use", "id": "x", "name": "t", "input": {} },
            { "type": "fallback", "from": { "model": "claude-opus-5-5" }, "to": { "model": "claude-opus-4-8" } },
            { "type": "thinking", "thinking": "", "signature": "b" },
            { "type": "text", "text": "Part two." },
            { "type": "mystery_block" },
        ]);
        let kinds: Vec<String> = replay_blocks(&raw).iter().map(|b| b["type"].as_str().unwrap().to_string()).collect();
        assert_eq!(kinds, ["text", "fallback", "thinking", "text"]);
    }

    #[test]
    fn a_streamed_answer_is_put_back_together() {
        let events = [
            json!({ "type": "message_start", "message": { "usage": { "input_tokens": 10, "cache_read_input_tokens": 1000 } } }),
            json!({ "type": "content_block_start", "index": 0, "content_block": { "type": "thinking", "thinking": "" } }),
            json!({ "type": "content_block_delta", "index": 0, "delta": { "type": "thinking_delta", "thinking": "Look first." } }),
            json!({ "type": "content_block_delta", "index": 0, "delta": { "type": "signature_delta", "signature": "SIG" } }),
            json!({ "type": "content_block_stop", "index": 0 }),
            json!({ "type": "content_block_start", "index": 1, "content_block": { "type": "text", "text": "" } }),
            json!({ "type": "content_block_delta", "index": 1, "delta": { "type": "text_delta", "text": "Reading" } }),
            json!({ "type": "content_block_stop", "index": 1 }),
            json!({ "type": "content_block_start", "index": 2, "content_block": { "type": "tool_use", "id": "t1", "name": "read_file", "input": {} } }),
            json!({ "type": "content_block_delta", "index": 2, "delta": { "type": "input_json_delta", "partial_json": "{\"path\":" } }),
            json!({ "type": "content_block_delta", "index": 2, "delta": { "type": "input_json_delta", "partial_json": "\"a.txt\"}" } }),
            json!({ "type": "content_block_stop", "index": 2 }),
            json!({ "type": "message_delta", "delta": { "stop_reason": "tool_use" }, "usage": { "output_tokens": 42 } }),
        ];
        let mut s = AnthropicStream::default();
        let shown: Vec<StreamPiece> = events.iter().filter_map(|e| s.event(e)).collect();
        assert_eq!(shown, [StreamPiece::Thinking("Look first.".into()), StreamPiece::Text("Reading".into())]);
        assert_eq!((s.input_tokens, s.output_tokens, s.stop_reason.as_deref()), (Some(1010), Some(42), Some("tool_use")));
        let (blocks, calls) = s.finish();
        assert_eq!(blocks[0]["signature"], "SIG");
        assert_eq!(blocks[2]["input"]["path"], "a.txt");
        assert_eq!(calls, [("t1".to_string(), "read_file".to_string(), "{\"path\":\"a.txt\"}".to_string())]);
    }

    #[test]
    fn only_calls_after_a_fallback_run() {
        let mut s = AnthropicStream::default();
        for e in [
            json!({ "type": "content_block_start", "index": 0, "content_block": { "type": "tool_use", "id": "old", "name": "t", "input": {} } }),
            json!({ "type": "content_block_stop", "index": 0 }),
            json!({ "type": "content_block_start", "index": 1, "content_block": { "type": "fallback", "from": { "model": "a" }, "to": { "model": "b" } } }),
            json!({ "type": "content_block_stop", "index": 1 }),
            json!({ "type": "content_block_start", "index": 2, "content_block": { "type": "tool_use", "id": "new", "name": "t", "input": {} } }),
            json!({ "type": "content_block_delta", "index": 2, "delta": { "type": "input_json_delta", "partial_json": "{\"a\":" } }),
        ] {
            s.event(&e);
        }
        // The last call's arguments were cut off: it isn't run either.
        let (_, calls) = s.finish();
        assert!(calls.is_empty());
    }

    #[test]
    fn an_empty_model_box_gets_a_sensible_model() {
        let ids = |list: &[&str]| list.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let openai = ids(&["gpt-4o", "gpt-4.1", "gpt-5", "gpt-5.1-mini", "gpt-5.1", "gpt-5.1-2026-05-01", "gpt-5.1-codex", "gpt-4o-audio-preview"]);
        assert_eq!(auto_model(provider("openai").unwrap(), &openai).as_deref(), Some("gpt-5.1"));
        let gemini = ids(&["gemini-2.5-pro", "gemini-2.5-flash", "gemini-3.0-flash-preview", "gemini-2.0-flash-lite"]);
        assert_eq!(auto_model(provider("gemini").unwrap(), &gemini).as_deref(), Some("gemini-3.0-flash-preview"));
        assert_eq!(auto_model(provider("anthropic").unwrap(), &[]).as_deref(), Some("claude-opus-5-5"));
        assert_eq!(auto_model(provider("openrouter").unwrap(), &[]).as_deref(), Some("openrouter/auto"));
        assert_eq!(auto_model(provider("openai").unwrap(), &ids(&["whisper-1"])), None);
    }

    #[test]
    fn model_lists_keep_chat_models() {
        let v = json!({ "data": [{ "id": "gpt-x" }, { "id": "text-embedding-3" }, { "id": "whisper-1" }, { "id": "models/gemini-y" }] });
        assert_eq!(chat_model_ids(&v), ["gemini-y", "gpt-x"]);
        let a = json!({ "data": [{ "id": "claude-opus-5-5", "max_input_tokens": 1000000 }] });
        assert_eq!(anthropic_context(&a, "claude-opus-5-5"), Some(1_000_000));
        assert!(adaptive_thinking("claude-opus-5-5") && adaptive_thinking("claude-sonnet-4-6") && adaptive_thinking("claude-fable-5-2"));
        assert!(!adaptive_thinking("claude-haiku-4-5") && !adaptive_thinking("claude-3-5-sonnet-latest") && !adaptive_thinking("claude-opus-4-1"));
    }
}
