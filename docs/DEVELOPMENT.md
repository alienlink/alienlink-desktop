# AlienLink: development notes

How every feature works, what was measured, what's done and what's open. For an overview, see the
[README](../README.md).

A desktop app for chatting with local AI models, making images and running agents, built with Tauri 2, a Rust backend
and a React UI. Models run on your own machine: chat through [llama.cpp](https://github.com/ggml-org/llama.cpp),
pictures through [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp).

Windows and macOS (Apple Silicon and Intel) are supported. Version 0.1.0.

## Features

### Models and engine

- **Local engine**: installs the right `llama-server` build (Metal on a Mac; CUDA, Vulkan or CPU on a PC) from
  llama.cpp's GitHub releases and manages it as a sidecar process. Processes are tied to the app's lifetime (a job
  object on Windows, a watchdog on macOS), and leftovers from a force-quit session are ended at startup.
- **Model downloads**: search Hugging Face for GGUF models, pick a quant, and download with progress, speed, time
  left, cancel and resume. Split GGUFs are handled. Engine, image model and Node.js downloads show speed and time
  left too; the speed covers the last few seconds and leaves out bytes resumed from disk.
- **Resuming downloads**: a model download that was running when AlienLink closed (or that failed and wasn't
  dismissed) continues by itself on the next start, from its `.part` file. Unfinished downloads are saved in
  `downloads/<id>.json` in the app's data folder until they finish, are cancelled or are dismissed. While the app
  runs, a dropped connection is retried by itself (after 2, 5, 15, 30 and 60 s, counting again whenever it got
  further), and a failed download has a **Try again** button.
- **Checked downloads**: every model file is hashed as it downloads and checked against the SHA-256 its Hugging Face
  repo lists (engine downloads: the SHA-256 GitHub lists). A file that doesn't match is deleted with an error. A
  verified file keeps a `<file>.sha256` record and shows **Verified** in the Library. A partial download started for
  an older version of a file (it changed on Hugging Face since) starts over instead of mixing the two. Vision models can download their projector so chats accept images.
- **Add from this PC**: **Add from this PC** on the Models page (or dragging files onto it) adds GGUF model files you
  already have, for example from another folder, a USB drive or another app. Each model gets its own folder in the
  models folder. On the same drive the file is hard-linked: added at once, with no extra disk space, and the original
  stays where it is. From another drive it's copied, with progress and Cancel, after a free-space check. Picking any
  part of a split model brings every part (or says which is missing). The vision file (mmproj) comes along when it's
  picked with the model, or when it sits in a folder holding builds of that one model only (a mixed folder like
  Downloads isn't guessed: a wrong vision file stops a model from loading). Files that aren't models on their own
  (not GGUF, a vision file or drafter alone, one part, a patch) are refused with the reason.
- **Start here and suggestions**: before you search, Discover (and an empty Library) shows **Start here**: a quick
  first model (Qwen3 8B or 4B) and the best coding model that fits this computer, each with a build already chosen
  (Q4_K_M when it fits with room for context, otherwise the nearest 4- or 3-bit build; never 1- or 2-bit) and the
  usual check before download. Below it, **Suggested for coding** lists the open models that come closest to Claude
  for agentic coding (Qwen3-Coder-Next, Qwen3.8-27B, DeepSeek V4.1 Flash, GLM-5.3, Kimi K3), each with whether it
  fits this computer. The lists are in `src/lib/suggestions.ts`, reviewed December 2026.
- **Trusted publishers**: Discover marks models from llama.cpp's own team, the model makers' official accounts and
  well-known quantizers (unsloth, bartowski, LM Studio) with a **Trusted** badge, and can show only those. Other
  repos get a short reminder to check who made them. The list is in `src/lib/publishers.ts`.
- **How it answers**: next to Trusted (who published it), a second label says what kind of answers to expect, read
  from the repo and file name (`src/lib/modelStyle.ts`): **Uncensored** (amber; "abliterated", "uncensored",
  "decensored", "heretic", Dolphin: the maker's refusals were removed by the uploader, usually a little weaker),
  **Fewer refusals** (Nous Research's Hermes: follows the system prompt with few built-in limits), **Base model**
  ("-Base", Gemma's "-pt": continues text, can't chat or use tools) and **Safety-tuned** for every other chat model:
  its maker's safety training, which refuses some topics; those limits are in the model's weights, not in AlienLink.
  Embedding models and drafters get no label. Shown in Discover, Suggestions, a model's page (with a sentence) and My
  models, and in the check before download. Names only, so it's a strong hint rather than a guarantee; checked against
  29 real repo names with Node.
- **Answers filter and Uncensored chip**: Discover's **Answers** dropdown shows Any kind, Safety-tuned only, or
  Uncensored only (it searches "<words> uncensored" and "<words> abliterated" and merges them by downloads; Hugging
  Face needs every word in the name). Remembered between visits. The **Uncensored** chip under the search box runs
  that search for everything. Such builds come from individuals, so they aren't marked Trusted.
- **Fits this computer**: reads each GGUF header to label whether a model fits the GPU, and with context set to Auto
  picks the largest context that fits next to the model (up to 32k): in a Mac's GPU share of RAM, or on a PC in
  its NVIDIA cards' memory (less 15%; since 18 December 2026, before which every PC got 16k), never below 16k on a PC.
  An 8-bit KV cache (on by default on Macs) fits about twice
  the context. On a Mac you can raise the GPU memory limit from the app (macOS asks for your password; the change
  lasts until restart).
- **Last used model at start**: the model loaded last time is loaded again as soon as the app starts (the default
  model only when none was loaded yet), so the first message doesn't wait. After a crash, freeze or forced end the
  app loads nothing and says why, so a model that brought the computer down isn't loaded straight back
  (`engine/last-model.json` and `engine/session.json` in the app's data folder; `begin_session`/`end_session` in
  `engine.rs`). In `npm run tauri dev`, a restart after a Rust edit counts as not closed normally.
- **Reply style** (Settings › Replies): which sampling values go with every request, applied from the next reply with
  no reload. **Each agent's temperature** (the default: the Agents page's temperature, the rest as the model
  recommends), **Model's recommended** (its maker's values, read from `general.sampling.*` in the model file; unsloth's
  Qwen3.8-27B: temperature 1.0, top-p 0.95, top-k 20), **Precise** (0.2), **Balanced** (0.7), **Creative** (1.0), or
  **Custom** with a slider per value (temperature, top-p, top-k, min-p, repeat and presence penalty, each explained).
  Settings shows what the loaded or default model recommends, and warns when a style's temperature is far below it
  (thinking models can repeat themselves). Requests always set these, so `--temp` and the like in the engine's own
  arguments have no effect.
- **Engine options as choices**: Flash attention (Auto, On, Off) and Prompt batch size (512, 1024, 2048) are dropdowns.
  **Other llama-server arguments** stays for anything else, with an **Add an option…** list (higher priority, reuse
  cached text, skip the warm-up), each explained, and live checks against the installed engine's
  own `--help`: an option it doesn't know is shown in red (llama-server would refuse to start; newer builds dropped
  some, such as `--mlock`, now `--load-mode`), and ones that replace a setting or do nothing in amber.
- **Find the fastest settings** (Settings › Engine): loads the loaded or default model in a llama-server of its own on
  the GPU and on the CPU (all cores, and all but two), with the settings chats use, MTP or the drafter included. Each
  reads the same ~500-token prompt and writes 48 tokens. It shows how fast each read and wrote, and keeps whichever
  handles a typical agent step fastest (reading 2,000 tokens, then writing 200), saving GPU layers and CPU threads.
  The model unloads meanwhile (the image model too) and loads again after; it can be stopped. Refused while an agent
  works, or for a model bigger than memory. It doesn't use `llama-bench`, which can't run MTP, and MTP changes the
  answer: on the Core Ultra 7 155U laptop the CPU wrote faster without it, the GPU twice as fast with it.
- **Warm-up and a cache-friendly prompt**: everything that differs from chat to chat (date, workspace folder, project
  instructions, the chat's own instructions) is in a `<context>` note at the start of the chat's first message, not
  in the system message. The system message and the tool descriptions after it are then the same in every chat of an
  agent, so llama-server reads them once and reuses them from its cache. After a model loads (at start-up or with
  Load), AlienLink reads them in the background, set up like the most recent chat, so a new chat's first reply skips
  that. A long chat that gets shortened to fit keeps its context note on whatever message comes first. Measured 3
  December 2026 with the Coder agent and Qwen3.8-27B Q8 on the laptop: the warm-up read 2,116 tokens in 168.6 s; a new
  chat in another folder right after reused 2,081 of them and read only 182, in 16.2 s. That's about 2½ minutes off
  a new chat's first reply.
- **External engine** (Settings › Engine): chats go to another program on this computer instead of AlienLink's own
  llama.cpp: Strata (`http://127.0.0.1:8080`, model `strata`), LM Studio (`:1234`), Ollama (`:11434`) or anything
  with an OpenAI-compatible `/v1/chat/completions`. Address, optional API key, model name (Test connection lists the
  engine's models from `/v1/models`) and context size (0: the engine's `/props`, else 32,768). AlienLink doesn't
  start the other program; each chat step checks it answers, and AlienLink stops its own llama-server first (and waits
  for it to exit) so the two never hold models in memory together. Requests carry the chosen model name; the warm-up,
  Load buttons, Find the fastest settings and loading a model at start-up don't apply and say so. The Models page and
  the sidebar show "external" and whether it answers. Strata itself only runs a few big mixture-of-experts models on
  NVIDIA and AMD cards, Apple Silicon and Intel Arc on Linux, so it doesn't help the office laptop (Intel graphics on
  Windows). 5 Rust unit tests, one against a small fake server (models, context, wrong key, nothing listening); not
  yet tried with a real Strata, LM Studio or Ollama.
- **Rule for every cloud service: legitimate ways only.** Each service is used through its official API, with the
  user's own key, within the limits it publishes. AlienLink never acts like a service's website, never reuses a browser
  login session or cookies, and never works around quotas, rate limits or a network's filter. More capacity comes from
  more official free tiers, keyless local backups, or the service's own paid plan. Before adding a service, check that
  it's really free, and that it answers from the user's network.
- **Cloud AI services** (15 December 2026; `cloud.rs`): the same card's Engine list has a "Cloud AI services" group:
  ChatGPT (OpenAI), Claude (Anthropic), Google Gemini, OpenRouter, Mistral, Groq, xAI Grok, DeepSeek (`PROVIDERS`:
  API base, key page, default model, usual context). `ExternalEngineSettings.provider` picks one; `chat_target`
  says where requests go and which API they speak.
  - **Keys** are saved with the `keyring` crate in Windows Credential Manager / the macOS Keychain (service
    `net.alienlink.desktop`, account `api-key:<id>`), straight from the key box (`cloud_set_key`), never in
    `settings.json`; `External::from_settings` reads them.
  - **OpenAI-style services** get only the fields they take (`openai_body`: no top-k, min-p, repeat penalty,
    chat-template switches or thinking budget; OpenAI gets `max_completion_tokens`; message fields trimmed). A 400 that
    names an optional field (temperature on a reasoning model) is retried without it, up to 3 times
    (`drop_rejected_field`). Gemini uses its OpenAI-compatible endpoint (`/v1beta/openai`).
  - **Claude** uses Anthropic's Messages API directly (raw HTTPS: there is no official Rust SDK), translated by
    `anthropic_body`: system prompt top-level, tool results as `tool_result` blocks in one user message, pictures as
    base64 `image` blocks, tools as `input_schema`, no temperature/top-p (current models refuse them), automatic prompt
    caching, adaptive thinking with `display: "summarized"` (shown in the reasoning panel) and effort from the chat's
    thinking setting (Claude 4.6 and later only). Claude's answer blocks are saved with the message
    (`provider_content`) and sent back unchanged, as the API requires for its thinking. Because AlienLink shortens old
    history and adds one-off notes (history edits), requests set `thinking.block_binding.prefix_mismatch_behavior:
    "drop_block"` (beta `thinking-binding-controls-2026-08-01`) so a thinking block that no longer matches is skipped
    instead of failing the request. Server-side refusal fallbacks are on for Opus 5.5 / 5, Fable 5.1 / 5.2 and Sonnet
    5.5 (`fallbacks: "default"`, beta `server-side-fallback-2026-07-01`): after a fallback, only text goes back from
    before the switch point (`replay_blocks`), and only tool calls after it run. A turn whose tool call won't run (cut
    off, or dropped when the agent is made to answer) isn't saved raw, since Claude refuses a call without a result.
    Default model `claude-opus-5-5`; the others pick from Test connection's list (chat models only).
  - **Backup services** (`ExternalEngineSettings.backups`, each a service and model; keys in the credential store;
    one without a key is skipped): `Engine::chat_targets` lists the main service, then the backups, with any that are
    waiting moved to the end (soonest back first). `agent::stream_with_backups` sends the step to each in turn while
    the answer is "not now" (`cloud::quota_wait`: 402, a 429 or 400/403 about quota, credit or billing, Gemini's
    `RESOURCE_EXHAUSTED`: an hour; other 429s: `Retry-After` or a minute; 529/503: `Retry-After` or 30 s), marks
    that service as waiting (`Engine::wait_for`), and says "X is out of quota or busy. Switching to Y…". Other errors
    stop as before. Requests carry the backup's own model; the message's stats name "model · service". The context
    window used to fit history is the smallest along the chain, so a backup can always take the request. The status
    names the backup "standing in for" the main service. Waits are kept in memory (reset by a restart or a settings
    change). 1 Rust test for the order and labels, 1 for telling quota answers apart.
  - **Programs on this computer as backups** (`cloud::LOCAL_PROGRAMS`: Ollama `:11434`, LM Studio `:1234`, Other at
    an address; no key): `CloudBackup.url`, `Backup { provider: None, url, name }`. When used they get the
    conversation fitted to their own context (`LOCAL_PROGRAM_CTX`, 32,768; Ollama and LM Studio hold what they were
    set to), so their smaller window doesn't shorten cloud requests. One that doesn't answer (connection refused or
    timed out) is left out for a minute and the next backup is tried ("Ollama isn't running. Switching to …").
  - **The Model box is never left empty**: Claude `claude-opus-5-5`, DeepSeek `deepseek-chat`, Mistral
    `mistral-large-latest` and OpenRouter `openrouter/auto` are defaults; for ChatGPT, Gemini, xAI and Groq,
    `cloud::auto_model` picks the newest full-size model of the service's family from its list (highest version, plain
    alias before dated snapshots and previews, no -mini/-nano/-lite, audio, search or coding-only variants; Gemini
    prefers Flash). The Model fields are dropdowns (`ModelPicker` on the Settings page), for the main service and each
    backup: filled with what the service or program offers as soon as it can be reached (a key saved, or an address),
    with ↻ to load again; the chosen model stays listed; a text box when the list can't load. An empty choice gets
    the suggested model (Test connection returns `suggested`); a backup
    with an empty box gets its model the same way when it's first used (`agent::backup_model`), and a program's first
    listed model.
  - **Choosing the service per chat** (message box, `ServicePicker`, shown instead of the model picker while cloud
    services are on): Automatic (the main service first), any backup (cloud or program), or "This computer"
    (`agent::THIS_COMPUTER`). Saved as `Conversation::service`; `stream_with_backups` puts that one first even while
    it's waiting, the rest follow as backups. "This computer" loads AlienLink's own model directly
    (`ensure_local_backup`) and keeps it loaded (it skips the step that stops llama-server while a cloud service is on;
    another chat on a cloud service still stops it). `chat_services` lists the choices. The thinking effort row is in
    the same picker and now reaches Gemini and ChatGPT as `reasoning_effort` (off: Gemini "none", OpenAI "minimal";
    a model that refuses it gets the request again without it).
  - **Cloud timings** (`agent::cloud_timing`): a cloud answer has no llama-server timings, so the wait before the
    first word (`prompt_ms`) and the writing after it (`gen_ms`, tokens/s from `usage`) are measured. Gemini and Groq
    often send a short answer in one piece, which made "wrote 53 in 0.0 s, 1609.8 tok/s"; when the writing took under
    0.3 s the whole request counts as writing instead.
  - **Switching, shown**: the status line ("Google Gemini hit its free-tier limit (tried again in 36 s). Switching to
    Groq…", `cloud::quota_reason`, `OutOfQuota::summary`) clears once the step is saved (it stayed up through a
    picture before). A per-minute limit waits as long as the service says (`Retry-After`, or Gemini's `retryDelay`),
    else a minute, not the hour an exhausted quota gets. The service picker shows the backup answering for chats on
    Automatic ("Groq · gpt-oss-120b · for Google Gemini", `ChatService::active`), refreshed on every step; a chosen
    service that's waiting shows the one answering instead, and waiting services are marked in the menu.
  - **Switching takes effect at once**: a choice in the picker only saves `Conversation::service` (choosing the
    current one does nothing). If a request is waiting at that moment, `update_conversation` cancels it after saving
    (`AppState::switches`, a per-chat token `stream_with_backups` registers around each request) and the same step
    goes to the new service; sending is cancellable too, since a thinking cloud model may not answer for a minute.
    Before, a switch applied only at the next step: on 15 December 2026 a chat switched to DeepSeek still waited 99 s
    for Gemini. Gemini also gets `reasoning_effort: "low"` when the chat's thinking is Default (Gemini 3 thinks at its
    highest level otherwise). On 15 December 2026 a first Gemini 3.8
    Flash step that called `generate_image` took 85.5 s, with no timings recorded yet; the picture itself is then made
    on this computer (minutes on the laptop), whichever service the chat uses.
  - **API keys never become model names**: `cloud::looks_like_key` (known prefixes like `sk-`, `AIza`, `gsk_`, `xai-`,
    or a long string without the dots, slashes or colons model names have). A key in a Model box is cleared when
    settings are saved and at start-up (`clear_keys_from_models`), and the Settings page saves it as that service's key
    instead (`ModelPicker.onKeyPasted`). `cloud::hide_keys` replaces anything key-like in service errors and run
    records. Added after an OpenAI key pasted into the Model box was sent as the model name and shown in the error.
  - **Pictures drawn in the cloud** (`ExternalEngineSettings.cloud_images`, a switch in the cloud card): an agent's
    new picture (`images::draw_in_cloud`) goes to the services that can draw (`cloud::draws`: ChatGPT gpt-image,
    Gemini Imagen through its OpenAI-compatible endpoint, xAI Grok image; not Claude, Groq, DeepSeek, Mistral,
    OpenRouter), the chat's chosen service first, then the main one and the backups, each with its own key. The image
    model is the newest of its family in the service's list (`cloud::image_model`; no Imagen "ultra"), the request is
    `/images/generations` for one base64 picture (ChatGPT gets a size by shape), and the answer is turned into PNG,
    gets the Exact text, and goes into the gallery as "model · service". A service out of quota for pictures waits
    under `image:<id>` and the next one tries; when none can, this computer draws it as before, unless "When every
    cloud service is out of quota, draw on this computer" is off (`cloud_images_only`), which stops with the reasons.
    The agent's tool result says which services couldn't. Changing or enlarging a picture, and the Images page, stay
    on this computer. Before this, a chat on Gemini still drew its pictures here (sd-server at 100% GPU, minutes).
    The three addresses were checked with a fake key (each answers "invalid key", not "not found"); not yet run with
    real keys. 1 Rust test.
  - **Why a service waits, shown**: `Engine::wait_for_because` keeps the service's own words (`OutOfQuota`'s message,
    keys hidden) and logs them; `waiting_note` adds "back at HH:MM"; the service picker shows it on each waiting
    service, with "Try them all again now" (`retry_services` → `clear_waits`). Logged on 15 December 2026, when
    "everything went to Groq": Gemini "You exceeded your current quota" with a `retryDelay` of 11 h (its daily free
    tier for gemini-3.8-flash; Google counts each model separately), after a 503 "high demand"; OpenAI "You have no
    credits remaining"; DeepSeek "Insufficient Balance". The switching was right; only Groq had quota left.
  - **Cloudflare Workers AI** (free: 10,000 neurons a day, no card): its address includes the account ID, so the key is
    saved as "accountID:token" (Settings asks for both) and `cloud::endpoint` splits it into the address and the
    bearer token everywhere a provider's address is used. Chat goes to its OpenAI-compatible `/ai/v1/chat/completions`
    (default `@cf/meta/llama-3.3-70b-instruct-fp8-fast`, `max_tokens` 4096 since its default is short); models come
    from `/ai/models/search?task=Text Generation` (named by `name`). Pictures: `/ai/run/@cf/black-forest-labs/flux-1-schnell`
    (`{prompt, steps}`, square only, `result.image` base64 JPEG). The daily allowance (429 "daily free allocation",
    code 3036) waits until midnight UTC.
  - **A busy service is asked again**: Gemini's free tier answers 503 "This model is currently experiencing high
    demand" often (16 December 2026, on "hi"). `agent::overloaded` (503/529, or a 429 about demand, never one about
    quota, credit or a daily limit) has `stream_completion` ask again after 3 s and 8 s, showing "… is busy; asking
    again", before moving on. Using the consumer websites (gemini.google.com, chatgpt.com) instead of the API was
    asked for and declined: it needs the user's browser session and breaks the services' terms.
  - **Gemini's thought signatures**: Gemini 3 refused a chat that had moved from Groq (400 "Function call is missing
    a thought_signature in functionCall parts"). Gemini's streamed tool calls carry
    `extra_content.google.thought_signature`, now kept on `ToolCall::thought_signature` and sent back with the call;
    `cloud::openai_body` puts Google's documented stand-in `skip_thought_signature_validator` on the first call of a
    step that has none (another service's calls), and removes signatures for every other service (and llama-server).
  - **Pictures for text-only models**: Groq's gpt-oss-120b refused a chat after an agent drew a picture (400
    "messages[6].content must be a string": the picture goes back to the model in a user message with parts).
    `cloud::flatten_if_text_only` turns every message with parts into its text plus "[1 picture not shown: this model
    can't see pictures]" and the request is sent again, like `drop_rejected_field`.
  - **Warnings in the chat**: `Message::warnings` (shown in an amber box above the reply, never sent to a model).
    `stream_chain` records every service skipped while waiting (`skipped_warning`, with its "back at" note), given up
    on (its `OutOfQuota` summary and message), not running or unavailable, and the main service passed over while
    waiting, then "Answered by X instead." (or that this computer answered). The picture tool sets the status line
    to "being drawn on this computer" when no cloud service could draw (`Runs::status`, an `agent-event` from
    outside the loop) and returns its note as `ToolOutput::warnings`, saved on the tool result and shown with the reply.
  - **Pictures follow the chat's service**: with a cloud service, agents' pictures are drawn in the cloud by default
    (`local_images` turns it off). A service that refuses pictures for another reason (Gemini's Imagen on a free key:
    404) is set aside for an hour under `image:<id>`.
  - **Local models next to a cloud service**: the rule "an external engine stops AlienLink's own llama-server and
    refuses to load models" now applies only to another program on this computer (Strata, LM Studio …), which
    shares its memory. With a cloud service, `ensure_model` loads a model when asked (Models page) and no longer stops
    it at each cloud step; chats set to "This computer" use it. `Engine::loaded_model` reports it while it runs, so
    the image engine's memory check (`too_big_together`, which froze the laptop when skipped) and deleting a loaded
    model still see it; `EngineStatus.local_model` / `local_status` let the Models page show it as loaded. A local
    model's recommended sampling applies only when it answers. Message stats name the cloud model before the local
    one.
  - **This computer as the last backup** (`ExternalEngineSettings.local_backup`, a switch under the backups): when
    every cloud service is waiting, `agent::answer_on_this_computer` loads AlienLink's own model
    (`engine::ensure_local_backup`: the model used last, else the default; the image model makes room as usual), fits
    the conversation to its context (usually far smaller), drops pictures it can't see, and answers; the message is
    marked "model · this computer". Waiting services aren't asked again meanwhile. The local llama-server normally
    stops whenever a cloud service is on; while it's standing in (`Engine::local_backup_in_use`: switch on, every cloud
    service waiting) it stays loaded, and the first step after a service is ready again goes back to the cloud and
    stops it. The status says "This computer (standing in for …)". Tested in the same Rust test; not yet run for real.
  - Settings shows what gets sent and that the service bills per use; the sidebar and Models page say "cloud" and the
    service's name. 11 Rust tests in `cloud.rs` (plus an ignored one that round-trips a key through the real credential
    store, passed on Windows) and 1 in `engine.rs`. Not yet tried against the real services (needs your keys).
- **Intel SYCL engine**: Intel's own GPU engine is an install choice next to Vulkan (Models › Inference engine, and
  Settings › Backend for installs). It's often much faster than Vulkan at reading prompts on Intel graphics; the
  Windows build is about 166 MB.
- **Faster replies with MTP**: some models have built-in multi-token prediction layers (`<arch>.nextn_predict_layers`
  in the GGUF header; unsloth's Qwen3.8-27B has one). They guess the next few tokens, and the model checks them in
  one pass over its weights, which helps most where speed is limited by memory reads (laptops, integrated GPUs). When
  a model has them, the engine supports `--spec-type draft-mtp` and **Settings › Engine › Faster replies with built-in
  prediction (MTP)** is on (the default), the model loads with it; My models marks these models **MTP**. A drafter
  downloaded with the model is used instead when there is one. If the model fails to load with MTP, it loads without,
  and the engine log says why. It's also off after a GPU failure, with the other safer settings. Measured 3 December
  2026 on the Core Ultra 7 155U laptop (Vulkan, integrated GPU), Qwen3.8-27B UD-Q8_K_XL, the same 128-token coding
  answer: 1.26 tokens/s without MTP, 2.97 tokens/s with it (2.4×; 74% of guesses accepted, about 3 tokens per pass).

### Chat

- Streaming replies, collapsible reasoning for thinking models with a reasoning-effort picker, and Markdown with code
  highlighting.
- Attach images (for vision models) and text files by picking or dropping them.
- Edit or retry an earlier message. Messages sent while the agent is working are queued for it.
- From the moment you send, the chat shows what the agent is doing ("Loading model…", "Thinking…") with the seconds
  it has taken, until the reply starts. A chat's first reply also explains, after 10 s, that it takes longer while the
  model reads its instructions and tools; later replies don't.
- Each reply shows its model and speed. When the latest one is slower than 3 tokens/s, it says what helps: Effort
  Off (no thinking first) or a smaller model from Start here.
- **Plan checklist**: on a task with several steps, an agent with tools lists its steps first and ticks them off as
  it goes (the `update_plan` tool). The chat pins the list above the message box: done steps struck through, the
  current one spinning, the rest waiting. It folds away when every step is done, and goes once you send another
  message; a stopped run keeps it, showing where the agent got to. The Agents page shows the current step. Not
  offered in Plan mode or repeating tasks. Each update is a model step, so on a slow computer it adds a few seconds.
- **Steps in plain words**: web steps read as a short story in the Working list and the tool cards: `Searching for
  "weather Chisinau"` → `Searched … · 8 results`, `Reading wttr.in` → `Read wttr.in · got it` or `wttr.in didn't
  work · error 404, moving on`, `You're in Chisinau, Moldova`. A page that answered with an error is marked failed.
  The full URL and result are still in the card when you open it.
- A **Chat / Code / Research** switch in the title bar starts a chat with the Assistant, Coder or Researcher agent.
- A **Session panel** beside the chat shows its context, connectors, outputs and background tasks.

### Agents

An agent is a system prompt, a set of tool groups, a temperature and, optionally, a dedicated model. Three are built
in: **Assistant** (images, web), **Coder** (files, shell, dev apps, web) and **Researcher** (web). Saved agents are
upgraded once when a new version gives the built-in ones new tools. New agents start with Web ticked.

**Finding what they need, with no setup**: agents look up what they don't know instead of saying they can't.

- Every agent with Web is told (in its system message, the same in every chat so the cache still applies) to work out
  what it's missing (where the user is, the time, weather, news, prices, versions, facts it isn't sure of), get it with
  its tools, and when it doesn't know where to look, search the web in plain words.
- If a reply still gives up ("I don't have access to real-time information", "I can't browse the internet", "I don't
  know your location", "as of my knowledge cutoff") without having looked anything up, the reply is dropped and the
  agent is told once to look it up; the chat shows "Looking it up…" and then the real answer. An agent without Web
  gets a note under such a reply saying to turn Web on.
- `get_location` (Web group, `location.rs`), in this order:
  1. the place typed in Settings › Agents › Your location;
  2. the computer's own location service, accurate to tens of metres: Windows Location (read through Windows
     PowerShell's `GeoCoordinateWatcher`; needs Settings › Privacy & security › Location on, with desktop apps
     allowed) or macOS Core Location (macOS asks once; the Info.plist text and the
     `com.apple.security.personal-information.location` entitlement in `macos.entitlements` are what make it ask).
     The position is named with OpenStreetMap's Nominatim, then BigDataCloud, after rounding it to about 1 km;
  3. the internet connection (ipwho.is, then ipapi.co, then geojs.io; no key), accurate to about the city; a VPN or
     company network shows its own exit point. The agent is told why the location service wasn't used (for example
     "Windows Location is turned off …").

  A location found is reused for 10 minutes. Settings' Detect button asks the same way. On the office laptop Windows
  Location is turned off for the whole machine (company policy), so it falls back to the internet, where all three
  services said the Boston / New York area.
- Each chat's context note gives the date, time zone, OS and the saved location; each user message ends with the local
  time it was sent (`[sent Wed 10 Dec 2026, 14:05]`), taken from the saved message so it never changes between steps.

Tool groups:

- **Workspace files**: list, read, search, write and edit, confined to the chat's workspace folder.
- **Shell commands**: PowerShell on Windows, `sh` on a Mac. Long-running commands (dev servers, builds, watchers) can
  run as background tasks that the agent reads and stops.
- **Web**: web search (DuckDuckGo with no key, or Serper, Brave, Tavily or SearXNG) and page fetch.
- **Images**: create pictures with the local image model.
- **MCP servers**: stdio and streamable HTTP.
- **Dev apps & builds**: list and open Visual Studio (Xcode on a Mac), VS Code and Unreal Engine (launcher installs
  and source builds). Unreal: generate project files, build, package and open the editor with the engine the project
  uses. Windows: build solutions and projects with MSBuild.

Working with agents:

- **Permission modes** per chat: Ask permissions (approve each file edit, command and MCP call), Accept edits,
  Plan mode (read-only investigation and a plan) and Auto. An agent set to auto-approve skips the prompts. A denial
  can carry a reason, which the agent sees.
- **Changes panel**: every file the agent changed in the chat, with a diff, and an undo for each change.
- **Project instructions**: agents read `AGENTS.md` and `CLAUDE.md` from the workspace.
- **Repeating tasks**: run a task every N seconds (at least 5). Each round's result is saved in the chat and appended
  to `agent-results.md` in the workspace (or `results/<chat id>.md` in the app's data folder without one). The agent
  keeps notes between rounds, and the task ends when you stop it, the agent calls `task_complete`, or three rounds in
  a row fail. Active tasks resume when the app starts.
- **Agent runs**: the Agents page lists every running, waiting-for-approval and finished run across chats.

### Images

- Installs stable-diffusion.cpp's `sd-server` the same way as the chat engine, and downloads a starter model bundle
  (Z-Image Turbo, full or small depending on memory) from Hugging Face.
- Generates with progress and cancel, and keeps a gallery with each picture's prompt and settings.
- **Words in pictures**: image models misspell words, can't write letters like ă, ș, ț or Cyrillic and garble longer
  text. Three fixes:
  - **Exact text** (Images page field, `text` on `generate_image`): written on the finished picture with a real
    system font (`textart.rs`; Segoe UI or Arial on Windows, Arial or Helvetica on a Mac, a CJK font when the text
    needs one), wrapped and sized to the picture, at the top, middle or bottom, outlined (readable anywhere), on a
    dark band or plain, in any colour. The model is asked to leave room for it and draw no text of its own. Always
    spelled right, any language the fonts cover. Saved with the picture, and "use again" brings it back.
  - **Prompt help**: agents are told to put titles, captions and non-English text in `text`, and to quote one to three
    English words that belong in the scene (`a sign that reads "OPEN"`); the Images page shows the same tip.
  - **Qwen-Image 2.1 Turbo** (More image models, about 12 GB): writes words inside the scene far better than Z-Image,
    in 8 steps, slower. Files: Comfy-Org's INT8 convrot Turbo weights (sd-server loads them directly), Qwen3-VL-8B
    Q4_K_M text encoder, the 2.1 VAE; recipe `qwen-image-21-turbo` (checked against this sd-server build). Agents use
    it automatically for prompts with quoted words when it's downloaded. Sides must be multiples of 32, so sizes like
    1280×720 are drawn slightly bigger and trimmed back. sd-server lists model files only when it starts, so a model
    downloaded while it ran was "unknown model or incorrect category" (seen with Qwen-Image on 11 December 2026);
    AlienLink now asks it to rescan (`POST /sdcpp/v1/models/refresh`) before every picture (ignored test
    `files_added_later_are_found_after_a_refresh` runs the real sd-server). **Non-commercial license** (Qwen Research License: research
    and evaluation only); its description and the Images page say so. Z-Image is Apache-2.0.
- **More image models** (15 December 2026, from the research in `docs/image-models.md`): **ERNIE Image Turbo**
  (Baidu, 8 steps, ~10.4 GB, Apache-2.0: text, posters and layouts, free for commercial use) and **FLUX.2 Klein 4B**
  (Black Forest Labs, 4 steps, ~8.5 GB, Apache-2.0: the fastest, for drafts). They share one FLUX.2 VAE file.
- **Agents choose the image model**: `generate_image` has a `model` option listing every model and what it's best
  at (from `best_for` in `images.rs`). Without one: Settings › Agents › Image model for agents, else automatic (ERNIE
  or Qwen-Image for prompts with quoted words, otherwise the first downloaded). Asking for one that isn't downloaded
  tells the agent which are.
- **Pictures survive page changes**: the picture being made lives in `src/lib/imageJob.ts`, outside the Images page,
  so leaving the page and coming back shows its progress, preview and result (before, the page forgot it while the
  engine kept working); the sidebar's Images entry shows a pulsing dot meanwhile. The page remembers the chosen model,
  and the description, seed, Leave out and Exact text fields keep what was typed until the app closes (`useDraft`).
- **Change a picture** (15 December 2026): the wand on a gallery picture, or "Change this picture" under the
  result, or "Change a picture from this computer…" (PNG, JPEG, WebP). The picture becomes the starting point
  instead of noise (sd-server's `init_image`), so the change rides on top of it, unlike reusing the seed, which draws
  it all again. **How much to change**: Add detail (strength 0.5), Small changes (0.7), Bigger changes (0.82), Redraw
  (0.95); fewer steps run the lower it is. First set at 0.3/0.5/0.7/0.9, which did almost nothing: the fast models
  pull a picture back to itself below about 0.7 (measured: 0.5 changed a picture by an average of 3 out of 255,
  0.7 added the described blue stripes keeping the layout (16), 0.95 drew it anew (48)). Changes should describe
  how it looks ("with blue stripes"), not give an instruction ("add blue stripes"): the model doesn't follow
  instructions. The **Changes** box holds just that, kept apart from the Description, and Change sends both. **Paint over a part** with the brush to change only that part
  (`mask_image`: white is redrawn, with a soft edge); nothing painted changes the whole picture. Drawn at the
  picture's own size up to one megapixel (`change_size`; 2K/4K pictures and big photos come back at about 1 MP).
  Pictures with Exact text keep a copy without it (`<id>.clean.png`), which a change starts from, and the text is
  written on again. The gallery records `changedFrom`. Checked with the real sd-server: a 512×512 picture with its
  right half painted kept the left half and redrew the right in 90 s. 2 Rust tests (sizes; painted area and what's
  sent). Not yet tried from the app's buttons. **Agents** change pictures through `generate_image`'s `change_image`
  ("last": the latest picture in the chat, attached or made; a gallery path from an earlier result, which uses its
  copy without Exact text; or any PNG/JPEG/WebP file) and `change_amount` (detail, small (default), big, redraw;
  `change_strength`). Their result names the saved path so they can change it again. Agents can't paint an area.
  Not yet tried with a chat model.
- **Change button** next to Generate: added 15 December 2026, removed 18 December 2026. It redrew the latest
  picture on top of itself with a how-much choice beside it. Changing a picture now starts from **Change this
  picture** on a result or gallery picture, or **Change a picture from this computer…**; the Changes box shows only
  then.
- **Make bigger** (15 December 2026): the enlarge icon on a gallery picture, or "Make bigger" under the result.
  Not a stretch: the picture is enlarged (Lanczos) to the new size, then redrawn there at a light strength, so the
  model draws real detail in at full size while the picture stays the same; the same as the second pass of a new
  2K/4K picture. New size: only sizes above the picture's own (Quick 768, Standard 1024, Large 1536, 2K, 4K long
  side; `bigger_size`, shape kept). New detail: Stay close (0.45), Add detail (0.55, `BIGGER_STRENGTH`), More new
  detail (0.65); not yet checked how these look. Agents: `change_image` with `size` standard, 2k or 4k (long side 1280, 2560, 3840). Pictures over
  2 MP unload the chat model first, like new 2K/4K ones. A good way to work: try ideas at Draft, then make the one
  you like bigger.
- **Stop works at any point** (15 December 2026): before, Stop only reached sd-server once it had the job, and
  sd-server only notices a cancel between drawing steps, so Stop pressed while the chat model unloaded, the engine
  started or a model loaded (minutes for Qwen-Image) did nothing. Now Stop is remembered and checked at each stage;
  sd-server gets 4 s (`STOP_GRACE`) to cancel, then it's ended, which also frees its memory (the next picture starts
  it again). The button shows "Stopping…", and a stopped picture isn't shown as an error. Not yet tried in the app.
- **Images page layout**: labelled fields; Shape and Size on one line, then Model; a 3-line description box; a
  running timer while a picture is made and "took X" afterwards. **More options** (a checkbox, remembered) shows
  Leave out, Exact text and Seed; hidden values aren't sent. Under the model picker, a line says what the chosen
  model can do, and the description's tip changes with it: quoted words in the scene only for models that draw text
  (`scene_text` in `images.rs`). Exact text and Seed work with every model. **Leave out on the fast models**: they
  run at CFG 1, where sd-server skips the negative prompt, so with Leave out filled in AlienLink sends guidance 2.0
  (`LEAVE_OUT_CFG`); each step then runs twice, about twice as slow, and the field's hint says so. Not yet checked
  how much it changes the pictures.
- **Memory check fixed** (15 December 2026): a picture on a small model took over 10 minutes because Gemma 4 26B
  (21.7 GB file, 23.5 GB in use) and Z-Image small (6.2 GB files, 10.4 GB in use) were both loaded and filled 35.6 of
  the iGPU's 36.2 GB. The check compared file sizes; it now counts measured use (chat file × 1.15, image files × 1.7,
  plus 3 GB), so that pair unloads the chat model first (`too_big_together`, with a test for that case).
- **Integrated GPU speed fix** (15 December 2026): with no chat model loaded and 35 GB free, Z-Image small still took
  about 170 s a step at 1024×1024 (25 minutes a picture), switching between the GPU and 5–7 busy CPU cores. Not
  memory: the Intel GPU takes only so much in one piece, and two things at 1024×1024 were bigger, so sd-server ran
  them on the processor: the attention table (4 GB, every step) and the VAE decode's working data (7.4 GB).
  sd-server's automatic choice turns flash attention off after testing a tiny case. Now sd-server starts with
  `--flash-attn on` (read as `--attn-type flash` by newer builds; older ones such as master-1141 only know
  `--flash-attn`) and every picture is decoded in tiles. Measured with `sd-cli` (1 step, 1024×1024): drawing
  153 → 84 s, finishing 219 → 59 s, CPU time 1,260 → 61 s. At 512×512 neither changed anything; an 8-bit model
  was slower (45 vs 23 s) and decoding on the CPU too (32 vs 22 s). A full 8-step picture is still about 12 minutes
  on this laptop (Core Ultra 7 155U: 4 Xe cores, no matrix units, for a 6-billion-parameter model); smaller sizes
  or FLUX.2 Klein 4B (4 steps) are much quicker. Not yet timed in the app.
- **Delete forever**: the Images page's Image models list can delete a model's files for good (not to the Recycle
  Bin or Trash), keeping files another downloaded model shares; chat models on the Models page always worked this
  way, and now say so.
- **Shapes and sizes**: Square, Portrait, Landscape, Wide 16:9 (1280×720) and Ultra-wide 21:9 (1536×640), each
  at **Draft** (half of each side: 512×512 square, 416×608, 608×416, 640×368, 768×320; about 4× faster than
  Standard, for trying ideas; agents can ask for `draft`), **Quick** (the default since 15 December 2026: three quarters of each side, 768×768 square, 624×912,
  912×624, 960×544, 1152×480; about twice as fast, for integrated GPUs; it replaced the Small square shape; agents
  get it too unless they ask for more; `draw_size`/`quick_size` in `images.rs`, `drawSize` on the page),
  **Standard** (the model's own ~1 MP), **2K** (long side 2560) or **4K** (long side 3840: 3840×2160 wide,
  3840×1600 ultra-wide). 2K and 4K are drawn at the standard size, then sd-server's hires fix enlarges them (Lanczos)
  and runs a lighter second pass at full size (denoising 0.4) that adds detail; VAE decoding works in tiles. Asking
  the model for 4K directly would be slow and repeat the subject. A 2K/4K picture always unloads the chat model first
  (its second pass needs gigabytes of working memory). Agents get the same through `generate_image`'s `size` and the
  `ultrawide` aspect. The size table is `base_size`/`target_size` in `images.rs`, mirrored on the Images page; 2 Rust
  tests, and the page's sizes checked against them. Not yet run with the real image model, so how long 4K takes on the
  laptop isn't known.
- On a Mac the GPU memory is shared with the chat model, so generating can unload the chat model when both don't fit.
  `sd-server` drops its weights after five idle minutes.

### Connectors

One-click MCP setups on the Connectors page:

| Connector | What it does |
| --- | --- |
| Blender | build and edit 3D scenes; installs the add-on and offers a Blender Artist agent |
| GIMP | open, edit and export images; installs the plug-in and offers a GIMP Editor agent |
| Filesystem | read and write files in folders you choose |
| Fetch | fetch web pages as Markdown |
| Git | inspect history, diffs and branches of a repository |
| Browser (Playwright) | drive a real web browser |

Connectors run through `uvx` or `npx`. AlienLink can install its own Node.js into `~/.alienlink/node` without admin
rights and without touching a Node you installed yourself.

### Environment

The Environment page shows hardware (GPUs and memory), the engine, storage, developer runtimes and the creative apps
that connectors can drive.

## Status

Last reviewed 2 December 2026, from a read of the code. Tick items off here as they land.

The GitHub repository is `alienlink/alienlink-desktop` (16 December 2026). The build workflow
(`.github/workflows/build.yml`, converted from the earlier Azure Pipelines file) is ready but hasn't run yet.

Last local check (2 December 2026, Windows 11, Rust 1.100.1, Node 24.23.0): `npm run build` passes, the first
`cargo build` takes about 6½ minutes with no warnings, and `npm run tauri dev` opens the app. `cargo test --lib`:
98 passed, 16 ignored, with both a short (8.3) and a long `%TEMP%` path. `npm run tauri build` with the pipeline's
settings (`CI=true`, `CARGO_INCREMENTAL=0`, thin LTO, 16 codegen units) built both installers in about 6 minutes with
no warnings: `src-tauri\target\release\bundle\nsis\AlienLink_0.1.0_x64-setup.exe` (4.2 MB) and
`bundle\msi\AlienLink_0.1.0_x64_en-US.msi` (5.8 MB).

### Done

- [x] Words in pictures (11 December 2026): exact text written with a real font, prompt help for agents and the
  Images page, Qwen-Image 2.1 Turbo as an optional model, and a More image models list once set up. 6 new Rust tests
  (text placement, Romanian and Cyrillic letters, wrapping, trimming, Qwen sizes and prompt, quoted-word detection)
  and a rendered sample checked by eye. Qwen-Image not yet downloaded or run here; the overlay not yet seen in the app
- [x] 15 December 2026: ERNIE Image Turbo and FLUX.2 Klein 4B, agents choosing the image model, pictures and form
  fields that survive page changes, Delete forever for image models, the Images page layout and More options, the
  memory-check fix, and loading the last used model at start (nothing after a crash). `cargo test --lib`: 132
  passed, 18 ignored; `npm run build` passes. Not yet tried in the app: ERNIE and FLUX.2 Klein pictures, the memory
  fix with both models, Delete forever, and the start-up behaviour. The installers and zip from 11 December don't
  have these changes
- [x] 2K/4K and ultra-wide pictures, External engine (Strata, LM Studio, Ollama), Answers labels and filter, Recent
  delete buttons (10–11 December 2026); see the features above
- [x] Fixed: switching models didn't wait for the old one to leave memory. Loading a model ended the running
  llama-server and started the new one at once, while Windows could still be freeing the old one's memory; on a laptop
  whose GPU shares RAM, both big models could be in memory together for a moment (the situation that froze this
  laptop before). The same was true when the image model made room for a chat model and the other way round, and the
  speed test only slept 2 s. Now every stopped llama-server and sd-server is kept until it has really exited, and
  every load (chat model, image model, speed test) waits for that first (up to 15 s each). The speed test also holds
  the engine's start lock, so a chat that starts meanwhile waits for the test instead of loading a second copy
  (10 December 2026; 2 unit tests with real processes; not yet watched in the app with two models)
- [x] Location from the computer's own location service (10 December 2026): Windows Location and macOS Core
  Location, named with OpenStreetMap, before the internet lookup. 4 unit tests (Windows answers, place naming,
  internet services, what the agent is told). Mac: the shipped Core Location code was compile-checked for
  `aarch64-apple-darwin` with warnings as errors (a scratch crate with only the objc2 crates, since the whole app
  can't be built for a Mac here); the permission prompt itself is untested without a Mac. Windows: the code path for
  "Location turned off" was seen on the office laptop
- [x] Agents find what they need by themselves (10 December 2026): a "find what you need yourself" rule for agents
  with Web, a one-time retry when a reply gives up without looking, `get_location` (from Settings or the internet
  connection, no setup), time zone, OS and send times in the prompt, Web for the Coder (agent upgrade v4) and for new
  agents, and web steps told in plain words in the Working list and tool cards. 8 new Rust unit tests (refusal
  detector on 11 give-ups and 7 ordinary answers, location parsing of all three services, context note, upgrade); the
  three location services were checked live. Not yet seen with a real model in the app
- [x] Installers rebuilt 11 December 2026 (pipeline settings: thin LTO, 16 codegen units; no warnings), the last time
  after the words-in-pictures work: `AlienLink_0.1.0_x64-setup.exe` and `AlienLink_0.1.0_x64_en-US.msi`, copied with
  the source zip to `source\repos` for moving to another PC. Not installed or run from the
  installer yet; unsigned, so Windows SmartScreen may warn
- [x] First build on the office laptop (10 December 2026, Rust 1.100.1, Node 26.15.0): `npm run build` passes,
  `cargo test --lib` 102 passed / 16 ignored with no warnings, `npm run tauri dev` opens the app
- [x] llama.cpp engine install, start/stop, health checks, backend detection
- [x] Hugging Face search, quant picker, downloads with resume, split GGUFs, vision projectors
- [x] Download speed and time left for every download (added 2 December 2026; unit tests, and checked on a real
  download)
- [x] Start here (a picked first model and coding model, with a chosen build) and Suggested for coding in Discover and
  the empty Library (added 2 December 2026; type check passes, picks checked against Hugging Face's file lists for
  this PC: Qwen3 8B Q4_K_M, 4.7 GB, and Qwen3-Coder-Next UD-IQ4_XS, 35.8 GB). Start here reads only each repo's
  file list (`hf_files` with `light`), not every build's header: about 1 request instead of ~40 for Qwen3-Coder-Next
- [x] Checked on a real download: Qwen3.8-27B UD-Q8_K_XL (29.3 GB) resumed across several restarts by itself and
  matched Hugging Face's SHA-256 when it finished (2 December 2026)
- [x] Trusted publisher badge and "Trusted publishers only" filter in Discover (added 2 December 2026; type check
  passes, not yet checked in the app)
- [x] SHA-256 check of every Hugging Face and GitHub download, Verified badge in the Library (added 2 December
  2026; unit tests, plus a network test on a real Hugging Face file: whole, resumed, and with a wrong checksum)
- [x] Auto-resume of unfinished model downloads on start, retries after a dropped connection, Try again button
  (added 2 December 2026; unit tests, and a real 31 GB download resumed by itself after a restart. Try again not
  yet seen in the app)
- [x] Add GGUF models from this PC: file picker and drag-and-drop on the Models page, hard link on the same drive,
  copy with progress otherwise, split parts and vision file brought along (added 2 December 2026; 6 unit tests and
  type check pass, not yet tried in the app)
- [x] Mac support checked for this round's features (3 December 2026), by reading the code, since there is no Mac
  here: the memory guard uses macOS's GPU share of RAM first and reads Metal's `--list-devices` line the same way;
  Find the fastest settings, MTP, Flash attention and prompt batch work on Metal, and the Metal safety fallbacks
  still come after the user's options; SYCL and the NVIDIA notice only show on Windows; the import, the safe engine
  swap and the new tests have no Windows-only paths. The pipeline now also runs the Rust tests on a Mac (MacTests
  job) before building the Mac app. Not run yet: no Mac and no pipeline connection here
- [x] Popular-model presets for search: chips under the Models search box (Qwen, DeepSeek, Gemma, Llama, Mistral,
  GPT-OSS, Phi, GLM, Coding) run a Hugging Face search for that family, sorted by downloads, with a short note on
  each when you point at it, and Clear goes back to the suggestions. Each search was checked to return that family's
  models (added 3 December 2026; type check passes, not yet tried in the app)
- [x] Model size in the model menus: the chat's model menu shows each model's size on disk next to its quant (the
  whole set for split models), the loaded model's size, and the size in the button's tooltip; an agent's Model
  dropdown shows it too (added 3 December 2026; type check passes, not yet tried in the app)
- [x] Time tracking and a live step list in the chat. Each reply step saves when it started and how long the engine
  read the prompt and wrote (`started_at`, `prompt_ms`, `gen_ms` from llama-server's timings), and shows under it
  when it finished, how long it took and the reading and writing times; the last step of an answer also shows the
  whole answer's time. While the agent works, a "Working" list above the message box shows each step (thinking, each
  tool call) with its time and a running timer on the current one, whether or not the model writes a plan. Found
  with it: asked "what's the weather in Chisinau?", Qwen3 8B on the laptop thought 810 tokens (about 2 minutes at
  7.2 tokens/s) before searching for the city's coordinates, which the weather source it was given needed. Now
  agents get the weather by city name in one fetch (wttr.in), and with the default or medium effort thinking per
  step is kept to about 45 seconds at the chat's measured speed (324 tokens at 7.2 tokens/s; High is unchanged)
  (3 December 2026; unit tests, type check passes; not yet seen in the app)
- [x] The built-in Assistant can search the web (web_search, web_fetch) and its prompt says to look up current
  information (weather, news, prices) instead of saying it can't. Before, only the Researcher could, so asking the
  Assistant for the weather or to "search internet" got "I don't have web access". Saved agents get it once through
  agent upgrade v3 (their prompt and description too, if unchanged). The Chat / Code / Research switch places the
  built-in agents by their id, so the Assistant stays under Chat. "Find the fastest settings" now names the chat
  that's busy when it refuses (3 December 2026; unit test, type check passes)
- [x] Fixed: after switching to the Intel SYCL engine, the PC froze when the 31 GB Qwen3.8-27B loaded, and again at
  the next start, when AlienLink loaded it by itself (3 December 2026, 10:47 and about 10:55; Vulkan runs the same
  model fine). Meanwhile the engine list on the Models page went back to "Auto (vulkan)" after every install, so it
  looked as if Vulkan were installed. Now: the list shows the installed engine ("Auto" reads "Auto: best for this
  PC"); SYCL is marked experimental with a warning; and a load guard notes each model load in `engine/loading.json`
  until it ends. A load that froze the computer never ends, so at the next start AlienLink doesn't load the model by
  itself and says what happened instead. Recovery on the laptop: "Load default model when AlienLink starts" was turned
  off by hand (the settings file has a backup, `settings.json.before-sycl-freeze`), and Vulkan has to be reinstalled
  from the Models page (1 unit test for the guard; type check passes)
- [x] Fixed: reinstalling the engine (for example switching to Intel SYCL) failed with "couldn't remove the old
  engine (is llama-server still running?): Access is denied. (os error 5)" while a model was loaded. The installer
  only asked llama-server to stop, then deleted its folder at once, and Windows refuses to delete a running
  program's files; a delete cut short could also have left no working engine. Now the new build is unpacked next to
  the old one first, llama-server is stopped and waited for (and any other process running from that folder ended),
  then the old folder is moved aside, which Windows allows even while a program runs from it, the new one moved into
  place, and the old one deleted (or on the next install, if a file is still held). If anything fails, the old engine
  stays as it was. The image engine's installer works the same way now (fixed 3 December 2026; 3 unit tests, and an
  ignored test that runs a program from the folder: deleting fails with os error 5, moving aside works)
- [x] Find the fastest settings (GPU vs CPU and thread counts, measured with MTP), a warm-up after a model loads, a
  cache-friendly prompt (chat-specific parts in a `<context>` note on the first message), and Intel SYCL as an engine
  choice (added 3 December 2026; 7 new Rust unit tests. Measured on the laptop with Qwen3.8-27B Q8: a new chat reused
  2,081 of the warm-up's 2,116 tokens, 16 s instead of 169 s; the button's own measurement, run as a test, read 12.6
  and wrote 2.89 tokens/s on the GPU with MTP against 10.5 and 2.29 on the CPU with 10 threads, so it keeps the GPU.
  A first version used `llama-bench`, which can't run MTP, and would have picked the CPU at half the speed. In the
  0.1.0 installers rebuilt 3 December, 10:34. Not yet seen in the app; SYCL not yet tried)
- [x] Reply style (presets, the model's recommended values, custom sliders) and engine options as choices, with live
  checks of extra llama-server arguments (added 3 December 2026; 3 Rust unit tests, type check passes; in the 0.1.0
  installers rebuilt 3 December, 09:23, with the freeze fix; not yet seen in the app)
- [x] Fixed: the whole PC froze (hard reset needed) with the chat model and the image model loaded together on an
  integrated GPU. AlienLink only kept them from overfilling shared GPU memory on a Mac, where it knows the GPU's share
  of RAM. It now asks llama.cpp (`--list-devices`) everywhere else: on the Core Ultra 7 155U laptop the Intel GPU may
  use 36.2 GB of the 64 GB, and the 31 GB Qwen3.8-27B plus the 10 GB image model don't fit, so loading one unloads
  the other (fixed 3 December 2026; unit tests. Not reproduced on purpose, since it freezes the PC)
- [x] MTP (multi-token prediction) for models that have it, with an on/off checkbox in Settings › Engine and an MTP
  tag in My models (added 3 December 2026; header test, and measured on the real model: 1.26 → 2.97 tokens/s. The
  checkbox and tag type-check but haven't been seen in the app yet; in the 0.1.0 installers rebuilt 3 December, 08:51)
- [x] Plan checklist in the chat: `update_plan` tool, pinned list above the message box, compact Plan card in the
  transcript, current step on the Agents page (added 2 December 2026; 3 Rust unit tests, the frontend's plan reading
  checked with Node, type check passes; in the 0.1.0 installers rebuilt at 13:20; not yet seen with a real model)
- [x] Fixed: after sending a chat's first message nothing showed for 30–40 s. The backend cleared the status once the
  model was ready, which hid "Thinking…" while the model read the prompt. It now says "Thinking…" until the reply
  starts, with a seconds counter (fixed 2 December 2026; not yet checked in the app)
- [x] Fixed: ending leftover engine processes missed them when the path used short 8.3 names (such as
  `C:\Users\LONGNA~1\...`), which also failed `engine::tests::end_leftovers_only_touches_the_engine_folder`
- [x] Model fit labels, automatic context size, 8-bit KV cache, Mac GPU memory limit
- [x] Streaming chat with reasoning, Markdown, image and text attachments, edit and retry, queued messages
- [x] Agents with six tool groups and three built-in agents
- [x] Permission modes, approvals with reasons, Changes panel with undo
- [x] Background tasks and the Session panel
- [x] Repeating tasks with notes, results files and resume on startup
- [x] Agent runs dashboard
- [x] MCP client (stdio and streamable HTTP) and six connector presets
- [x] Private Node.js install for `npx` connectors
- [x] Local image generation with a gallery
- [x] Developer apps: Visual Studio, VS Code, Xcode, Unreal Engine and MSBuild
- [x] Environment page
- [x] GitHub Actions workflow (`.github/workflows/build.yml`, was `azure-pipelines.yml`): test jobs on Windows and
  macOS (type check and Rust tests), then installers for Windows (`.exe`, `.msi`) and macOS (universal `.dmg`), built
  only when the tests pass. Written but not run yet.
- [x] Rust unit tests: 126 in `agent`, `apps`, `download`, `engine`, `environment`, `fit`, `images`, `import`,
  `models`, `runs`, `schedule`, `store`, `tasks`, `tools` and `tune`. 16 are ignored by default because they need real
  installs, model files or the network.

### Open items

- [ ] Push to GitHub and confirm the workflow's test jobs and both installer jobs pass on the first run.
- [ ] There are no frontend tests.
- [ ] The Intel SYCL engine froze the laptop when loading Qwen3.8-27B Q8 (31 GB); why isn't known (it reports the
  same 36 GB of GPU memory as Vulkan). It might still help reading prompts (about 13-14 tokens/s on the integrated GPU
  and the CPU alike) with a smaller model. Only try it with a small model, with the load guard in place.
- [ ] Speed on laptops without a GPU. Measured 2 December 2026 on an Intel Core Ultra 7 155U (integrated graphics,
  64 GB DDR5-5600): Qwen3.8-27B UD-Q8_K_XL writes 1.1 tokens/s, as expected when every token reads the 31 GB model
  (about 33 GB/s). MTP raised that to 2.97 tokens/s (3 December 2026, see Faster replies with MTP). Measured the
  same day with `llama-bench` (512-token prompt, 32 tokens written, no MTP): integrated GPU reads 14.0 and writes 1.23
  tokens/s; CPU with 12 threads 13.1 and 1.35, 10 threads 12.8 and 1.40, 6 threads 13.4 and 1.06; a 2048 prompt
  batch on the GPU read no faster (13.3). With MTP the CPU (10 threads) wrote only 1.48 tokens/s against the GPU's
  2.97, and guessing 4 or 5 tokens ahead instead of 3 was slower (1.38, 1.41). So the GPU with MTP stays the default
  here. Model choice matters most (Qwen3 8B Q4_K_M about 6-7 tokens/s; Qwen3-Coder-Next about 8-15, estimated). Still
  to do: show an expected speed before download, worked out from the speeds measured on this computer.
- [ ] The suggestion lists are fixed in code. Review them when new models come out (Kimi K3.1 Pro and DeepSeek V4 Pro
  are left out until a trusted publisher has GGUF builds), and consider suggestions for other uses than coding.
- [ ] Node.js downloads aren't checked yet (its checksums are in a separate `SHASUMS256.txt`), and files downloaded
  before the checksum check existed have no Verified badge.
- [ ] Downloads use one connection per file. Several connections per file (range requests, like Hugging Face's own
  tools) would help on links where each connection is slow. Measured on 2 December 2026 over 146 Mbps Wi-Fi to
  Hugging Face's CDN: 1 connection 8–10 MB/s, 4 connections 11 MB/s, so there the Wi-Fi was the limit.
- [ ] macOS signing and notarization aren't set up. Add the `APPLE_*` secret pipeline variables (see below) so macOS
  stops warning that the developer can't be verified.
- [ ] No Linux build. Some code already handles Linux (Unreal's `Install.ini`, process groups), but the pipeline
  doesn't build it and it hasn't been tried.
- [ ] No changelog. Until there's Git history, this list is the only record of what changed.
- [ ] Added models can't stay where they are on another drive: they're copied (same drive: linked). Pointing the
  library at an outside folder without copying (as LM Studio's folder) would need a list of outside model paths.
  Changing the models folder in Settings is the way to use a whole folder in place today.

### Known limitations

- Image generation on a Mac needs macOS 26 or newer: stable-diffusion.cpp's Mac builds with the server API AlienLink
  uses are built for macOS 26.
- On a Mac there's no dedicated Xcode build tool. `list_apps` reports the `xcodebuild` path and agents run it through
  the shell.
- The Unreal and MSBuild end-to-end tests are ignored by default: they need real installs (see `apps.rs`).
- On a computer whose GPU shares RAM (integrated graphics), a big model nearly fills the GPU's share: Qwen3.8-27B Q8
  (31 GB) takes most of the 36 GB this laptop's Intel GPU may use. AlienLink keeps its own chat and image models from
  overfilling it, but other programs that use the GPU heavily at the same time (another llama.cpp, games, video
  editing) can still make Windows stall. A smaller model leaves more room.
- Running a second copy of a big model outside AlienLink (for example a test `llama-server` on the same file) while
  the app has it loaded froze this laptop on 3 December 2026. Close AlienLink first.

## Development

Prerequisites: Rust (stable), Node 20+, and the platform's Tauri prerequisites (on Windows: MSVC build tools and WebView2).

```powershell
npm install
npm run tauri dev
```

On first launch, open **Models**, install the engine, then download a model from the **Discover** tab.
On Windows you can also double-click `dev.cmd`.

### Moving to another PC

The project travels as a zip of this folder without `node_modules`, `dist` and `src-tauri\target` (all rebuilt;
about 2 MB instead of ~9 GB). On the new Windows PC:

1. Install the tools (what this laptop has as of 11 December 2026):
   - Rust: `winget install --id Rustlang.Rustup -e` (stable toolchain; 1.100.1 here)
   - Node.js LTS: `winget install --id OpenJS.NodeJS.LTS -e` (26.15 here)
   - Visual Studio 2022+ or the Build Tools with **Desktop development with C++** (MSVC and the Windows SDK)
   - WebView2 (already part of Windows 11)
2. Unzip, open a new terminal in the folder (so PATH has Rust and Node), then `npm install` and `npm run tauri dev`.
   The first build takes about 7 minutes.
3. Optional, to keep models, chats, agents and settings: copy `%APPDATA%\net.alienlink.desktop` from the old PC (it
   holds the downloaded models, tens of GB; without it the app starts fresh and models are downloaded again). On a
   Mac it's `~/Library/Application Support/net.alienlink.desktop`.

Location, engines and memory differ per computer: Windows Location may be on there, and the GPU and its memory
decide which models fit (the Models page re-checks).

Rust tests:

```powershell
cd src-tauri
cargo test --lib
```

The tests that need real Visual Studio or Unreal installs are ignored by default. Run them with
`cargo test --lib apps::e2e -- --ignored --nocapture --test-threads=1` (they use throwaway projects in
`$ALIENLINK_TEST_ROOT`), or print what this machine has with `cargo test --lib apps::local -- --ignored --nocapture`.

## Building installers

`.github/workflows/build.yml` (GitHub Actions) tests the app and then builds both platforms on every push to `main`.
Pull requests run only the tests; **Actions › Build › Run workflow** starts it by hand.

| Job | Output (artifact on the run's page) |
| --- | --- |
| `tests` (`windows-latest`) | none: type check, frontend build and `cargo test --lib`; the installer jobs wait for it |
| `mac-tests` (`macos-latest`) | none: `cargo test --lib` on a Mac, where the macOS-only code (Metal, the GPU's share of RAM) is compiled and tested; the Mac app waits for it |
| `windows` (`windows-latest`) | `AlienLink-windows`: NSIS `.exe` and `.msi` |
| `macos` (`macos-latest`) | `AlienLink-macos`: universal `.dmg` (Apple Silicon + Intel) |
| `release` (`ubuntu-latest`) | only for a version tag: a draft release with the installers and `SHA256SUMS.txt` |

Nothing to set up: GitHub runs it once the file is pushed. Actions is free for public repositories (Windows and macOS
runners included); private ones get a monthly allowance, with macOS minutes counted 10 times. Rust and npm downloads
are cached between runs (`Swatinem/rust-cache`, `setup-node`'s npm cache).

The Mac app is ad-hoc signed, so macOS says it can't check the app: **System Settings › Privacy & Security › Open
Anyway** (right-click › Open stopped working in macOS 15), or run `xattr -cr /Applications/AlienLink.app`. To sign and
notarize, add these repository secrets (Settings › Secrets and variables › Actions) from an Apple Developer account:
`APPLE_CERTIFICATE`, `APPLE_CERTIFICATE_PASSWORD`, `APPLE_SIGNING_IDENTITY`, `APPLE_ID`, `APPLE_PASSWORD`,
`APPLE_TEAM_ID`.

Locally: `npm run tauri build` (Windows), or `npm run tauri build -- --target universal-apple-darwin` on a Mac.
Mac-only window settings live in `src-tauri/tauri.macos.conf.json`.

### Making a release

1. Set the new version in `package.json`, `src-tauri/tauri.conf.json` and `src-tauri/Cargo.toml`. Use plain numbers
   (`0.2.0`): the `.msi` installer doesn't accept names like `0.2.0-beta`.
2. Write what's new in `docs/RELEASE_NOTES.md`. It becomes the text of the release.
3. Commit, push to `main` and wait for the build to pass.
4. Tag that commit and push the tag: `git tag v0.2.0`, then `git push origin v0.2.0`. The build stops at once if the
   tag doesn't match the version (`.github/check-version.cjs`).
5. The workflow makes a **draft** release. Install and try each file from it, then click **Publish release** on GitHub.

## Layout

Backend (`src-tauri/src`):

| Path | What |
| --- | --- |
| `lib.rs` | Tauri commands and app startup/shutdown |
| `state.rs` | shared app state and data folders |
| `settings.rs` | settings file |
| `engine.rs` | llama.cpp install, start/stop, health checks |
| `tune.rs` | Find the fastest settings: llama-bench on the GPU and the CPU, keeps the fastest |
| `models.rs` | Hugging Face search/files, downloads, local library, vision projectors |
| `download.rs` | resumable downloads with progress, speed and SHA-256 checks |
| `import.rs` | adding GGUF files from this computer (hard link or copy, split parts, vision file) |
| `fit.rs` | GGUF header reading, GPU memory budget, context sizing, Mac GPU limit |
| `agent.rs` | agent loop: streaming, tool calls, approvals, queued messages |
| `tools.rs` | built-in tools and workspace sandboxing |
| `location.rs` | where the user is: Windows Location / macOS Core Location, else the internet address |
| `tasks.rs` | background shell tasks |
| `runs.rs` | registry of agent runs for the Agents page |
| `schedule.rs` | repeating tasks |
| `mcp.rs` | MCP client (stdio + HTTP) |
| `apps.rs` | developer app detection, launching, Unreal and MSBuild commands |
| `images.rs` | stable-diffusion.cpp install, model bundles, generation, gallery |
| `environment.rs` | Environment page info and connector setup commands |
| `node.rs` | private Node.js install for connectors |
| `store.rs` | conversations, attachments, file changes and agent profiles (JSON files) |
| `util.rs` | atomic JSON writes, PATH lookup, tying child processes to the app |
| `error.rs` | command error type |

Frontend (`src`):

| Path | What |
| --- | --- |
| `pages/*` | Chat, Models, Images, Agents (with `AgentRuns`), Connectors, Environment, Settings |
| `components/chat/*` | composer, pickers, tool call cards, Changes and Session panels, attachments |
| `lib/api.ts` | typed wrappers for the Tauri commands |
| `lib/turns.ts` | live state of running agent turns |
| `lib/runs.ts` | agent runs list |
| `lib/assess.ts` | checks a model before download: fit, speed, quality, disk space |
| `lib/publishers.ts` | trusted Hugging Face publishers for the Discover badge and filter |
| `lib/suggestions.ts` | Start here and Suggested for coding picks, and how a build is chosen |
| `lib/plan.ts` | reads an agent's plan (`update_plan` calls) for the checklist above the message box |

App data (models, engines, chats, agents, settings) lives in `%APPDATA%\net.alienlink.desktop` on Windows and
`~/Library/Application Support/net.alienlink.desktop` on a Mac.
