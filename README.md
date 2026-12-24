<p align="center">
  <img src="src-tauri/icons/128x128@2x.png" width="112" alt="AlienLink logo">
</p>

<h1 align="center">AlienLink</h1>

<p align="center">
  <b>Local AI on your own computer: chat, agents and pictures, with nothing sent to the cloud.</b><br>
  One desktop app that finds, downloads and runs open models for you on Windows and macOS.
</p>

<p align="center">
  <a href="https://github.com/alienlink/alienlink-desktop/releases/latest"><img alt="Download for Windows" src="https://img.shields.io/badge/Download%20for%20Windows-1F883D?style=for-the-badge" height="36"></a>
  &nbsp;
  <a href="https://github.com/alienlink/alienlink-desktop/releases/latest"><img alt="Download for macOS" src="https://img.shields.io/badge/Download%20for%20macOS-1F883D?style=for-the-badge" height="36"></a>
  <br>
  <sub>Free and open source · <a href="#download">Which file do I need?</a></sub>
</p>

<p align="center">
  <img alt="Windows" src="https://img.shields.io/badge/Windows-10%20%7C%2011-0078D6?logo=windows">
  <img alt="macOS" src="https://img.shields.io/badge/macOS-Apple%20Silicon%20%7C%20Intel-000000?logo=apple">
  <img alt="Tauri 2" src="https://img.shields.io/badge/Tauri-2-24C8DB?logo=tauri">
  <img alt="Rust" src="https://img.shields.io/badge/Rust-backend-B7410E?logo=rust">
  <img alt="React" src="https://img.shields.io/badge/React-UI-61DAFB?logo=react">
  <img alt="Version" src="https://img.shields.io/badge/version-0.1.0-6E56CF">
  <img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-blue">
</p>

<p align="center">
  <img src="docs/screenshots/images.png" width="860" alt="AlienLink: making a picture on your own computer">
</p>

## Why AlienLink

- **Private by default, cloud when you choose.** Models run on your machine through
  [llama.cpp](https://github.com/ggml-org/llama.cpp) and
  [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp). Your chats, files and pictures stay on
  your computer, unless you switch chats to ChatGPT, Claude, Gemini or another cloud service with your own key.
- **No setup.** AlienLink installs the right engine for your hardware (Metal, CUDA, Vulkan or CPU), suggests models
  that fit your memory, and downloads them with checks, resume and progress.
- **Agents that do the work.** Built-in agents read and write files, run commands, search the web, find your
  location and make pictures, showing each step in plain words as they go.
- **Pictures too.** Make, change and enlarge images with local models: paint over a part to redraw it, or make a
  draft bigger with new detail instead of just stretching it.
- **Fits your computer.** Every model is checked against your GPU and memory before you download it, and the app keeps
  chat and image models from overfilling a shared GPU.

## Three modes, one switch

The **Chat / Code / Research** switch in the title bar starts a chat with the right agent:

| Mode | Agent | What it's for | Tools |
| --- | --- | --- | --- |
| 💬 **Chat** | Assistant | Everyday questions, writing and ideas; looks things up on the web and makes pictures when you ask | Web, Images |
| 🛠️ **Code** | Coder | Writing and fixing code in a project folder you choose: reads files before editing, makes focused changes, runs commands and builds to check its work, and tells you what it changed | Files, Shell, Dev apps & builds, Web |
| 🔭 **Research** | Researcher | Finding accurate, current information: searches the web, reads the pages and cites the URLs it used | Web |

Every mode can attach images and files, show its plan and steps as it works, and ask before it changes anything.
You can also make your own agents with any mix of tools, a model and a temperature.

## Highlights

| | |
| --- | --- |
| 💬 **Chat** | Streaming replies, reasoning you can fold away, Markdown with code highlighting, images and text files as attachments, edit and retry. |
| 🤖 **Agents** | Assistant, Coder and Researcher built in, or make your own: tools, model, temperature and permissions per agent. |
| 🧭 **Look it up themselves** | Agents find what they're missing (time, place, weather, prices, facts) with web search and the computer's location service instead of saying "I can't". |
| 📦 **Model library** | Search Hugging Face, see what fits your machine, download with SHA-256 checks and automatic resume, or add GGUF files you already have. |
| 🏷️ **Know what you get** | Labels for trusted publishers and for how a model answers: Safety-tuned, Uncensored, Fewer refusals, Base model. |
| 🎨 **Images** | Z-Image, ERNIE Image, FLUX.2 Klein and Qwen-Image; sizes from Draft to 4K and ultra-wide; exact text written with a real font in any language. |
| 🖌️ **Change and enlarge** | Change a finished picture (or one from your computer), paint the area to redraw, or make it bigger with new detail. |
| 🔌 **Connectors** | One-click MCP setups for Blender, GIMP, files, web pages, Git and a real browser, plus any MCP server you add. |
| ⚡ **Speed tools** | Finds the fastest engine settings for your hardware, warms models up, keeps prompts cache-friendly, and supports faster replies with MTP. |
| ☁️ **Cloud AI when you want it** | Switch chats and agents to ChatGPT, Claude, Gemini, OpenRouter, Mistral, Groq, xAI or DeepSeek with your own API key, kept in the system's credential store, with backup services that take over when one runs out of quota. Off by default. |
| 🔗 **Bring your own engine** | Use LM Studio, Ollama, Strata or any OpenAI-compatible server instead of the built-in engine. |

## Screenshots

<table>
  <tr>
    <td width="50%"><img src="docs/screenshots/discover.png" alt="Discover: a model downloading with progress, speed and time left"><br><sub><b>Discover</b>: only the builds that run on this PC, Trusted and answer labels, downloads with speed and time left</sub></td>
    <td width="50%"><img src="docs/screenshots/models.png" alt="Models: your library with Verified, Uncensored and MTP labels"><br><sub><b>My Models</b>: your library, verified downloads, labels and one-click loading</sub></td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/screenshots/agents.png" alt="Agents: start an agent on a task"><br><sub><b>Agents</b>: start an agent on a task and follow every run</sub></td>
    <td width="50%"><img src="docs/screenshots/connectors.png" alt="Connectors: one-click MCP setups"><br><sub><b>Connectors</b>: Blender, GIMP, Git, a browser and more in one click</sub></td>
  </tr>
</table>

## Features

### Chat

- Streaming replies with the model's speed under each one, and collapsible reasoning for thinking models with an
  effort picker.
- Attach images (for vision models) and text files by picking or dropping them; edit or retry any message.
- While an agent works, the chat shows what it's doing ("Searching for …", "Reading wttr.in", "didn't work, moving
  on"), a plan checklist that ticks off as it goes, and the seconds each step takes. Messages you send meanwhile are
  queued for it.
- A **Chat / Code / Research** switch starts a chat with the Assistant, Coder or Researcher (see
  [Three modes](#three-modes-one-switch)), and a session panel shows context, connectors and background tasks.

### Models and engine

- **Engine install**: the right `llama-server` build for your hardware, downloaded from llama.cpp's releases and
  ended with the app.
- **Discover**: search Hugging Face for GGUF models, with **Start here** picks and coding suggestions chosen for your
  computer's memory.
- **Fits this computer**: each file's header is read to show whether it fits your GPU, and context is sized
  automatically to what fits next to the model.
- **Safe downloads**: progress, speed and time left; SHA-256 checks against the repo; automatic retries and resume,
  even after a restart.
- **Add from this PC**: drag in GGUF files you already have; on the same drive they're linked, using no extra space.
- **Vision**: download a model's vision file in one click so chats accept pictures.
- **Engine choices**: Vulkan (any GPU), CUDA, CPU or Metal, switchable on the Models page; models are deleted for
  good (not to the Recycle Bin) to free the space at once.
- **Labels**: **Trusted** for llama.cpp, the model makers and well-known quantizers; and how it answers
  (**Safety-tuned**, **Uncensored**, **Fewer refusals**, **Base model**), with an Answers filter in search.
- **Reply styles**: each agent's temperature, the model maker's recommended values, or Precise, Balanced and Creative.
- **Find the fastest settings**: benchmarks the GPU and CPU on your machine and keeps what's fastest.
- **Starts where you left off**: the last model you used loads when the app starts, and nothing loads after a crash.
- **External engine**: point AlienLink at LM Studio, Ollama, Strata or any OpenAI-compatible server instead.
- **Cloud AI services** (optional): send chats and agents to **ChatGPT (OpenAI)**, **Claude (Anthropic)**, **Google
  Gemini**, **OpenRouter**, **Mistral**, **Groq**, **xAI Grok** or **DeepSeek** with your own API key. Agents keep
  every tool, plan and approval. Claude runs through Anthropic's own Messages API, with its thinking shown in the
  reasoning panel; the others through their OpenAI-style APIs. Keys live in Windows Credential Manager or the macOS
  Keychain, never in AlienLink's files, and Settings says plainly what gets sent.
- **Backup services**: list more cloud services in order. When one runs out of quota, rate-limits or is overloaded,
  the chat switches to the next one by itself and says so, then goes back once the first is ready again. The whole
  conversation goes along to the next service. Backups can also be **Ollama** or **LM Studio** on this computer (no
  key, no quota), and last of all AlienLink's own model can take over, privately.
- **Cloud pictures** (optional): agents' pictures drawn in seconds by ChatGPT, Gemini or xAI, starting with the
  chat's service; when they're out of quota, the next one draws it, and last of all this computer.
- **Switch service per chat**: the message box's service picker sends a chat to any of them at any time (say Gemini
  instead of ChatGPT, or this computer for something private), with the others still behind it as backups. The
  thinking setting there applies to the cloud models too.

### Images

- **Models**: Z-Image Turbo (Apache-2.0, the default), ERNIE Image Turbo (Apache-2.0, strong with text and layouts),
  FLUX.2 Klein 4B (Apache-2.0, the fastest) and Qwen-Image 2.1 Turbo (non-commercial license). See
  [docs/image-models.md](docs/image-models.md) for the comparison behind the choice.
- **Sizes**: Draft, Quick, Standard, 2K and 4K, in square, portrait, landscape, wide 16:9 and ultra-wide 21:9. 2K and
  4K are drawn at the model's size, then redrawn at full size for real detail.
- **Exact text**: titles and captions written onto the picture with a real system font: always spelled right, in any
  language the fonts cover (Romanian, Cyrillic, CJK and more).
- **Change a picture**: describe what should be different and choose how much (Add detail, Small changes, Bigger
  changes, Redraw). Paint over a part to redraw only that part, or start from a picture on your computer.
- **Make bigger**: enlarge a picture up to 4K and redraw it at the new size with new detail, not a plain stretch.
- **Works while you do other things**: pictures keep going when you change pages; Stop works at any point.
- **Agents make pictures too**, choosing the right model and changing earlier pictures on request.

### Agents

An agent is a system prompt, a set of tool groups, a temperature and, optionally, its own model. Three are built in:
**Assistant** (web and images), **Coder** (files, shell, dev apps, web) and **Researcher** (web).

| Tool group | What agents can do |
| --- | --- |
| Workspace files | List, read, search, write and edit, kept inside the chat's workspace folder |
| Shell commands | PowerShell on Windows, `sh` on a Mac; long-running commands as background tasks |
| Web | Search (DuckDuckGo with no key, or Serper, Brave, Tavily, SearXNG), read pages, find your location |
| Images | Make, change and enlarge pictures with the local image model |
| MCP servers | Any stdio or HTTP MCP server, plus the Connectors |
| Dev apps & builds | Open Visual Studio, Xcode, VS Code and Unreal Engine; build with MSBuild and Unreal's tools |

- **Permission modes** per chat: Ask permissions, Accept edits, Plan mode (read-only) and Auto. A denial can carry a
  reason the agent sees.
- **Changes panel**: every file an agent changed, with a diff and undo for each change.
- **Project instructions**: agents follow `AGENTS.md` and `CLAUDE.md` in the workspace.
- **Repeating tasks**: run a task every N seconds; results are saved and the task resumes after a restart.
- **Agent runs**: one page lists every running, waiting and finished run across chats.

### Connectors

One-click MCP setups on the Connectors page: **Blender** (build and edit 3D scenes), **GIMP** (edit and export
images), **Filesystem**, **Fetch**, **Git** and **Browser** (Playwright). AlienLink can install its own Node.js for them
without admin rights.

### Environment and settings

- The **Environment** page shows your GPUs and memory, the engines, storage, developer runtimes and the creative apps
  connectors can drive.
- **Settings**: your location for agents (or detect it), the search provider, the image model agents use, reply
  styles, engine options and loading the last model at start.

### Privacy

- Models, chats, pictures and settings live in your user folder (`%APPDATA%\net.alienlink.desktop` on Windows,
  `~/Library/Application Support/net.alienlink.desktop` on a Mac).
- Nothing is sent anywhere unless you turn it on: web search and page reading for agents, the location lookup, and
  downloads from Hugging Face and GitHub.
- Cloud AI services are off by default. When you switch one on, your messages, attachments and what agents' tools
  find go to that service under its terms and billing; pictures you make still stay on your computer.
- Agents can only touch files in the workspace folder you pick, and ask before edits, commands and MCP calls unless
  you allow them.

## Download

Get the installer from the
[latest release](https://github.com/alienlink/alienlink-desktop/releases/latest) (under **Assets**):

| Platform | File |
| --- | --- |
| Windows 10/11 (x64) | `AlienLink_<version>_x64-setup.exe` or `AlienLink_<version>_x64_en-US.msi` |
| macOS (Apple Silicon and Intel) | `AlienLink_<version>_universal.dmg` |

The installers aren't signed with a paid certificate yet, so your computer warns you the first time:

- **Windows** may show "Windows protected your PC". Click **More info**, then **Run anyway**.
- **macOS** says it can't check the app. Close that message, open **System Settings › Privacy & Security**, scroll down
  and click **Open Anyway** (or run `xattr -cr /Applications/AlienLink.app`).

On first launch, open **Models**: AlienLink installs the engine and suggests a first model that fits your computer.

## What runs well

| Your computer | Good starting point |
| --- | --- |
| 8–16 GB RAM, no graphics card | Small chat models (Qwen3 4B, Gemma 3 4B); pictures need about 10 GB free |
| 16–32 GB RAM or an 8–12 GB graphics card | Qwen3 8B to 14B; Quick and Standard pictures |
| 32 GB+ RAM, Apple Silicon, or a 16 GB+ graphics card | 27B–32B models and coding agents; 2K pictures |

The Models page checks every model against your machine before you download it, and picks a build that fits.
Laptops with integrated graphics work too: AlienLink sets up the image engine so it runs fully on the GPU, and keeps
chat and image models from filling a shared GPU together.

Image generation on a Mac needs macOS 26 or newer.

## Build from source

Prerequisites: [Rust](https://rustup.rs) (stable), [Node.js](https://nodejs.org) 20+, and the
[Tauri prerequisites](https://tauri.app/start/prerequisites/) for your platform (on Windows: the MSVC build tools and
WebView2).

```bash
npm install
npm run tauri dev      # run in development
npm run tauri build    # make installers
```

On a Mac, `npm run tauri build -- --target universal-apple-darwin` builds one app for Apple Silicon and Intel.

Tests:

```bash
cd src-tauri
cargo test --lib
```

## How it works

```
React UI (src/)  ──Tauri commands──▶  Rust backend (src-tauri/src/)
                                         ├─ engine.rs   llama-server: install, start, stop, model switching
                                         ├─ models.rs   Hugging Face search, downloads, library
                                         ├─ agent.rs    agent loop: streaming, tools, approvals
                                         ├─ tools.rs    files, shell, web, images, MCP, dev apps
                                         └─ images.rs   sd-server: pictures, changes, enlarging
```

The engines run as separate processes on `127.0.0.1` and are ended with the app. More detail on every feature, the
measurements behind the defaults and the open work is in [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).

## Credits and licenses

AlienLink is built on [Tauri](https://tauri.app), [llama.cpp](https://github.com/ggml-org/llama.cpp) and
[stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp), which do the heavy lifting.

Models are downloaded from their publishers and keep their own licenses. Most suggested models allow commercial use,
but not all: Qwen-Image 2.1 is for research and evaluation only, and AlienLink says so where you pick it. Check a
model's license before using its output commercially.

AlienLink is released under the [Apache License 2.0](LICENSE).
