//! Developer apps agents can open and build with: Visual Studio, VS Code and Unreal Engine
//! (launcher installs and source builds). Detection, launching, and the command lines for
//! Unreal and MSBuild builds.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use anyhow::{Context, anyhow, bail};
use serde::Serialize;

#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct DevApp {
    /// Stable id agents use, e.g. "visualstudio-2026", "vscode", "unreal-5.4", "unreal-source-UnrealEngine".
    pub id: String,
    pub name: String,
    /// "ide" | "editor" | "engine"
    pub kind: String,
    pub version: Option<String>,
    /// Install folder.
    pub path: String,
    /// What `open_app` runs; None when the app can't be launched (e.g. an engine source build
    /// that hasn't been compiled yet).
    pub exe: Option<String>,
    /// Tools inside the install agents can call: msbuild, devenv, build, runuat, editor_cmd, xcodebuild…
    pub tools: BTreeMap<String, String>,
}

// ---------- detection ----------

static CACHE: Mutex<Option<(Instant, Vec<DevApp>)>> = Mutex::new(None);

/// Installed developer apps, newest first within each kind. Cached for a minute.
pub async fn detect() -> Vec<DevApp> {
    if let Some((at, apps)) = CACHE.lock().unwrap().as_ref() {
        if at.elapsed() < Duration::from_secs(60) {
            return apps.clone();
        }
    }
    let mut apps = Vec::new();
    apps.extend(visual_studio().await);
    apps.extend(xcode().await);
    apps.extend(vscode().await);
    apps.extend(unreal_engines().await);
    *CACHE.lock().unwrap() = Some((Instant::now(), apps.clone()));
    apps
}

fn existing(p: PathBuf) -> Option<String> {
    p.exists().then(|| p.to_string_lossy().into_owned())
}

fn version_key(v: &Option<String>) -> Vec<u64> {
    v.as_deref().unwrap_or("0").split(|c: char| !c.is_ascii_digit()).filter_map(|n| n.parse().ok()).collect()
}

async fn capture(program: &str, args: &[&str]) -> Option<String> {
    let args: Vec<String> = args.iter().map(|s| s.to_string()).collect();
    let mut cmd = crate::util::shell_command(program, &args);
    cmd.stdin(std::process::Stdio::null()).kill_on_drop(true);
    let out = tokio::time::timeout(Duration::from_secs(15), cmd.output()).await.ok()?.ok()?;
    out.status.success().then(|| String::from_utf8_lossy(&out.stdout).into_owned())
}

#[cfg(windows)]
async fn visual_studio() -> Vec<DevApp> {
    let vswhere = PathBuf::from(std::env::var_os("ProgramFiles(x86)").unwrap_or_default())
        .join("Microsoft Visual Studio")
        .join("Installer")
        .join("vswhere.exe");
    let Some(json) = capture(&vswhere.to_string_lossy(), &["-all", "-products", "*", "-format", "json", "-utf8"]).await else {
        return Vec::new();
    };
    let list: Vec<serde_json::Value> = serde_json::from_str(&json).unwrap_or_default();
    let mut out: Vec<DevApp> = list
        .iter()
        .filter_map(|v| {
            let dir = PathBuf::from(v["installationPath"].as_str()?);
            let name = v["displayName"].as_str().unwrap_or("Visual Studio");
            // Name installs by year ("Visual Studio Community 2026" → visualstudio-2026); the
            // catalog's productLineVersion can be the internal major version (18) instead.
            let year = name.split_whitespace().find(|w| w.len() == 4 && w.starts_with("20") && w.chars().all(|c| c.is_ascii_digit()));
            let line = year.or_else(|| v.pointer("/catalog/productLineVersion").and_then(|x| x.as_str())).unwrap_or("");
            let mut tools = BTreeMap::new();
            let ide = dir.join("Common7").join("IDE");
            if let Some(p) = existing(ide.join("devenv.com")) {
                tools.insert("devenv".into(), p);
            }
            for msb in [dir.join("MSBuild").join("Current").join("Bin").join("amd64").join("MSBuild.exe"), dir.join("MSBuild").join("Current").join("Bin").join("MSBuild.exe")] {
                if let Some(p) = existing(msb) {
                    tools.insert("msbuild".into(), p);
                    break;
                }
            }
            Some(DevApp {
                id: if line.is_empty() { "visualstudio".into() } else { format!("visualstudio-{line}") },
                name: name.to_string(),
                kind: "ide".into(),
                version: v.pointer("/catalog/productDisplayVersion").and_then(|x| x.as_str()).map(String::from),
                exe: existing(ide.join("devenv.exe")),
                path: dir.to_string_lossy().into_owned(),
                tools,
            })
        })
        .collect();
    out.sort_by_key(|a| std::cmp::Reverse(version_key(&a.version)));
    out
}

#[cfg(not(windows))]
async fn visual_studio() -> Vec<DevApp> {
    Vec::new()
}

/// Xcode (and Xcode-beta) on macOS: the IDE, plus `xcodebuild` for command-line builds.
#[cfg(target_os = "macos")]
async fn xcode() -> Vec<DevApp> {
    let home = PathBuf::from(std::env::var_os("HOME").unwrap_or_default());
    let mut out = Vec::new();
    for root in [PathBuf::from("/Applications"), home.join("Applications")] {
        for (file, id) in [("Xcode.app", "xcode"), ("Xcode-beta.app", "xcode-beta")] {
            let app = root.join(file);
            if !app.exists() || out.iter().any(|a: &DevApp| a.id == id) {
                continue;
            }
            let plist = app.join("Contents").join("Info");
            let version = capture("/usr/bin/defaults", &["read", &plist.to_string_lossy(), "CFBundleShortVersionString"])
                .await
                .map(|v| v.trim().to_string());
            let mut tools = BTreeMap::new();
            if let Some(p) = existing(app.join("Contents/Developer/usr/bin/xcodebuild")).or_else(|| existing(PathBuf::from("/usr/bin/xcodebuild"))) {
                tools.insert("xcodebuild".into(), p);
            }
            out.push(DevApp {
                id: id.into(),
                name: if id == "xcode" { "Xcode".into() } else { "Xcode beta".into() },
                kind: "ide".into(),
                version,
                path: app.to_string_lossy().into_owned(),
                exe: Some(app.to_string_lossy().into_owned()),
                tools,
            });
        }
    }
    out
}

#[cfg(not(target_os = "macos"))]
async fn xcode() -> Vec<DevApp> {
    Vec::new()
}

/// VS Code (and Insiders): usual install folders, plus wherever `code` on the PATH points.
async fn vscode() -> Vec<DevApp> {
    let mut candidates: Vec<(PathBuf, &str, &str)> = Vec::new(); // (install dir, id, name)
    #[cfg(windows)]
    {
        let local = PathBuf::from(std::env::var_os("LOCALAPPDATA").unwrap_or_default()).join("Programs");
        let pf = PathBuf::from(std::env::var_os("ProgramFiles").unwrap_or_default());
        candidates.push((local.join("Microsoft VS Code"), "vscode", "Visual Studio Code"));
        candidates.push((pf.join("Microsoft VS Code"), "vscode", "Visual Studio Code"));
        candidates.push((local.join("Microsoft VS Code Insiders"), "vscode-insiders", "VS Code Insiders"));
        if let Some(found) = capture("where", &["code"]).await {
            // …\Microsoft VS Code\bin\code.cmd → …\Microsoft VS Code
            if let Some(dir) = found.lines().next().and_then(|l| Path::new(l.trim()).parent()?.parent().map(Path::to_path_buf)) {
                candidates.insert(0, (dir, "vscode", "Visual Studio Code"));
            }
        }
    }
    #[cfg(target_os = "macos")]
    {
        let home = PathBuf::from(std::env::var_os("HOME").unwrap_or_default());
        for root in [PathBuf::from("/Applications"), home.join("Applications")] {
            candidates.push((root.join("Visual Studio Code.app"), "vscode", "Visual Studio Code"));
            candidates.push((root.join("Visual Studio Code - Insiders.app"), "vscode-insiders", "VS Code Insiders"));
        }
    }
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for (dir, id, name) in candidates {
        #[cfg(windows)]
        let (exe, pkg) = (
            dir.join(if id == "vscode" { "Code.exe" } else { "Code - Insiders.exe" }),
            dir.join("resources").join("app").join("package.json"),
        );
        #[cfg(not(windows))]
        let (exe, pkg) = (dir.clone(), dir.join("Contents").join("Resources").join("app").join("package.json"));
        if !exe.exists() || !seen.insert(id) {
            continue;
        }
        // Newer VS Code keeps each version in a hashed subfolder: <install>\<hash>\resources\app.
        let read_version = |p: &Path| -> Option<String> {
            let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(p).ok()?).ok()?;
            v["version"].as_str().map(String::from)
        };
        let version = read_version(&pkg).or_else(|| {
            let mut found: Vec<(std::time::SystemTime, PathBuf)> = std::fs::read_dir(&dir)
                .ok()?
                .filter_map(Result::ok)
                .map(|e| e.path().join("resources").join("app").join("package.json"))
                .filter_map(|p| Some((std::fs::metadata(&p).ok()?.modified().ok()?, p)))
                .collect();
            found.sort();
            found.last().and_then(|(_, p)| read_version(p))
        });
        out.push(DevApp {
            id: id.into(),
            name: name.into(),
            kind: "editor".into(),
            version,
            path: dir.to_string_lossy().into_owned(),
            exe: Some(exe.to_string_lossy().into_owned()),
            tools: BTreeMap::new(),
        });
    }
    out
}

/// "5.4.2" from Engine/Build/Build.version.
fn engine_version(dir: &Path) -> Option<String> {
    let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("Engine").join("Build").join("Build.version")).ok()?).ok()?;
    Some(format!("{}.{}.{}", v["MajorVersion"].as_u64()?, v["MinorVersion"].as_u64()?, v["PatchVersion"].as_u64().unwrap_or(0)))
}

/// Describes one engine folder, or None if it isn't a usable engine.
fn engine_app(dir: &Path, id: String, label: &str, source: bool) -> Option<DevApp> {
    let batch = dir.join("Engine").join("Build").join("BatchFiles");
    if !batch.exists() {
        return None;
    }
    let mut tools = BTreeMap::new();
    #[cfg(windows)]
    {
        let bin = dir.join("Engine").join("Binaries").join("Win64");
        for (k, p) in [
            ("build", batch.join("Build.bat")),
            ("runuat", batch.join("RunUAT.bat")),
            ("editor_cmd", bin.join("UnrealEditor-Cmd.exe")),
            ("generate_project_files", dir.join("GenerateProjectFiles.bat")),
        ] {
            if let Some(p) = existing(p) {
                tools.insert(k.into(), p);
            }
        }
        let editor = existing(bin.join("UnrealEditor.exe")).or_else(|| existing(bin.join("UE4Editor.exe")));
        return Some(DevApp {
            id,
            name: if source { format!("Unreal Engine (source: {label})") } else { format!("Unreal Engine {label}") },
            kind: "engine".into(),
            version: engine_version(dir).or_else(|| (!source).then(|| label.to_string())),
            path: dir.to_string_lossy().into_owned(),
            exe: editor,
            tools,
        });
    }
    #[cfg(not(windows))]
    {
        let mac = batch.join("Mac");
        let editor_app = dir.join("Engine").join("Binaries").join("Mac").join("UnrealEditor.app");
        for (k, p) in [
            ("build", mac.join("Build.sh")),
            ("runuat", batch.join("RunUAT.sh")),
            ("generate_project_files", mac.join("GenerateProjectFiles.sh")),
            // The editor binary inside the bundle takes -run=… commandlets, like UnrealEditor-Cmd.
            ("editor_cmd", editor_app.join("Contents").join("MacOS").join("UnrealEditor")),
        ] {
            if let Some(p) = existing(p) {
                tools.insert(k.into(), p);
            }
        }
        let editor = existing(editor_app);
        Some(DevApp {
            id,
            name: if source { format!("Unreal Engine (source: {label})") } else { format!("Unreal Engine {label}") },
            kind: "engine".into(),
            version: engine_version(dir).or_else(|| (!source).then(|| label.to_string())),
            path: dir.to_string_lossy().into_owned(),
            exe: editor,
            tools,
        })
    }
}

/// Engine folders by association key: "5.4" → dir for installed engines, "{GUID}" → dir for
/// registered source builds. Sources: the Epic Launcher's install list, the registry (Windows),
/// and Epic's Install.ini (macOS and Linux).
async fn engine_registry() -> (Vec<(String, PathBuf)>, Vec<(String, PathBuf)>) {
    let mut installed: Vec<(String, PathBuf)> = Vec::new();
    let mut source: Vec<(String, PathBuf)> = Vec::new();

    // Epic Launcher's list of installed apps.
    #[cfg(windows)]
    let dat = PathBuf::from(std::env::var_os("ProgramData").unwrap_or_default()).join("Epic").join("UnrealEngineLauncher").join("LauncherInstalled.dat");
    #[cfg(not(windows))]
    let dat = PathBuf::from(std::env::var_os("HOME").unwrap_or_default())
        .join("Library/Application Support/Epic/UnrealEngineLauncher/LauncherInstalled.dat");
    if let Some(list) = std::fs::read_to_string(&dat)
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        .and_then(|v| v["InstallationList"].as_array().cloned())
    {
        for e in list {
            if let (Some(app), Some(loc)) = (e["AppName"].as_str(), e["InstallLocation"].as_str()) {
                if let Some(ver) = app.strip_prefix("UE_") {
                    installed.push((ver.to_string(), PathBuf::from(loc)));
                }
            }
        }
    }

    #[cfg(windows)]
    {
        let script = r#"$o=@{installed=@();source=@()}
Get-ChildItem 'HKLM:\SOFTWARE\EpicGames\Unreal Engine' -EA SilentlyContinue | %{ $d=(Get-ItemProperty $_.PSPath -EA SilentlyContinue).InstalledDirectory; if($d){ $o.installed += @{key=$_.PSChildName; dir=$d} } }
$b=Get-ItemProperty 'HKCU:\Software\Epic Games\Unreal Engine\Builds' -EA SilentlyContinue
if($b){ $b.PSObject.Properties | ?{ $_.Name -notlike 'PS*' } | %{ $o.source += @{key=$_.Name; dir=$_.Value} } }
ConvertTo-Json -InputObject $o -Compress -Depth 4"#;
        if let Some(v) = capture("powershell.exe", &["-NoProfile", "-NonInteractive", "-Command", script])
            .await
            .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        {
            let pairs = |k: &str| -> Vec<(String, PathBuf)> {
                let arr = match &v[k] {
                    serde_json::Value::Array(a) => a.clone(),
                    serde_json::Value::Object(_) => vec![v[k].clone()],
                    _ => vec![],
                };
                arr.iter()
                    .filter_map(|e| Some((e["key"].as_str()?.to_string(), PathBuf::from(e["dir"].as_str()?))))
                    .collect()
            };
            installed.extend(pairs("installed"));
            source.extend(pairs("source"));
        }
    }
    #[cfg(target_os = "macos")]
    {
        // Launcher default location, in case the install list is missing.
        if let Ok(rd) = std::fs::read_dir("/Users/Shared/Epic Games") {
            for e in rd.filter_map(Result::ok) {
                let name = e.file_name().to_string_lossy().to_string();
                if let Some(ver) = name.strip_prefix("UE_") {
                    installed.push((ver.to_string(), e.path()));
                }
            }
        }
    }
    #[cfg(not(windows))]
    {
        // Source builds registered by the engine (Setup.sh / first editor launch) live in
        // Install.ini as `{GUID}=/path/to/UnrealEngine` under [Installations].
        let home = PathBuf::from(std::env::var_os("HOME").unwrap_or_default());
        let ini = if cfg!(target_os = "macos") {
            home.join("Library/Application Support/Epic/UnrealEngine/Install.ini")
        } else {
            home.join(".config/Epic/UnrealEngine/Install.ini")
        };
        if let Ok(text) = std::fs::read_to_string(ini) {
            source.extend(parse_install_ini(&text));
        }
    }
    (installed, source)
}

/// `{GUID}=path` entries from the [Installations] section of Epic's Install.ini.
#[cfg_attr(windows, allow(dead_code))]
fn parse_install_ini(text: &str) -> Vec<(String, PathBuf)> {
    let mut in_section = false;
    let mut out = Vec::new();
    for line in text.lines().map(str::trim) {
        if line.starts_with('[') {
            in_section = line.eq_ignore_ascii_case("[Installations]");
        } else if in_section {
            if let Some((k, v)) = line.split_once('=') {
                let (k, v) = (k.trim(), v.trim());
                if !k.is_empty() && !v.is_empty() {
                    out.push((k.to_string(), PathBuf::from(v)));
                }
            }
        }
    }
    out
}

async fn unreal_engines() -> Vec<DevApp> {
    let (installed, source) = engine_registry().await;
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for (ver, dir) in installed {
        let key = dunce::canonicalize(&dir).unwrap_or(dir.clone());
        if seen.insert(key) {
            if let Some(app) = engine_app(&dir, format!("unreal-{ver}"), &ver, false) {
                out.push(app);
            }
        }
    }
    out.sort_by_key(|a| std::cmp::Reverse(version_key(&a.version)));
    for (_guid, dir) in source {
        let key = dunce::canonicalize(&dir).unwrap_or(dir.clone());
        if seen.insert(key) {
            let label = dir.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| "source".into());
            if let Some(app) = engine_app(&dir, format!("unreal-source-{label}"), &label, true) {
                out.push(app);
            }
        }
    }
    out
}

/// Finds an app by id. A family name picks the newest: "visualstudio", "unreal".
pub fn find<'a>(apps: &'a [DevApp], id: &str) -> Option<&'a DevApp> {
    apps.iter().find(|a| a.id == id).or_else(|| apps.iter().find(|a| a.id.starts_with(&format!("{id}-")) && !a.id.contains("source")))
}

// ---------- launching ----------

/// Starts a GUI app with arguments, independent of AlienLink (it keeps running after we exit).
pub fn launch(app: &DevApp, args: &[String]) -> anyhow::Result<u32> {
    let exe = app.exe.as_ref().ok_or_else(|| anyhow!("{} can't be opened: its program wasn't found (for a source build, compile the editor first)", app.name))?;
    #[cfg(target_os = "macos")]
    let mut cmd = {
        // .app bundles open through LaunchServices.
        let mut c = std::process::Command::new("open");
        c.arg("-a").arg(exe);
        if !args.is_empty() {
            c.args(args.iter().filter(|a| !a.starts_with('-')));
            let flags: Vec<&String> = args.iter().filter(|a| a.starts_with('-')).collect();
            if !flags.is_empty() {
                c.arg("--args").args(flags);
            }
        }
        c
    };
    #[cfg(not(target_os = "macos"))]
    let mut cmd = {
        let mut c = std::process::Command::new(exe);
        c.args(args);
        c
    };
    cmd.stdin(std::process::Stdio::null()).stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const DETACHED_PROCESS: u32 = 0x0000_0008;
        const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
        cmd.creation_flags(DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP);
    }
    let child = cmd.spawn().with_context(|| format!("couldn't start {}", app.name))?;
    Ok(child.id())
}

// ---------- build command lines ----------

/// One line the background-task shell runs: PowerShell on Windows, sh elsewhere.
pub fn shell_line(program: &str, args: &[String]) -> String {
    #[cfg(windows)]
    {
        let q = |s: &str| format!("'{}'", s.replace('\'', "''"));
        let mut line = format!("& {}", q(program));
        for a in args {
            line.push(' ');
            line.push_str(&q(a));
        }
        // Report the tool's exit code as the task's.
        line.push_str("; exit $LASTEXITCODE");
        line
    }
    #[cfg(not(windows))]
    {
        let q = |s: &str| format!("'{}'", s.replace('\'', r"'\''"));
        std::iter::once(q(program)).chain(args.iter().map(|a| q(a))).collect::<Vec<_>>().join(" ")
    }
}

/// The engine a .uproject uses, from its EngineAssociation ("5.4", a source-build GUID, or empty
/// for a project inside an engine source tree).
pub async fn engine_for_project(project: &Path, apps: &[DevApp]) -> anyhow::Result<DevApp> {
    let text = std::fs::read_to_string(project).with_context(|| format!("can't read {}", project.display()))?;
    // Some editors save a UTF-8 byte-order mark; Unreal accepts it, so we do too.
    let json: serde_json::Value =
        serde_json::from_str(text.trim_start_matches('\u{feff}')).context("the .uproject file isn't valid JSON")?;
    let assoc = json["EngineAssociation"].as_str().unwrap_or("").trim().to_string();
    let engines: Vec<&DevApp> = apps.iter().filter(|a| a.kind == "engine").collect();

    if assoc.starts_with('{') {
        let (_, source) = engine_registry().await;
        let dir = source
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(&assoc))
            .map(|(_, d)| d.clone())
            .ok_or_else(|| anyhow!("The project uses engine build {assoc}, which isn't registered on this computer."))?;
        let dir = dunce::canonicalize(&dir).unwrap_or(dir);
        return engines
            .into_iter()
            .find(|e| dunce::canonicalize(&e.path).map(|p| p == dir).unwrap_or(false))
            .cloned()
            .ok_or_else(|| anyhow!("Engine build {assoc} at {} wasn't found.", dir.display()));
    }
    if assoc.is_empty() {
        // Native project inside an engine source tree: the engine is a parent folder.
        let mut dir = project.parent();
        while let Some(d) = dir {
            if d.join("Engine").join("Build").join("BatchFiles").exists() {
                let label = d.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
                return engine_app(d, format!("unreal-source-{label}"), &label, true).ok_or_else(|| anyhow!("engine at {} isn't usable", d.display()));
            }
            dir = d.parent();
        }
        bail!("The project has no EngineAssociation and isn't inside an engine source folder.");
    }
    engines
        .into_iter()
        .find(|e| e.id == format!("unreal-{assoc}"))
        .cloned()
        .ok_or_else(|| anyhow!("The project uses Unreal Engine {assoc}, which isn't installed. Installed engines: {}", apps.iter().filter(|a| a.kind == "engine").map(|a| a.id.trim_start_matches("unreal-")).collect::<Vec<_>>().join(", ")))
}

pub struct UnrealOptions {
    pub target: Option<String>,
    pub configuration: String,
    pub platform: String,
    /// UBT compiler, e.g. "VisualStudio2026". None lets UBT choose.
    pub compiler: Option<String>,
}

/// The newest installed Visual Studio this engine's build tool supports, as a UBT `-Compiler`
/// value. Unreal otherwise defaults to an older Visual Studio whose compiler may be too old for
/// the engine (UE 5.8 with VS 2022's MSVC 14.38 fails with C7539 while VS 2026's 14.50 works).
/// Support is read from the compiler names compiled into UnrealBuildTool.dll.
pub fn preferred_compiler(engine: &DevApp, apps: &[DevApp]) -> Option<String> {
    if !cfg!(windows) {
        return None;
    }
    let ubt_dir = Path::new(&engine.path).join("Engine").join("Binaries").join("DotNET").join("UnrealBuildTool");
    let ubt = std::fs::read(ubt_dir.join("UnrealBuildTool.dll")).ok()?;
    let mut years: Vec<&str> = apps
        .iter()
        .filter(|a| a.kind == "ide" && a.tools.contains_key("msbuild"))
        .filter_map(|a| a.id.strip_prefix("visualstudio-"))
        .filter(|y| y.len() == 4 && y.chars().all(|c| c.is_ascii_digit()))
        .collect();
    years.sort_unstable_by(|a, b| b.cmp(a));
    years
        .into_iter()
        .map(|y| format!("VisualStudio{y}"))
        .find(|name| ubt.windows(name.len()).any(|w| w == name.as_bytes()))
}

/// Program and arguments for an Unreal action on a project.
pub fn unreal_command(engine: &DevApp, action: &str, project: &Path, o: &UnrealOptions) -> anyhow::Result<(String, Vec<String>)> {
    let tool = |k: &str| engine.tools.get(k).cloned().ok_or_else(|| anyhow!("{} has no {k} tool", engine.name));
    let proj = project.to_string_lossy().to_string();
    let name = project.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    let installed = Path::new(&engine.path).join("Engine").join("Build").join("InstalledBuild.txt").exists();
    Ok(match action {
        "generate_project_files" => {
            #[cfg(windows)]
            {
                let mut args = vec!["-projectfiles".into(), format!("-project={proj}"), "-game".into(), "-progress".into()];
                args.push(if installed { "-rocket".into() } else { "-engine".into() });
                (tool("build")?, args)
            }
            #[cfg(not(windows))]
            {
                let _ = installed;
                (tool("generate_project_files")?, vec![format!("-project={proj}"), "-game".into()])
            }
        }
        "build" => {
            let target = o.target.clone().unwrap_or_else(|| format!("{name}Editor"));
            let mut args = vec![target, o.platform.clone(), o.configuration.clone(), format!("-Project={proj}"), "-WaitMutex".into()];
            if cfg!(windows) {
                // Formats errors so Visual Studio can link them; Windows-only flag.
                args.push("-FromMsBuild".into());
            }
            if let Some(c) = &o.compiler {
                args.push(format!("-Compiler={c}"));
            }
            (tool("build")?, args)
        }
        "package" => {
            let out = project.parent().unwrap_or(project).join("Packaged");
            let mut args: Vec<String> = Vec::new();
            if let Some(c) = &o.compiler {
                // Passed through to every UnrealBuildTool run UAT makes.
                args.push(format!("-UbtArgs=-Compiler={c}"));
            }
            (
                tool("runuat")?,
                [
                    vec![
                    "BuildCookRun".into(),
                    format!("-project={proj}"),
                    "-noP4".into(),
                    format!("-platform={}", o.platform),
                    format!("-clientconfig={}", o.configuration),
                    "-build".into(),
                    "-cook".into(),
                    "-stage".into(),
                    "-pak".into(),
                    "-archive".into(),
                    format!("-archivedirectory={}", out.to_string_lossy()),
                    "-utf8output".into(),
                    ],
                    args,
                ]
                .concat(),
            )
        }
        other => bail!("unknown Unreal action `{other}` (use generate_project_files, build, package or open_editor)"),
    })
}

/// MSBuild from the newest Visual Studio that has it.
pub fn msbuild_command(apps: &[DevApp], path: &Path, configuration: Option<&str>, platform: Option<&str>, target: Option<&str>) -> anyhow::Result<(String, Vec<String>)> {
    let msbuild = apps
        .iter()
        .filter(|a| a.id.starts_with("visualstudio"))
        .find_map(|a| a.tools.get("msbuild").cloned())
        .ok_or_else(|| {
            if cfg!(windows) {
                anyhow!("MSBuild wasn't found. Install Visual Studio with the C++ or .NET desktop workload.")
            } else {
                anyhow!("MSBuild is part of Visual Studio on Windows. On this computer use xcodebuild for Xcode projects or `dotnet build` for .NET, through run_command.")
            }
        })?;
    let mut args = vec![path.to_string_lossy().to_string(), "-m".into(), "-nologo".into(), "-v:minimal".into()];
    args.push(format!("-t:{}", target.unwrap_or("Build")));
    if let Some(c) = configuration {
        args.push(format!("-p:Configuration={c}"));
    }
    if let Some(p) = platform {
        args.push(format!("-p:Platform={p}"));
    }
    Ok((msbuild, args))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_epic_install_ini() {
        let ini = "[Installations]\n{A4CB38A4-4D7B-0724-EB8B-06A6FB5B8F68}=/Users/me/UnrealEngine\n\n[Other]\nx=y\n";
        let got = parse_install_ini(ini);
        assert_eq!(got, vec![("{A4CB38A4-4D7B-0724-EB8B-06A6FB5B8F68}".to_string(), PathBuf::from("/Users/me/UnrealEngine"))]);
        assert!(parse_install_ini("[Other]\na=b").is_empty());
    }

    #[test]
    fn build_flags_match_the_platform() {
        let o = UnrealOptions { target: None, configuration: "Development".into(), platform: "Mac".into(), compiler: None };
        let mut e = DevApp { id: "unreal-5.8".into(), name: "UE".into(), kind: "engine".into(), version: None, path: "E".into(), exe: None, tools: BTreeMap::new() };
        e.tools.insert("build".into(), "E/Engine/Build/BatchFiles/Mac/Build.sh".into());
        let (_, args) = unreal_command(&e, "build", Path::new("/p/My.uproject"), &o).unwrap();
        assert_eq!(args.iter().any(|a| a == "-FromMsBuild"), cfg!(windows), "-FromMsBuild is Windows-only");
        assert!(!args.iter().any(|a| a.starts_with("-Compiler")), "no compiler flag unless chosen");
    }

    fn engine(dir: &str) -> DevApp {
        let mut tools = BTreeMap::new();
        tools.insert("build".to_string(), format!("{dir}/Engine/Build/BatchFiles/Build.bat"));
        tools.insert("runuat".to_string(), format!("{dir}/Engine/Build/BatchFiles/RunUAT.bat"));
        tools.insert("generate_project_files".to_string(), format!("{dir}/Engine/Build/BatchFiles/Mac/GenerateProjectFiles.sh"));
        DevApp { id: "unreal-5.4".into(), name: "Unreal Engine 5.4".into(), kind: "engine".into(), version: Some("5.4.4".into()), path: dir.into(), exe: None, tools }
    }

    #[test]
    fn unreal_build_defaults_to_editor_target() {
        let o = UnrealOptions { target: None, configuration: "Development".into(), platform: "Win64".into(), compiler: None };
        let (prog, args) = unreal_command(&engine("E"), "build", Path::new("D:/Games/MyGame/MyGame.uproject"), &o).unwrap();
        assert!(prog.ends_with("Build.bat"));
        assert_eq!(args[0], "MyGameEditor");
        assert_eq!(&args[1..3], ["Win64", "Development"]);
        assert!(args.iter().any(|a| a == "-Project=D:/Games/MyGame/MyGame.uproject"));
    }

    #[test]
    fn unreal_package_archives_next_to_project() {
        let o = UnrealOptions { target: None, configuration: "Shipping".into(), platform: "Win64".into(), compiler: None };
        let (prog, args) = unreal_command(&engine("E"), "package", Path::new("D:/Games/MyGame/MyGame.uproject"), &o).unwrap();
        assert!(prog.ends_with("RunUAT.bat"));
        assert_eq!(args[0], "BuildCookRun");
        assert!(args.iter().any(|a| a == "-clientconfig=Shipping"));
        assert!(args.iter().any(|a| a.starts_with("-archivedirectory=") && a.contains("Packaged")));
    }

    #[test]
    fn unknown_action_is_an_error() {
        let o = UnrealOptions { target: None, configuration: "Development".into(), platform: "Win64".into(), compiler: None };
        assert!(unreal_command(&engine("E"), "explode", Path::new("x.uproject"), &o).is_err());
    }

    #[cfg(windows)]
    #[test]
    fn powershell_line_quotes_and_returns_exit_code() {
        let line = shell_line(r"C:\Program Files\UE\Build.bat", &["My Game".into(), "it's".into()]);
        assert_eq!(line, r"& 'C:\Program Files\UE\Build.bat' 'My Game' 'it''s'; exit $LASTEXITCODE");
    }

    #[test]
    fn find_picks_family_newest_but_not_source_builds() {
        let mk = |id: &str| DevApp { id: id.into(), name: id.into(), kind: "engine".into(), version: None, path: String::new(), exe: None, tools: BTreeMap::new() };
        let apps = vec![mk("unreal-5.8"), mk("unreal-5.4"), mk("unreal-source-UnrealEngine")];
        assert_eq!(find(&apps, "unreal").unwrap().id, "unreal-5.8");
        assert_eq!(find(&apps, "unreal-5.4").unwrap().id, "unreal-5.4");
        assert_eq!(find(&apps, "unreal-source-UnrealEngine").unwrap().id, "unreal-source-UnrealEngine");
    }
}

/// Prints what this machine has. Run with: cargo test --lib apps::local -- --ignored --nocapture
#[cfg(test)]
mod local {
    #[tokio::test]
    #[ignore]
    async fn print_detected_apps() {
        for a in super::detect().await {
            println!("{} [{}] v{:?}\n  path: {}\n  exe:  {:?}", a.name, a.id, a.version, a.path, a.exe);
            for (k, p) in &a.tools {
                println!("  {k}: {p}");
            }
        }
    }
}

/// End-to-end runs against real installs and throwaway projects in $ALIENLINK_TEST_ROOT.
/// Run with: cargo test --lib apps::e2e -- --ignored --nocapture --test-threads=1
#[cfg(all(test, windows))]
mod e2e {
    use super::*;
    use crate::tasks::Tasks;
    use std::time::{Duration, Instant};

    fn root() -> PathBuf {
        PathBuf::from(std::env::var("ALIENLINK_TEST_ROOT").expect("set ALIENLINK_TEST_ROOT"))
    }

    async fn run(line: &str, cwd: &Path, timeout: Duration) -> (String, Option<i32>, String) {
        let t = Tasks::default();
        let id = t.spawn("test", line, Some(cwd)).unwrap();
        let deadline = Instant::now() + timeout;
        loop {
            let info = t.info(&id).unwrap();
            if info.status != "running" || Instant::now() > deadline {
                return (info.status, info.exit_code, t.output(&id, 200_000).unwrap());
            }
            tokio::time::sleep(Duration::from_millis(250)).await;
        }
    }

    #[tokio::test]
    #[ignore]
    async fn msbuild_runs_and_reports_exit_codes() {
        let apps = detect().await;
        let proj = root().join("It's a test").join("hello.proj");
        let (prog, args) = msbuild_command(&apps, &proj, Some("Release"), None, None).unwrap();
        let (status, code, out) = run(&shell_line(&prog, &args), proj.parent().unwrap(), Duration::from_secs(120)).await;
        println!("--- build: {status} {code:?}\n{out}");
        assert_eq!(status, "done");
        assert!(out.contains("ALIENLINK_MSBUILD_OK Release"));

        let (prog, args) = msbuild_command(&apps, &proj, None, None, Some("Fail")).unwrap();
        let (status, code, out) = run(&shell_line(&prog, &args), proj.parent().unwrap(), Duration::from_secs(120)).await;
        println!("--- failing target: {status} {code:?}");
        assert_eq!(status, "failed", "a failing build must be reported as failed");
        assert!(out.contains("ALIENLINK_EXPECTED_FAILURE"));
    }

    #[tokio::test]
    #[ignore]
    async fn uproject_engine_resolution() {
        let apps = detect().await;
        let e = engine_for_project(&root().join("AlienTest").join("AlienTest.uproject"), &apps).await.unwrap();
        println!("AlienTest -> {} [{}]", e.name, e.id);
        assert_eq!(e.id, "unreal-5.8");
        let e = engine_for_project(&root().join("GuidProj").join("GuidProj.uproject"), &apps).await.unwrap();
        println!("GuidProj  -> {} [{}]", e.name, e.id);
        assert_eq!(e.id, "unreal-source-UnrealEngine");
    }

    #[tokio::test]
    #[ignore]
    async fn unreal_generates_project_files() {
        let apps = detect().await;
        let proj = root().join("AlienTest").join("AlienTest.uproject");
        let engine = engine_for_project(&proj, &apps).await.unwrap();
        let o = UnrealOptions { target: None, configuration: "Development".into(), platform: "Win64".into(), compiler: None };
        let (prog, args) = unreal_command(&engine, "generate_project_files", &proj, &o).unwrap();
        let line = shell_line(&prog, &args);
        println!("command: {line}");
        let (status, code, out) = run(&line, proj.parent().unwrap(), Duration::from_secs(600)).await;
        let tail: String = out.lines().rev().take(25).collect::<Vec<_>>().into_iter().rev().collect::<Vec<_>>().join("\n");
        println!("--- {status} {code:?}\n{tail}");
        assert_eq!(status, "done");
        assert!(proj.parent().unwrap().join("AlienTest.sln").exists() || proj.parent().unwrap().join("AlienTest.slnx").exists(), "solution file was generated");
    }
}

#[cfg(all(test, windows))]
mod e2e_build {
    use super::*;
    use crate::tasks::Tasks;
    use std::time::{Duration, Instant};

    /// cargo test --lib apps::e2e_build -- --ignored --nocapture
    #[tokio::test]
    #[ignore]
    async fn unreal_compiles_editor_target() {
        let root = PathBuf::from(std::env::var("ALIENLINK_TEST_ROOT").expect("set ALIENLINK_TEST_ROOT"));
        let proj = root.join("AlienTest").join("AlienTest.uproject");
        let apps = detect().await;
        let engine = engine_for_project(&proj, &apps).await.unwrap();
        // Same automatic compiler choice the agent's `unreal` tool makes.
        let o = UnrealOptions { target: None, configuration: "Development".into(), platform: "Win64".into(), compiler: preferred_compiler(&engine, &apps) };
        println!("compiler: {:?}", o.compiler);
        let (prog, args) = unreal_command(&engine, "build", &proj, &o).unwrap();
        let line = shell_line(&prog, &args);
        println!("command: {line}");
        let t = Tasks::default();
        let id = t.spawn("test", &line, proj.parent()).unwrap();
        let start = Instant::now();
        let info = loop {
            let info = t.info(&id).unwrap();
            if info.status != "running" || start.elapsed() > Duration::from_secs(1500) {
                break info;
            }
            tokio::time::sleep(Duration::from_secs(1)).await;
        };
        let out = t.output(&id, 200_000).unwrap();
        let tail: Vec<&str> = out.lines().rev().take(20).collect();
        println!("--- {} {:?} after {}s\n{}", info.status, info.exit_code, start.elapsed().as_secs(), tail.into_iter().rev().collect::<Vec<_>>().join("\n"));
        assert_eq!(info.status, "done");
        let dll = proj.parent().unwrap().join("Binaries").join("Win64").join("UnrealEditor-AlienTest.dll");
        assert!(dll.exists(), "editor module DLL was built");
    }
}
