//! What the Environment page shows: hardware, engine, storage, developer runtimes,
//! and creative apps that connectors can drive (Blender, GIMP).

use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::bail;
use serde::Serialize;

use crate::state::AppState;

#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct Gpu {
    pub name: String,
    pub vram_total_mb: Option<u64>,
    pub vram_used_mb: Option<u64>,
    pub driver: Option<String>,
    pub utilization: Option<u64>,
    pub temperature: Option<u64>,
}

#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct Probe {
    pub id: String,
    pub name: String,
    pub found: bool,
    pub version: Option<String>,
    pub path: Option<String>,
}

#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct Storage {
    pub label: String,
    pub path: String,
    pub used_bytes: u64,
    pub disk_free: Option<u64>,
    pub disk_total: Option<u64>,
}

#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct EnvInfo {
    pub app_version: String,
    pub os: String,
    pub arch: String,
    pub hostname: String,
    pub cpu: String,
    pub cores: usize,
    pub threads: usize,
    pub ram_total: u64,
    pub ram_available: u64,
    pub gpus: Vec<Gpu>,
    pub cuda_version: Option<String>,
    pub storage: Vec<Storage>,
    pub runtimes: Vec<Probe>,
    pub apps: Vec<Probe>,
    /// Visual Studio, VS Code and Unreal Engine installs agents can open and build with.
    pub dev_apps: Vec<crate::apps::DevApp>,
}

async fn run_capture(program: &str, args: &[&str]) -> Option<String> {
    let args: Vec<String> = args.iter().map(|s| s.to_string()).collect();
    let mut cmd = crate::util::shell_command(program, &args);
    cmd.stdin(std::process::Stdio::null()).kill_on_drop(true);
    let out = tokio::time::timeout(Duration::from_secs(8), cmd.output()).await.ok()?.ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout).to_string() + &String::from_utf8_lossy(&out.stderr);
    Some(text.trim().to_string())
}

async fn which(program: &str) -> Option<String> {
    let finder = if cfg!(windows) { "where" } else { "which" };
    run_capture(finder, &[program]).await.and_then(|s| s.lines().next().map(|l| l.trim().to_string()))
}

/// macOS ships `/usr/bin/git`, `/usr/bin/python3` and friends as stubs. Until the Xcode Command
/// Line Tools are installed, running one opens Apple's "install developer tools" dialog, so a
/// probe must not run them. `xcode-select -p` tells whether the tools are there, without a dialog.
#[cfg(target_os = "macos")]
async fn is_missing_xcode_stub(path: &str) -> bool {
    const STUBS: [&str; 4] = ["/usr/bin/git", "/usr/bin/python3", "/usr/bin/pip3", "/usr/bin/make"];
    if !STUBS.contains(&path) {
        return false;
    }
    let mut cmd = tokio::process::Command::new("/usr/bin/xcode-select");
    cmd.arg("-p").stdin(std::process::Stdio::null()).stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null());
    !matches!(cmd.status().await, Ok(s) if s.success())
}

async fn probe_runtime(id: &str, name: &str, program: &str) -> Probe {
    let path = which(program).await;
    #[cfg(target_os = "macos")]
    if let Some(p) = &path {
        if is_missing_xcode_stub(p).await {
            return Probe {
                id: id.into(),
                name: name.into(),
                found: false,
                version: Some("needs Xcode Command Line Tools".into()),
                path: Some("install with: xcode-select --install".into()),
            };
        }
    }
    let version = if path.is_some() {
        run_capture(program, &["--version"]).await.and_then(|v| v.lines().next().map(String::from))
    } else {
        None
    };
    Probe { id: id.into(), name: name.into(), found: path.is_some(), version, path }
}

/// The Mac's GPU, read once per session: it doesn't change, and some ways of asking are not free.
async fn mac_gpus() -> Vec<Gpu> {
    static CACHE: std::sync::Mutex<Option<Vec<Gpu>>> = std::sync::Mutex::new(None);
    if let Some(list) = CACHE.lock().unwrap().clone() {
        return list;
    }
    let list = match apple_silicon_gpu().await {
        Some(gpu) => vec![gpu],
        // Intel Macs: only system_profiler names their graphics cards.
        None => system_profiler_gpus().await,
    };
    if !list.is_empty() {
        *CACHE.lock().unwrap() = Some(list.clone());
    }
    list
}

/// Apple silicon GPU from the I/O registry (`ioreg`), e.g. "Apple M4 Pro (20-core GPU)". Unlike
/// `system_profiler SPDisplaysDataType`, this doesn't probe the displays, which can make the
/// screen blink.
async fn apple_silicon_gpu() -> Option<Gpu> {
    if !cfg!(target_arch = "aarch64") {
        return None;
    }
    let out = run_capture("/usr/sbin/ioreg", &["-rc", "AGXAccelerator", "-d", "1"]).await.unwrap_or_default();
    let (model, cores) = parse_agx(&out);
    let model = match model {
        Some(m) => m,
        None => run_capture("/usr/sbin/sysctl", &["-n", "machdep.cpu.brand_string"]).await?,
    };
    // Apple chips share the Mac's RAM, so there's no separate VRAM figure.
    Some(Gpu {
        name: gpu_name(model.trim(), cores),
        vram_total_mb: None,
        vram_used_mb: None,
        driver: Some("Metal".into()),
        utilization: None,
        temperature: None,
    })
}

/// The chip's name and GPU core count from `ioreg -rc AGXAccelerator` output.
fn parse_agx(out: &str) -> (Option<String>, Option<u32>) {
    let field = |re: &str| regex::Regex::new(re).ok()?.captures(out).map(|c| c[1].to_string());
    (field(r#""model" = "([^"]+)""#), field(r#""gpu-core-count" = (\d+)"#).and_then(|c| c.parse().ok()))
}

fn gpu_name(model: &str, cores: Option<u32>) -> String {
    match cores {
        Some(c) => format!("{model} ({c}-core GPU)"),
        None => format!("{model} GPU"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_apple_gpu_from_ioreg() {
        let out = r#"+-o AGXAcceleratorG16X  <class AGXAcceleratorG16X, id 0x1000007a2, registered, matched, active, busy 0 (0 ms), retain 52>
    {
      "IOClass" = "AGXAcceleratorG16X"
      "gpu-core-count" = 20
      "IOMatchCategory" = "IOAccelerator"
      "model" = "Apple M4 Pro"
    }"#;
        let (model, cores) = parse_agx(out);
        assert_eq!(gpu_name(&model.unwrap(), cores), "Apple M4 Pro (20-core GPU)");
        assert_eq!(parse_agx("nothing here"), (None, None));
    }
}

/// Intel Macs' graphics cards from `system_profiler`. It probes the displays, which can make the
/// screen blink, so it only runs once per session (see `mac_gpus`).
async fn system_profiler_gpus() -> Vec<Gpu> {
    let Some(json) = run_capture("/usr/sbin/system_profiler", &["SPDisplaysDataType", "-json"]).await else {
        return Vec::new();
    };
    let v: serde_json::Value = serde_json::from_str(&json).unwrap_or_default();
    v.get("SPDisplaysDataType")
        .and_then(|a| a.as_array())
        .into_iter()
        .flatten()
        .map(|g| {
            let s = |k: &str| g.get(k).and_then(|x| x.as_str()).map(String::from);
            let model = s("sppci_model").or_else(|| s("_name")).unwrap_or_else(|| "GPU".into());
            let name = match s("sppci_cores") {
                Some(c) => format!("{model} ({c}-core GPU)"),
                None => model,
            };
            // Dedicated memory like "4 GB" or "1536 MB".
            let vram = s("spdisplays_vram").or_else(|| s("spdisplays_vram_shared")).and_then(|t| {
                let mut it = t.split_whitespace();
                let n: f64 = it.next()?.parse().ok()?;
                let mb = if it.next()?.eq_ignore_ascii_case("GB") { n * 1024.0 } else { n };
                Some(mb as u64)
            });
            Gpu {
                name,
                vram_total_mb: vram,
                vram_used_mb: None,
                driver: s("spdisplays_mtlgpufamilysupport").map(|m| m.replace("spdisplays_", "").replace("metal", "Metal ")),
                utilization: None,
                temperature: None,
            }
        })
        .collect()
}

async fn gpus() -> (Vec<Gpu>, Option<String>) {
    if cfg!(target_os = "macos") {
        return (mac_gpus().await, None);
    }
    let query = "--query-gpu=name,memory.total,memory.used,driver_version,utilization.gpu,temperature.gpu";
    if let Some(csv) = run_capture("nvidia-smi", &[query, "--format=csv,noheader,nounits"]).await {
        let list = csv
            .lines()
            .map(|l| {
                let f: Vec<&str> = l.split(',').map(str::trim).collect();
                let n = |i: usize| f.get(i).and_then(|v| v.parse().ok());
                Gpu {
                    name: f.first().unwrap_or(&"GPU").to_string(),
                    vram_total_mb: n(1),
                    vram_used_mb: n(2),
                    driver: f.get(3).map(|s| s.to_string()),
                    utilization: n(4),
                    temperature: n(5),
                }
            })
            .collect();
        let cuda = run_capture("nvidia-smi", &[]).await.and_then(|t| crate::engine::parse_cuda_version(&t));
        return (list, cuda);
    }
    // No NVIDIA tools: fall back to the adapter names Windows knows about.
    #[cfg(windows)]
    if let Some(names) = run_capture(
        "powershell.exe",
        &["-NoProfile", "-Command", "(Get-CimInstance Win32_VideoController).Name"],
    )
    .await
    {
        return (
            names
                .lines()
                .filter(|l| !l.trim().is_empty())
                .map(|l| Gpu {
                    name: l.trim().into(),
                    vram_total_mb: None,
                    vram_used_mb: None,
                    driver: None,
                    utilization: None,
                    temperature: None,
                })
                .collect(),
            None,
        );
    }
    (Vec::new(), None)
}

fn dir_size(p: &Path) -> u64 {
    walkdir::WalkDir::new(p)
        .into_iter()
        .filter_map(Result::ok)
        .filter_map(|e| e.metadata().ok())
        .filter(|m| m.is_file())
        .map(|m| m.len())
        .sum()
}

pub(crate) fn disk_for(path: &Path, disks: Option<&sysinfo::Disks>) -> (Option<u64>, Option<u64>) {
    let Some(disks) = disks else { return (None, None) };
    let p = dunce::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    disks
        .iter()
        .filter(|d| p.starts_with(d.mount_point()))
        .max_by_key(|d| d.mount_point().as_os_str().len())
        .map(|d| (Some(d.available_space()), Some(d.total_space())))
        .unwrap_or((None, None))
}

/// Newest install of an app under Program Files whose folder starts with `folder_prefix`.
#[cfg(windows)]
fn find_windows_app(parent: &str, folder_prefix: &str, exe_regex: &str) -> Option<(PathBuf, String)> {
    let re = regex::Regex::new(exe_regex).ok()?;
    let mut found: Vec<(PathBuf, String)> = Vec::new();
    for base in [std::env::var_os("ProgramFiles"), std::env::var_os("ProgramFiles(x86)")].into_iter().flatten() {
        let root = PathBuf::from(base).join(parent);
        let Ok(entries) = std::fs::read_dir(&root) else { continue };
        for dir in entries.filter_map(Result::ok) {
            let folder = dir.file_name().to_string_lossy().to_string();
            if !dir.path().is_dir() || !folder.starts_with(folder_prefix) {
                continue;
            }
            for e in walkdir::WalkDir::new(dir.path()).max_depth(2).into_iter().filter_map(Result::ok) {
                if e.file_type().is_file() && re.is_match(&e.file_name().to_string_lossy()) {
                    found.push((e.into_path(), folder.clone()));
                }
            }
        }
    }
    found.sort_by(|a, b| a.1.cmp(&b.1));
    found.pop()
}

/// One installed program as Windows lists it (Apps & features or the Microsoft Store).
#[cfg(windows)]
#[derive(serde::Deserialize, Debug)]
struct InstalledApp {
    #[allow(dead_code)] // kept for debugging output
    name: String,
    version: Option<String>,
    location: Option<String>,
    exe: Option<String>,
}

/// Lists installed apps whose name contains `pattern`: the uninstall registry (machine and
/// per-user, any drive) plus Microsoft Store packages.
#[cfg(windows)]
async fn windows_installed(pattern: &str) -> Vec<InstalledApp> {
    let script = format!(
        r#"$p='{pattern}'; $r=@()
$keys='HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\*','HKLM:\SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall\*','HKCU:\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\*'
Get-ItemProperty $keys -EA SilentlyContinue | ?{{ $_.DisplayName -like "*$p*" }} | %{{ $r += [pscustomobject]@{{ name=$_.DisplayName; version=$_.DisplayVersion; location=$_.InstallLocation; exe=(($_.DisplayIcon -split ',')[0] -replace '"','') }} }}
Get-AppxPackage -Name "*$p*" -EA SilentlyContinue | %{{ $r += [pscustomobject]@{{ name=$_.Name; version=$_.Version.ToString(); location=$_.InstallLocation; exe=$null }} }}
ConvertTo-Json -InputObject @($r) -Compress"#
    );
    let Some(out) = run_capture("powershell.exe", &["-NoProfile", "-NonInteractive", "-Command", &script]).await else {
        return Vec::new();
    };
    serde_json::from_str(&out).unwrap_or_default()
}

/// Finds the newest installed copy of `id` ("blender" or "gimp"): its executable and version.
#[cfg(windows)]
async fn find_installed_windows_app(id: &str) -> Option<(String, Option<String>)> {
    let exe_re = match id {
        "blender" => regex::Regex::new(r"(?i)^blender\.exe$").ok()?,
        "gimp" => regex::Regex::new(r"(?i)^gimp-\d+(\.\d+)*\.exe$").ok()?,
        _ => return None,
    };
    let version_key = |v: &Option<String>| -> Vec<u64> {
        v.as_deref().unwrap_or("0").split(|c: char| !c.is_ascii_digit()).filter_map(|n| n.parse().ok()).collect()
    };
    let mut apps = windows_installed(id).await;
    apps.sort_by_key(|a| version_key(&a.version));
    for app in apps.into_iter().rev() {
        // Prefer the executable the uninstaller points to, else search the install folder.
        let exe = app
            .exe
            .as_deref()
            .map(PathBuf::from)
            .filter(|p| p.is_file() && exe_re.is_match(&p.file_name().unwrap_or_default().to_string_lossy()))
            .or_else(|| {
                let dir = PathBuf::from(app.location.as_deref()?.trim());
                walkdir::WalkDir::new(dir)
                    .max_depth(3)
                    .into_iter()
                    .filter_map(Result::ok)
                    .find(|e| e.file_type().is_file() && exe_re.is_match(&e.file_name().to_string_lossy()))
                    .map(|e| e.into_path())
            });
        if let Some(exe) = exe {
            // Store versions look like 5.3.0.0; trim trailing ".0" parts for display.
            let version = app.version.map(|v| {
                let mut parts: Vec<&str> = v.split('.').collect();
                while parts.len() > 2 && parts.last() == Some(&"0") {
                    parts.pop();
                }
                parts.join(".")
            });
            return Some((exe.to_string_lossy().into_owned(), version));
        }
    }
    None
}

/// Newest `<name>*.app` in /Applications or ~/Applications, with its version from Info.plist.
#[cfg(target_os = "macos")]
async fn find_mac_app(prefix: &str) -> Option<(PathBuf, Option<String>)> {
    let mut roots = vec![PathBuf::from("/Applications")];
    if let Some(home) = std::env::var_os("HOME") {
        roots.push(PathBuf::from(home).join("Applications"));
    }
    let mut found: Vec<PathBuf> = roots
        .iter()
        .filter_map(|r| std::fs::read_dir(r).ok())
        .flat_map(|d| d.filter_map(Result::ok))
        .map(|e| e.path())
        .filter(|p| {
            let n = p.file_name().map(|n| n.to_string_lossy().to_lowercase()).unwrap_or_default();
            n.starts_with(&prefix.to_lowercase()) && n.ends_with(".app")
        })
        .collect();
    found.sort();
    let app = found.pop()?;
    let plist = app.join("Contents").join("Info.plist");
    let version = run_capture("/usr/bin/defaults", &["read", &plist.to_string_lossy(), "CFBundleShortVersionString"]).await;
    Some((app, version))
}

async fn probe_app(id: &str, name: &str) -> Probe {
    #[cfg(target_os = "macos")]
    {
        let prefix = match id {
            "blender" => "Blender",
            "gimp" => "GIMP",
            _ => name,
        };
        if let Some((path, version)) = find_mac_app(prefix).await {
            return Probe { id: id.into(), name: name.into(), found: true, version, path: Some(path.to_string_lossy().into()) };
        }
    }
    #[cfg(windows)]
    {
        // What Windows reports as installed: covers any drive, per-user installs and Store apps.
        if let Some((path, version)) = find_installed_windows_app(id).await {
            return Probe { id: id.into(), name: name.into(), found: true, version, path: Some(path) };
        }
        // Fallback: scan Program Files folders.
        let hit = match id {
            "blender" => find_windows_app("Blender Foundation", "Blender", r"(?i)^blender\.exe$"),
            "gimp" => find_windows_app("", "GIMP", r"(?i)^gimp-\d+(\.\d+)?\.exe$"),
            _ => None,
        };
        if let Some((path, folder)) = hit {
            let version = regex::Regex::new(r"\d+(\.\d+)*")
                .ok()
                .and_then(|r| r.find(&folder).map(|m| m.as_str().to_string()))
                .or_else(|| {
                    path.file_stem()
                        .and_then(|s| s.to_str())
                        .and_then(|s| s.split('-').nth(1))
                        .map(String::from)
                });
            return Probe { id: id.into(), name: name.into(), found: true, version, path: Some(path.to_string_lossy().into()) };
        }
    }
    let path = which(id).await;
    Probe { id: id.into(), name: name.into(), found: path.is_some(), version: None, path }
}

pub async fn collect(state: &AppState) -> EnvInfo {
    let mut sys = sysinfo::System::new().ok();
    if let Some(s) = sys.as_mut() {
        s.refresh_memory();
        s.refresh_cpu_all();
    }
    let disks = sysinfo::Disks::new_with_refreshed_list().ok();

    let models = state.models_dir().await;
    let mut storage = Vec::new();
    for (label, path) in [
        ("Models", models.clone()),
        ("Engine", state.root.join("engine")),
        ("Chats", state.conversations_dir()),
        ("App data", state.root.clone()),
    ] {
        let (free, total) = disk_for(&path, disks.as_ref());
        let p = path.clone();
        let used = tokio::task::spawn_blocking(move || dir_size(&p)).await.unwrap_or(0);
        storage.push(Storage { label: label.into(), path: path.to_string_lossy().into(), used_bytes: used, disk_free: free, disk_total: total });
    }

    let (gpu_list, cuda) = gpus().await;
    let runtimes = futures_util::future::join_all([
        probe_runtime("uv", "uv / uvx", "uvx"),
        probe_runtime("node", "Node.js", "node"),
        probe_runtime("npx", "npx", "npx"),
        probe_runtime("python", "Python", if cfg!(windows) { "python" } else { "python3" }),
        probe_runtime("git", "Git", "git"),
    ])
    .await;
    let apps = futures_util::future::join_all([probe_app("blender", "Blender"), probe_app("gimp", "GIMP")]).await;
    let dev_apps = crate::apps::detect().await;

    EnvInfo {
        app_version: env!("CARGO_PKG_VERSION").into(),
        os: sysinfo::System::long_os_version().unwrap_or_else(|_| std::env::consts::OS.into()),
        arch: std::env::consts::ARCH.into(),
        hostname: sysinfo::System::host_name().unwrap_or_default(),
        cpu: sys
            .as_ref()
            .and_then(|s| s.cpus().first().map(|c| c.brand().trim().to_string()))
            .unwrap_or_default(),
        cores: sysinfo::System::physical_core_count().unwrap_or(0),
        threads: sys.as_ref().map(|s| s.cpus().len()).unwrap_or(0),
        ram_total: sys.as_ref().map(|s| s.total_memory()).unwrap_or(0),
        ram_available: sys.as_ref().map(|s| s.available_memory()).unwrap_or(0),
        gpus: gpu_list,
        cuda_version: cuda,
        storage,
        runtimes,
        apps,
        dev_apps,
    }
}

/// Fixed setup commands the Connectors page can run. The UI only picks an id; it can't run arbitrary commands.
pub async fn run_setup(task: &str) -> anyhow::Result<String> {
    let (program, args): (&str, Vec<&str>) = match task {
        "install-uv" if cfg!(windows) => (
            "powershell.exe",
            vec!["-NoProfile", "-ExecutionPolicy", "ByPass", "-Command", "irm https://astral.sh/uv/install.ps1 | iex"],
        ),
        "install-uv" => ("sh", vec!["-c", "curl -LsSf https://astral.sh/uv/install.sh | sh"]),
        "repair-python" => ("uv", vec!["python", "install", "--reinstall", "3.12"]),
        "blender-addon" => ("uvx", vec!["--python", "3.12", "mcp-for-blender", "install-addon"]),
        "gimp-plugin" => ("uvx", vec!["--python", "3.12", "gimp-mcp-plugin@latest", "install-plugin"]),
        _ => bail!("unknown setup task `{task}`"),
    };
    let args: Vec<String> = args.into_iter().map(String::from).collect();
    let mut cmd = crate::util::shell_command(program, &args);
    cmd.stdin(std::process::Stdio::null()).kill_on_drop(true);
    let out = tokio::time::timeout(Duration::from_secs(600), cmd.output())
        .await
        .map_err(|_| anyhow::anyhow!("setup timed out"))??;
    let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    if !out.status.success() {
        bail!("{}", crate::util::truncate(text.trim(), 4000));
    }
    Ok(crate::util::truncate(text.trim(), 4000))
}
