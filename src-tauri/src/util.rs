use std::path::{Path, PathBuf};

use serde::Serialize;

pub fn now_ms() -> i64 {
    chrono::Utc::now().timestamp_millis()
}

/// Writes JSON to a temp file and renames it into place so a crash never leaves a half-written file.
pub fn write_json_atomic<T: Serialize>(path: &Path, value: &T) -> anyhow::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, serde_json::to_vec_pretty(value)?)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// Puts the folder `new` in place of `current` (both in the same parent folder): `current` is
/// moved aside, `new` renamed into its place, then the old one deleted. Nothing is deleted until
/// the new one is in place, so a failure leaves `current` as it was. Windows refuses to move a
/// folder while a program still has one of its files open (a server that's just been stopped, an
/// antivirus scan), so that's retried for a few seconds.
pub async fn replace_dir(current: &Path, new: &Path) -> anyhow::Result<()> {
    use anyhow::Context;
    let name = current.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    let parent = current.parent().ok_or_else(|| anyhow::anyhow!("{} has no parent folder", current.display()))?;
    // Old copies an earlier swap couldn't delete (a file was still in use then).
    if let Ok(entries) = std::fs::read_dir(parent) {
        for e in entries.filter_map(Result::ok) {
            if e.file_name().to_string_lossy().starts_with(&format!("{name}.old-")) {
                let _ = tokio::fs::remove_dir_all(e.path()).await;
            }
        }
    }
    let old = parent.join(format!("{name}.old-{}", now_ms()));
    if current.exists() {
        let mut tries = 0;
        loop {
            match tokio::fs::rename(current, &old).await {
                Ok(()) => break,
                Err(_) if tries < 20 => {
                    tries += 1;
                    tokio::time::sleep(std::time::Duration::from_millis(500)).await;
                }
                Err(e) => {
                    return Err(e).with_context(|| {
                        format!(
                            "{} is still in use, so it wasn't replaced (it still works as before). Close any program \
                             running from it, or restart AlienLink, then try again",
                            current.display()
                        )
                    });
                }
            }
        }
    }
    if let Err(e) = tokio::fs::rename(new, current).await {
        // Put the old one back, so nothing is lost.
        let _ = tokio::fs::rename(&old, current).await;
        return Err(e).context("couldn't move the new files into place");
    }
    // Best effort: what can't be deleted now goes on the next swap.
    let _ = tokio::fs::remove_dir_all(&old).await;
    Ok(())
}

/// Truncates to at most `max` bytes on a char boundary, noting how much was cut.
pub fn truncate(s: &str, max: usize) -> String {
    if s.len() <= max {
        return s.to_string();
    }
    let mut end = max;
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}\n\n[... truncated {} bytes]", &s[..end], s.len() - end)
}

/// PATH plus the folders where tools like uv, cargo and Node usually live. A GUI app started
/// from Finder or the Dock on macOS only gets `/usr/bin:/bin:/usr/sbin:/sbin`, and on any
/// platform an app started before a tool was installed won't see it, so `npx` and `uvx` would
/// fail with "No such file or directory".
pub fn augmented_path() -> std::ffi::OsString {
    let mut paths: Vec<PathBuf> =
        std::env::var_os("PATH").map(|p| std::env::split_paths(&p).collect()).unwrap_or_default();
    let mut add = |p: PathBuf| {
        if !paths.contains(&p) {
            paths.push(p);
        }
    };
    // The user's login shell PATH covers Homebrew, nvm, fnm, volta, asdf and anything else
    // they set up in their shell profile.
    #[cfg(not(windows))]
    for p in login_shell_path() {
        add(p.clone());
    }
    // Node.js that AlienLink installed itself (Connectors › Install Node.js).
    if let Some(node) = node_dir() {
        add(if cfg!(windows) { node } else { node.join("bin") });
    }
    let home = std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" }).map(PathBuf::from);
    if let Some(home) = &home {
        add(home.join(".local").join("bin"));
        add(home.join(".cargo").join("bin"));
    }
    #[cfg(windows)]
    if let Some(pf) = std::env::var_os("ProgramFiles") {
        add(PathBuf::from(pf).join("nodejs"));
    }
    // Fallbacks in case the login shell couldn't be read.
    #[cfg(not(windows))]
    {
        add(PathBuf::from("/opt/homebrew/bin"));
        add(PathBuf::from("/usr/local/bin"));
        if let Some(home) = &home {
            add(home.join(".volta").join("bin"));
            if let Some(nvm) = newest_nvm_node(home) {
                add(nvm);
            }
        }
    }
    std::env::join_paths(paths).unwrap_or_default()
}

/// Where AlienLink installs its own Node.js: `~/.alienlink/node`.
pub fn node_dir() -> Option<PathBuf> {
    let home = std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" })?;
    Some(PathBuf::from(home).join(".alienlink").join("node"))
}

/// PATH as the user's login shell sets it, read once and cached.
#[cfg(not(windows))]
fn login_shell_path() -> &'static [PathBuf] {
    static CACHE: std::sync::OnceLock<Vec<PathBuf>> = std::sync::OnceLock::new();
    CACHE.get_or_init(|| read_login_shell_path().unwrap_or_default())
}

#[cfg(not(windows))]
fn read_login_shell_path() -> Option<Vec<PathBuf>> {
    use std::io::Read;
    use std::time::{Duration, Instant};

    // Shell profiles can print banners, so the PATH is wrapped in markers.
    const MARK: &str = "__ALIENLINK_PATH__";
    let shell = std::env::var_os("SHELL").filter(|s| !s.is_empty()).unwrap_or_else(|| "/bin/zsh".into());
    let mut child = std::process::Command::new(shell)
        .args(["-ilc", &format!("printf '{MARK}%s{MARK}' \"$PATH\"")])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .ok()?;
    // A profile that waits for input must not hang the app.
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(50)),
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    }
    let mut out = String::new();
    child.stdout.take()?.read_to_string(&mut out).ok()?;
    let inner = out.split(MARK).nth(1)?;
    Some(std::env::split_paths(inner).filter(|p| p.is_absolute()).collect())
}

/// `~/.nvm/versions/node/<newest>/bin`, if nvm is installed.
#[cfg(not(windows))]
fn newest_nvm_node(home: &Path) -> Option<PathBuf> {
    let version = |name: &str| -> Vec<u64> {
        name.trim_start_matches('v').split('.').map(|n| n.parse().unwrap_or(0)).collect()
    };
    std::fs::read_dir(home.join(".nvm").join("versions").join("node"))
        .ok()?
        .filter_map(Result::ok)
        .map(|e| e.path().join("bin"))
        .filter(|bin| bin.is_dir())
        .max_by_key(|bin| version(&bin.parent().and_then(|p| p.file_name()).unwrap_or_default().to_string_lossy()))
}

/// Starts a child in its own process group on macOS and Linux, so ending the group also ends
/// whatever the child started (npx → node, sh → its commands). Call before `spawn`.
pub fn own_process_group(cmd: &mut tokio::process::Command) {
    #[cfg(unix)]
    cmd.process_group(0);
    #[cfg(not(unix))]
    let _ = cmd;
}

/// macOS/Linux: ends a whole process group started with [`own_process_group`]. Windows: no-op
/// (`kill_on_drop` and the job object cover it).
pub fn end_process_group(pid: Option<u32>) {
    #[cfg(unix)]
    if let Some(pid) = pid {
        let _ = std::process::Command::new("/bin/kill")
            .args(["-KILL", "--", &format!("-{pid}")])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status();
    }
    #[cfg(not(unix))]
    let _ = pid;
}

/// Returned by [`tie_to_app`]. Dropping it means AlienLink ended or stopped watching the process
/// itself, so the watchdog forgets it (a later process could reuse its id).
#[must_use]
pub struct AppTie(#[cfg_attr(not(unix), allow(dead_code))] Option<u32>);

impl Drop for AppTie {
    fn drop(&mut self) {
        #[cfg(unix)]
        if let Some(pid) = self.0 {
            watchdog_send(&format!("del {pid}"));
        }
    }
}

/// Ties a child process (and anything it starts) to AlienLink's lifetime, so it ends when
/// AlienLink exits for any reason, including a crash or being killed, and llama-server can't be
/// left holding GPU memory. Keep the returned [`AppTie`] as long as the child runs.
/// - Windows: the child joins a job object that kills its processes when AlienLink's ends.
/// - macOS/Linux: a watchdog process ends the child's process group (see
///   [`own_process_group`]) once AlienLink is gone.
pub fn tie_to_app(child: &tokio::process::Child) -> AppTie {
    #[cfg(unix)]
    if let Some(pid) = child.id() {
        if watchdog_send(&format!("add {pid}")) {
            return AppTie(Some(pid));
        }
    }
    #[cfg(windows)]
    {
        use std::sync::OnceLock;
        use windows_sys::Win32::System::JobObjects::{
            AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
            JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation, SetInformationJobObject,
        };
        // The job handle is never closed while we run; Windows closes it when the process ends,
        // which is what triggers the kill.
        static JOB: OnceLock<usize> = OnceLock::new();
        let job = *JOB.get_or_init(|| unsafe {
            let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
            if job.is_null() {
                return 0;
            }
            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            SetInformationJobObject(
                job,
                JobObjectExtendedLimitInformation,
                &info as *const _ as *const std::ffi::c_void,
                std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            );
            job as usize
        });
        if let (true, Some(handle)) = (job != 0, child.raw_handle()) {
            unsafe {
                AssignProcessToJobObject(job as _, handle as _);
            }
        }
    }
    #[cfg(not(any(unix, windows)))]
    let _ = child;
    AppTie(None)
}

/// macOS and Linux have no job objects, and a process killed with SIGKILL (Force Quit, a crash)
/// gets no chance to clean up. So AlienLink starts one small `sh` watchdog in its own process
/// group and tells it, over a pipe, which process groups to end. When AlienLink ends for any
/// reason the system closes the pipe; the watchdog reads end-of-file and ends those groups:
/// SIGTERM first so llama-server can free GPU memory cleanly, SIGKILL two seconds later.
/// It doesn't poll, so it costs nothing while AlienLink runs.
#[cfg(unix)]
const WATCHDOG_SCRIPT: &str = r#"
groups=" "
while read -r op g; do
  case "$op" in
    add) groups="$groups$g " ;;
    del) keep=" "; for x in $groups; do [ "$x" = "$g" ] || keep="$keep$x "; done; groups=$keep ;;
  esac
done
for g in $groups; do kill -TERM -- "-$g" 2>/dev/null; done
sleep 2
for g in $groups; do kill -KILL -- "-$g" 2>/dev/null; done
"#;

/// Sends one line to the watchdog, starting it on first use. False if it couldn't be started.
#[cfg(unix)]
fn watchdog_send(line: &str) -> bool {
    use std::io::Write;
    use std::sync::{Mutex, OnceLock};
    static PIPE: OnceLock<Mutex<Option<std::process::ChildStdin>>> = OnceLock::new();
    let pipe = PIPE.get_or_init(|| {
        use std::os::unix::process::CommandExt;
        // std opens the pipe close-on-exec, so other children never hold its write end open,
        // and the watchdog sees end-of-file exactly when AlienLink is gone.
        let child = std::process::Command::new("/bin/sh")
            .args(["-c", WATCHDOG_SCRIPT])
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            // Its own group, so Ctrl+C on `npm run tauri dev` doesn't take it down with the app.
            .process_group(0)
            .spawn();
        Mutex::new(child.ok().and_then(|mut c| c.stdin.take()))
    });
    let mut pipe = pipe.lock().unwrap_or_else(|e| e.into_inner());
    match pipe.as_mut() {
        Some(w) => writeln!(w, "{line}").is_ok(),
        None => false,
    }
}

/// A command that resolves `.cmd`/`.bat` shims (npx, uvx…) on Windows by going through cmd.exe.
pub fn shell_command(program: &str, args: &[String]) -> tokio::process::Command {
    let mut c = if cfg!(windows) && !program.to_lowercase().ends_with(".exe") {
        let mut c = tokio::process::Command::new("cmd.exe");
        c.arg("/C").arg(program).args(args);
        c
    } else {
        let mut c = tokio::process::Command::new(program);
        c.args(args);
        c
    };
    c.env("PATH", augmented_path());
    for (k, v) in uv_env() {
        c.env(k, v);
    }
    python_utf8(&mut c);
    hide_window(&mut c);
    c
}

/// Waits until every process in `stopping` (already told to end) has exited, dropping each as it
/// does, for up to `limit`. Several callers can wait at once: each returns only when the list is
/// empty (or time is up). Returns false if some were still running at the end.
pub async fn wait_for_exits(stopping: &std::sync::Mutex<Vec<tokio::process::Child>>, limit: std::time::Duration) -> bool {
    let deadline = std::time::Instant::now() + limit;
    loop {
        let left = {
            let mut list = stopping.lock().unwrap();
            list.retain_mut(|c| matches!(c.try_wait(), Ok(None)));
            list.len()
        };
        if left == 0 {
            return true;
        }
        if std::time::Instant::now() >= deadline {
            return false;
        }
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    }
}

/// Ends processes whose program file is inside `dir`: servers left running by an earlier
/// session that was force-quit. Returns how many ended.
pub fn end_processes_in(dir: &Path) -> usize {
    let canonical = dunce::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
    let Ok(mut sys) = sysinfo::System::new() else { return 0 };
    sys.refresh_processes_specifics(
        sysinfo::ProcessesToUpdate::All,
        true,
        sysinfo::ProcessRefreshKind::nothing().with_exe(sysinfo::UpdateKind::Always),
    );
    let me = std::process::id();
    sys.processes()
        .values()
        .filter(|p| p.pid().as_u32() != me && p.exe().is_some_and(|e| is_inside(e, dir, &canonical)))
        .filter(|p| p.kill())
        .count()
}

/// Whether program file `exe` is inside a folder, given as passed in and as its canonical path.
/// Windows reports a program's path the way it was started, which can use short 8.3 names
/// (`C:\Users\LONGNA~1\...`) where the canonical path has the long ones. So the folder is
/// compared in both forms, and a short-named program path is made canonical too.
fn is_inside(exe: &Path, given: &Path, canonical: &Path) -> bool {
    exe.starts_with(given)
        || exe.starts_with(canonical)
        || (exe.to_string_lossy().contains('~') && dunce::canonicalize(exe).is_ok_and(|e| e.starts_with(canonical)))
}

/// Makes Python programs read and write UTF-8. On Windows, Python writes piped output in the
/// old ANSI code page (cp1252), so printing a character like "→" crashes it with
/// UnicodeEncodeError (the Blender add-on installer did). Values the user set are kept.
pub fn python_utf8(cmd: &mut tokio::process::Command) {
    for (k, v) in [("PYTHONUTF8", "1"), ("PYTHONIOENCODING", "utf-8")] {
        if std::env::var_os(k).is_none() {
            cmd.env(k, v);
        }
    }
}

/// uv settings for every process AlienLink starts. uv's managed Python lives under AppData by
/// default and links versions with junctions. When AppData is redirected (for example when the
/// app is started from another packaged app), those links break with "Missing expected target
/// directory". Keeping uv's Python and tools under the user profile avoids that. Values the user
/// set themselves are left alone.
pub fn uv_env() -> Vec<(&'static str, std::ffi::OsString)> {
    let Some(home) = std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" }) else {
        return Vec::new();
    };
    let base = std::path::PathBuf::from(home).join(".alienlink").join("uv");
    [("UV_PYTHON_INSTALL_DIR", "python"), ("UV_TOOL_DIR", "tools")]
        .into_iter()
        .filter(|(k, _)| std::env::var_os(k).is_none())
        .map(|(k, sub)| (k, base.join(sub).into_os_string()))
        .chain(std::iter::once(("UV_PYTHON_PREFERENCE", std::ffi::OsString::from("only-managed"))))
        .filter(|(k, _)| *k != "UV_PYTHON_PREFERENCE" || std::env::var_os(k).is_none())
        .collect()
}

/// Windows: keep child processes from flashing a console window.
#[cfg(windows)]
pub fn hide_window(cmd: &mut tokio::process::Command) {
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    cmd.creation_flags(CREATE_NO_WINDOW);
}

#[cfg(not(windows))]
pub fn hide_window(_cmd: &mut tokio::process::Command) {}


#[cfg(test)]
mod exit_tests {
    use super::*;

    /// A program that runs for a while and does nothing, on Windows and elsewhere.
    fn sleeper() -> tokio::process::Child {
        let mut cmd = if cfg!(windows) {
            let mut c = tokio::process::Command::new("ping");
            c.args(["-n", "30", "127.0.0.1"]);
            c
        } else {
            let mut c = tokio::process::Command::new("sleep");
            c.arg("30");
            c
        };
        cmd.stdout(std::process::Stdio::null()).kill_on_drop(true);
        hide_window(&mut cmd);
        cmd.spawn().unwrap()
    }

    #[tokio::test]
    async fn waits_until_stopped_servers_are_gone() {
        let mut child = sleeper();
        child.start_kill().unwrap();
        let stopping = std::sync::Mutex::new(vec![child]);
        assert!(wait_for_exits(&stopping, std::time::Duration::from_secs(10)).await);
        assert!(stopping.lock().unwrap().is_empty());
        assert!(wait_for_exits(&stopping, std::time::Duration::from_secs(1)).await, "nothing to wait for");
    }

    #[tokio::test]
    async fn a_server_still_running_keeps_the_next_load_waiting() {
        // Not told to stop: still running when time is up, so the wait reports it instead of
        // letting a new model load next to it.
        let stopping = std::sync::Mutex::new(vec![sleeper()]);
        let started = std::time::Instant::now();
        assert!(!wait_for_exits(&stopping, std::time::Duration::from_millis(600)).await);
        assert!(started.elapsed() >= std::time::Duration::from_millis(600));
        assert_eq!(stopping.lock().unwrap().len(), 1);
        stopping.lock().unwrap()[0].start_kill().unwrap();
        assert!(wait_for_exits(&stopping, std::time::Duration::from_secs(10)).await);
    }
}

#[cfg(test)]
mod replace_tests {
    use super::*;

    fn folder(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("alienlink-replace-{name}-{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[tokio::test]
    async fn the_new_folder_takes_the_old_ones_place() {
        let root = folder("swap");
        let (current, new) = (root.join("current"), root.join("incoming"));
        std::fs::create_dir_all(&current).unwrap();
        std::fs::write(current.join("llama-server.exe"), b"old").unwrap();
        std::fs::create_dir_all(&new).unwrap();
        std::fs::write(new.join("llama-server.exe"), b"new").unwrap();
        // Left over from an earlier swap whose old copy couldn't be deleted then.
        std::fs::create_dir_all(root.join("current.old-1")).unwrap();
        replace_dir(&current, &new).await.unwrap();
        assert_eq!(std::fs::read(current.join("llama-server.exe")).unwrap(), b"new");
        assert!(!new.exists());
        let left: Vec<String> = std::fs::read_dir(&root).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().to_string()).collect();
        assert_eq!(left, vec!["current".to_string()], "old copies are cleaned up");
        let _ = std::fs::remove_dir_all(root);
    }

    #[tokio::test]
    async fn a_first_install_has_nothing_to_move_aside() {
        let root = folder("first");
        let (current, new) = (root.join("current"), root.join("incoming"));
        std::fs::create_dir_all(&new).unwrap();
        replace_dir(&current, &new).await.unwrap();
        assert!(current.is_dir() && !new.exists());
        let _ = std::fs::remove_dir_all(root);
    }

    /// What Windows does when a program runs from the folder being replaced, as the old engine
    /// did when installing SYCL failed: run a copy of ping.exe from it. Run with
    /// `cargo test --lib running_program -- --ignored --nocapture`.
    #[cfg(windows)]
    #[tokio::test]
    #[ignore]
    async fn a_running_program_and_its_folder() {
        let root = folder("running");
        let (current, new) = (root.join("current"), root.join("incoming"));
        std::fs::create_dir_all(&current).unwrap();
        std::fs::copy(r"C:\Windows\System32\PING.EXE", current.join("ping.exe")).unwrap();
        std::fs::create_dir_all(&new).unwrap();
        std::fs::write(new.join("ping.exe"), b"new").unwrap();
        let mut child = tokio::process::Command::new(current.join("ping.exe"))
            .args(["-n", "60", "127.0.0.1"])
            .stdout(std::process::Stdio::null())
            .spawn()
            .unwrap();
        // Deleting the folder of a running program: what failed before.
        let deleted = std::fs::remove_dir_all(&current);
        println!("delete while running: {deleted:?}");
        // Moving it aside instead, while it runs.
        let started = std::time::Instant::now();
        let swapped = replace_dir(&current, &new).await;
        println!("swap while running: {swapped:?} after {:.1} s", started.elapsed().as_secs_f32());
        let _ = child.start_kill();
        let _ = child.wait().await;
        if swapped.is_err() {
            // Stopped and waited for, the swap goes through.
            replace_dir(&current, &new).await.unwrap();
            println!("swap after it exited: ok");
        }
        assert_eq!(std::fs::read(current.join("ping.exe")).unwrap(), b"new");
        let _ = std::fs::remove_dir_all(root);
    }

    #[tokio::test]
    async fn when_the_new_one_is_missing_the_old_one_stays() {
        let root = folder("missing");
        let current = root.join("current");
        std::fs::create_dir_all(&current).unwrap();
        std::fs::write(current.join("llama-server.exe"), b"old").unwrap();
        assert!(replace_dir(&current, &root.join("nothing-here")).await.is_err());
        assert_eq!(std::fs::read(current.join("llama-server.exe")).unwrap(), b"old");
        let _ = std::fs::remove_dir_all(root);
    }
}