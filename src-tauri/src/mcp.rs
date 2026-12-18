//! Minimal MCP (Model Context Protocol) client: stdio and streamable-HTTP transports,
//! enough to initialize, list tools and call them.

use std::collections::HashMap;
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use anyhow::{Context, anyhow, bail};
use futures_util::StreamExt;
use serde::Serialize;
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin};
use tokio::sync::{Mutex, oneshot};

use crate::settings::McpServerConfig;

const PROTOCOL_VERSION: &str = "2025-06-18";

#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct McpTool {
    /// Name exposed to the model: mcp__<server>__<tool>.
    pub exposed_name: String,
    pub name: String,
    pub description: String,
    pub input_schema: Value,
}

#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct McpServerStatus {
    pub name: String,
    /// "connecting" | "connected" | "error" | "disabled"
    pub status: String,
    pub error: Option<String>,
    pub tools: Vec<McpTool>,
}

type Pending = Arc<std::sync::Mutex<HashMap<u64, oneshot::Sender<Value>>>>;

enum Transport {
    Stdio {
        stdin: Arc<Mutex<ChildStdin>>,
        pending: Pending,
        child: Mutex<Child>,
        stderr_tail: Arc<std::sync::Mutex<Vec<String>>>,
        /// Ends the server if AlienLink dies. Declared after `child`, so it's dropped after it.
        _tie: crate::util::AppTie,
    },
    Http {
        client: reqwest::Client,
        url: String,
        headers: HashMap<String, String>,
        session: std::sync::Mutex<Option<String>>,
    },
}

struct Connection {
    transport: Transport,
    next_id: AtomicU64,
    tools: Vec<McpTool>,
}

#[derive(Default)]
pub struct McpManager {
    connections: Mutex<HashMap<String, Arc<Connection>>>,
    statuses: std::sync::Mutex<Vec<McpServerStatus>>,
}

fn sanitize(s: &str) -> String {
    s.chars().map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' }).collect()
}

fn exposed(server: &str, tool: &str) -> String {
    let mut n = format!("mcp__{}__{}", sanitize(server), sanitize(tool));
    n.truncate(64);
    n
}

impl McpManager {
    pub fn statuses(&self) -> Vec<McpServerStatus> {
        self.statuses.lock().unwrap().clone()
    }

    /// OpenAI-style tool definitions for the connected servers in `only` (all of them when None).
    pub fn tool_definitions(&self, only: Option<&[String]>) -> Vec<Value> {
        self.statuses
            .lock()
            .unwrap()
            .iter()
            .filter(|s| s.status == "connected" && only.is_none_or(|o| o.iter().any(|n| n == &s.name)))
            .flat_map(|s| s.tools.iter())
            .map(|t| {
                json!({ "type": "function", "function": {
                    "name": t.exposed_name,
                    "description": t.description,
                    "parameters": t.input_schema,
                }})
            })
            .collect()
    }

    pub async fn shutdown(&self) {
        let conns: Vec<Arc<Connection>> = self.connections.lock().await.drain().map(|(_, c)| c).collect();
        for c in conns {
            if let Transport::Stdio { child, .. } = &c.transport {
                let _ = child.lock().await.start_kill();
            }
        }
    }

    /// Disconnects everything and connects the enabled servers from `configs` in parallel.
    pub async fn reload(&self, http: &reqwest::Client, configs: Vec<McpServerConfig>) {
        self.shutdown().await;
        *self.statuses.lock().unwrap() = configs
            .iter()
            .map(|c| McpServerStatus {
                name: c.name.clone(),
                status: if c.enabled { "connecting" } else { "disabled" }.into(),
                error: None,
                tools: vec![],
            })
            .collect();

        let tasks = configs.into_iter().filter(|c| c.enabled).map(|cfg| {
            let http = http.clone();
            async move {
                let res = tokio::time::timeout(Duration::from_secs(60), connect(&cfg, http)).await;
                (cfg.name.clone(), res.unwrap_or_else(|_| Err(anyhow!("timed out connecting"))))
            }
        });
        for (name, res) in futures_util::future::join_all(tasks).await {
            let status = match res {
                Ok(conn) => {
                    let tools = conn.tools.clone();
                    self.connections.lock().await.insert(name.clone(), Arc::new(conn));
                    McpServerStatus { name: name.clone(), status: "connected".into(), error: None, tools }
                }
                Err(e) => McpServerStatus { name: name.clone(), status: "error".into(), error: Some(format!("{e:#}")), tools: vec![] },
            };
            if let Some(s) = self.statuses.lock().unwrap().iter_mut().find(|s| s.name == name) {
                *s = status;
            }
        }
    }

    pub async fn call(&self, exposed_name: &str, args: Value) -> anyhow::Result<McpOutput> {
        let (server, tool) = {
            let statuses = self.statuses.lock().unwrap();
            statuses
                .iter()
                .find_map(|s| s.tools.iter().find(|t| t.exposed_name == exposed_name).map(|t| (s.name.clone(), t.name.clone())))
                .ok_or_else(|| anyhow!("MCP tool `{exposed_name}` isn't available"))?
        };
        let conn = self
            .connections
            .lock()
            .await
            .get(&server)
            .cloned()
            .ok_or_else(|| anyhow!("MCP server `{server}` isn't connected"))?;
        let args = if args.is_object() { args } else { json!({}) };
        let result = conn
            .request("tools/call", json!({ "name": tool, "arguments": args }), Duration::from_secs(300))
            .await?;
        let output = read_content(&result);
        if result.get("isError").and_then(Value::as_bool).unwrap_or(false) {
            bail!("{}", output.text);
        }
        Ok(McpOutput { text: crate::util::truncate(&output.text, 24_000), images: output.images })
    }
}

/// What an MCP tool returned: its text, and the images among its content (a Blender render, a
/// screenshot, asset previews).
#[derive(Debug, Default)]
pub struct McpOutput {
    pub text: String,
    pub images: Vec<crate::store::ImageInput>,
}

/// Splits a `tools/call` result into text and images. Each image leaves a marker in the text,
/// so the model knows where it came from.
fn read_content(result: &Value) -> McpOutput {
    let Some(items) = result.get("content").and_then(Value::as_array) else {
        return McpOutput { text: result.to_string(), images: Vec::new() };
    };
    let mut images = Vec::new();
    let text = items
        .iter()
        .map(|i| match i.get("type").and_then(Value::as_str) {
            Some("text") => i.get("text").and_then(Value::as_str).unwrap_or("").to_string(),
            Some("image") => match (i.get("data").and_then(Value::as_str), i.get("mimeType").and_then(Value::as_str)) {
                (Some(data), Some(mime)) => {
                    images.push(crate::store::ImageInput { mime: mime.to_string(), data: data.to_string() });
                    format!("[image {}]", images.len())
                }
                _ => "[image content]".to_string(),
            },
            Some(other) => format!("[{other} content]"),
            None => i.to_string(),
        })
        .collect::<Vec<_>>()
        .join("\n");
    McpOutput { text, images }
}

#[cfg(test)]
mod content_tests {
    use super::*;

    #[test]
    fn images_are_kept_and_marked_in_the_text() {
        let result = json!({ "content": [
            { "type": "text", "text": "Rendered the scene from 2 sides." },
            { "type": "image", "data": "iVBORw0KGgo=", "mimeType": "image/png" },
            { "type": "image", "data": "/9j/4AAQ", "mimeType": "image/jpeg" },
            { "type": "resource", "resource": {} }
        ]});
        let out = read_content(&result);
        assert_eq!(out.text, "Rendered the scene from 2 sides.\n[image 1]\n[image 2]\n[resource content]");
        assert_eq!(out.images.len(), 2);
        assert_eq!((out.images[0].mime.as_str(), out.images[0].data.as_str()), ("image/png", "iVBORw0KGgo="));
        assert_eq!(out.images[1].mime, "image/jpeg");
        assert_eq!(read_content(&json!({ "other": 1 })).text, "{\"other\":1}");
    }
}

async fn connect(cfg: &McpServerConfig, http: reqwest::Client) -> anyhow::Result<Connection> {
    let transport = if cfg.transport == "http" {
        if cfg.url.trim().is_empty() {
            bail!("no URL set");
        }
        Transport::Http { client: http, url: cfg.url.trim().into(), headers: cfg.headers.clone(), session: Default::default() }
    } else {
        spawn_stdio(cfg)?
    };
    let mut conn = Connection { transport, next_id: AtomicU64::new(1), tools: vec![] };

    conn.request(
        "initialize",
        json!({
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": { "name": "AlienLink", "version": env!("CARGO_PKG_VERSION") }
        }),
        Duration::from_secs(45),
    )
    .await
    .context("initialize failed")?;
    conn.notify("notifications/initialized", json!({})).await?;

    let mut cursor: Option<String> = None;
    loop {
        let params = match &cursor {
            Some(c) => json!({ "cursor": c }),
            None => json!({}),
        };
        let res = conn.request("tools/list", params, Duration::from_secs(30)).await.context("tools/list failed")?;
        for t in res.get("tools").and_then(Value::as_array).into_iter().flatten() {
            let name = t.get("name").and_then(Value::as_str).unwrap_or_default().to_string();
            conn.tools.push(McpTool {
                exposed_name: exposed(&cfg.name, &name),
                description: t.get("description").and_then(Value::as_str).unwrap_or_default().to_string(),
                input_schema: t.get("inputSchema").cloned().unwrap_or_else(|| json!({ "type": "object", "properties": {} })),
                name,
            });
        }
        cursor = res.get("nextCursor").and_then(Value::as_str).map(String::from);
        if cursor.is_none() {
            break;
        }
    }
    Ok(conn)
}

fn spawn_stdio(cfg: &McpServerConfig) -> anyhow::Result<Transport> {
    if cfg.command.trim().is_empty() {
        bail!("no command set");
    }
    // On Windows, `npx`, `uvx` and friends are .cmd shims that only cmd.exe can launch.
    let mut cmd = crate::util::shell_command(&cfg.command, &cfg.args);
    cmd.envs(&cfg.env)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    crate::util::own_process_group(&mut cmd);
    let mut child = cmd.spawn().with_context(|| format!("couldn't start `{}`", cfg.command))?;
    let tie = crate::util::tie_to_app(&child);
    let stdin = Arc::new(Mutex::new(child.stdin.take().context("no stdin")?));
    let stdout = child.stdout.take().context("no stdout")?;
    let stderr = child.stderr.take().context("no stderr")?;
    let pending: Pending = Default::default();
    let stderr_tail: Arc<std::sync::Mutex<Vec<String>>> = Default::default();

    {
        let pending = pending.clone();
        let stdin = stdin.clone();
        tokio::spawn(async move {
            let mut lines = BufReader::new(stdout).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                let Ok(msg) = serde_json::from_str::<Value>(&line) else { continue };
                let id = msg.get("id").cloned();
                if msg.get("method").is_some() {
                    // A request from the server (sampling, roots…): we don't support any yet.
                    if let Some(id) = id {
                        let reply = json!({ "jsonrpc": "2.0", "id": id, "error": { "code": -32601, "message": "not supported" } });
                        let mut w = stdin.lock().await;
                        let _ = w.write_all(format!("{reply}\n").as_bytes()).await;
                        let _ = w.flush().await;
                    }
                } else if let Some(id) = id.and_then(|v| v.as_u64()) {
                    if let Some(tx) = pending.lock().unwrap().remove(&id) {
                        let _ = tx.send(msg);
                    }
                }
            }
            // Server exited: fail everything still waiting.
            pending.lock().unwrap().clear();
        });
    }
    {
        let tail = stderr_tail.clone();
        tokio::spawn(async move {
            let mut lines = BufReader::new(stderr).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                let mut t = tail.lock().unwrap();
                if t.len() >= 20 {
                    t.remove(0);
                }
                t.push(line);
            }
        });
    }
    Ok(Transport::Stdio { stdin, pending, child: Mutex::new(child), stderr_tail, _tie: tie })
}

fn unwrap_response(msg: Value) -> anyhow::Result<Value> {
    if let Some(err) = msg.get("error") {
        let m = err.get("message").and_then(Value::as_str).unwrap_or("unknown error");
        bail!("MCP error: {m}");
    }
    Ok(msg.get("result").cloned().unwrap_or(Value::Null))
}

impl Connection {
    async fn request(&self, method: &str, params: Value, timeout: Duration) -> anyhow::Result<Value> {
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let body = json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params });
        match &self.transport {
            Transport::Stdio { stdin, pending, stderr_tail, .. } => {
                let (tx, rx) = oneshot::channel();
                pending.lock().unwrap().insert(id, tx);
                {
                    let mut w = stdin.lock().await;
                    w.write_all(format!("{body}\n").as_bytes()).await.context("server closed its input")?;
                    w.flush().await?;
                }
                match tokio::time::timeout(timeout, rx).await {
                    Ok(Ok(msg)) => unwrap_response(msg),
                    Ok(Err(_)) => bail!("server exited. {}", stderr_tail.lock().unwrap().join("\n")),
                    Err(_) => {
                        pending.lock().unwrap().remove(&id);
                        bail!("`{method}` timed out")
                    }
                }
            }
            Transport::Http { .. } => tokio::time::timeout(timeout, self.http_post(&body, Some(id)))
                .await
                .map_err(|_| anyhow!("`{method}` timed out"))?
                .and_then(unwrap_response),
        }
    }

    async fn notify(&self, method: &str, params: Value) -> anyhow::Result<()> {
        let body = json!({ "jsonrpc": "2.0", "method": method, "params": params });
        match &self.transport {
            Transport::Stdio { stdin, .. } => {
                let mut w = stdin.lock().await;
                w.write_all(format!("{body}\n").as_bytes()).await?;
                w.flush().await?;
                Ok(())
            }
            Transport::Http { .. } => self.http_post(&body, None).await.map(|_| ()),
        }
    }

    /// POSTs a JSON-RPC message; the reply may come back as plain JSON or as an SSE stream.
    async fn http_post(&self, body: &Value, id: Option<u64>) -> anyhow::Result<Value> {
        let Transport::Http { client, url, headers, session } = &self.transport else { unreachable!() };
        let mut req = client
            .post(url)
            .header("Accept", "application/json, text/event-stream")
            .header("MCP-Protocol-Version", PROTOCOL_VERSION)
            .json(body);
        for (k, v) in headers {
            req = req.header(k, v);
        }
        if let Some(s) = session.lock().unwrap().clone() {
            req = req.header("Mcp-Session-Id", s);
        }
        let resp = req.send().await?;
        if let Some(s) = resp.headers().get("mcp-session-id").and_then(|v| v.to_str().ok()) {
            *session.lock().unwrap() = Some(s.to_string());
        }
        let status = resp.status();
        if !status.is_success() {
            bail!("HTTP {status}: {}", resp.text().await.unwrap_or_default());
        }
        let Some(id) = id else { return Ok(Value::Null) };
        let is_sse = resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|c| c.contains("text/event-stream"));
        if !is_sse {
            return Ok(resp.json().await?);
        }
        let mut stream = resp.bytes_stream();
        let mut buf = String::new();
        while let Some(chunk) = stream.next().await {
            buf.push_str(&String::from_utf8_lossy(&chunk?));
            while let Some(pos) = buf.find('\n') {
                let line = buf[..pos].trim_end_matches('\r').to_string();
                buf.drain(..=pos);
                if let Some(data) = line.strip_prefix("data:") {
                    if let Ok(msg) = serde_json::from_str::<Value>(data.trim()) {
                        if msg.get("id").and_then(Value::as_u64) == Some(id) {
                            return Ok(msg);
                        }
                    }
                }
            }
        }
        bail!("stream ended without a response")
    }
}
