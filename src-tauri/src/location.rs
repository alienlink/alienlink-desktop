//! Where the user is, with no setup, for agents' `get_location` and Settings' Detect button:
//! 1. the computer's own location service (Windows Location, macOS Core Location: Wi-Fi and GPS,
//!    accurate to tens of metres), named with OpenStreetMap;
//! 2. otherwise its internet address (accurate to about the city; a VPN or company network shows
//!    its own exit point instead), saying why the location service wasn't used.
//! What the user typed in Settings comes before both (see `tools::execute`).

use std::sync::{LazyLock, Mutex};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail};
use serde_json::Value;

use crate::util::truncate;

/// How a location was found.
#[derive(Clone, Debug, PartialEq)]
pub enum Source {
    /// The OS location service; how close it is, in metres.
    System { accuracy_m: f64 },
    /// The internet address. `why`: why the location service wasn't used (empty when it wasn't tried).
    Internet { why: String },
}

impl Default for Source {
    fn default() -> Self {
        Source::Internet { why: String::new() }
    }
}

/// Roughly where the computer is.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Geo {
    pub city: String,
    pub region: String,
    pub country: String,
    pub latitude: Option<f64>,
    pub longitude: Option<f64>,
    /// IANA name, e.g. "Europe/Chisinau" (from the internet services; empty otherwise).
    pub timezone: String,
    pub source: Source,
}

impl Geo {
    /// "City, Region, Country", leaving out empty or repeated parts; the coordinates when no
    /// place name is known.
    pub fn label(&self) -> String {
        let mut parts: Vec<&str> = Vec::new();
        for p in [&self.city, &self.region, &self.country] {
            let p = p.trim();
            if !p.is_empty() && !parts.iter().any(|q| q.eq_ignore_ascii_case(p)) {
                parts.push(p);
            }
        }
        match (parts.is_empty(), self.latitude, self.longitude) {
            (true, Some(lat), Some(lon)) => format!("latitude {lat:.4}, longitude {lon:.4}"),
            _ => parts.join(", "),
        }
    }

    /// The tool's answer to the agent.
    pub fn describe(&self) -> String {
        let mut out = format!("The user is in or near {}.", self.label());
        if let (Some(lat), Some(lon)) = (self.latitude, self.longitude) {
            out.push_str(&format!(" Coordinates: latitude {lat:.4}, longitude {lon:.4}."));
        }
        if !self.timezone.is_empty() {
            out.push_str(&format!(" Time zone: {}.", self.timezone));
        }
        match &self.source {
            Source::System { accuracy_m } => out.push_str(&format!(
                " Found by {} location service, accurate to about {}.",
                SYSTEM_NAME,
                distance(*accuracy_m)
            )),
            Source::Internet { why } => {
                out.push_str(
                    " Found from the computer's internet connection, so it's accurate to about the city, and a VPN or \
                     company network shows its own location instead.",
                );
                if !why.is_empty() {
                    out.push_str(&format!(" ({why}.)"));
                }
            }
        }
        out.push_str(
            " Use it for weather, local time, nearby places and local news; if the user says they're somewhere else, go \
             by what they say.",
        );
        out
    }
}

const SYSTEM_NAME: &str = if cfg!(target_os = "macos") { "macOS's" } else { "Windows'" };

fn distance(metres: f64) -> String {
    if metres < 1000.0 { format!("{:.0} m", metres.max(1.0)) } else { format!("{:.1} km", metres / 1000.0) }
}

/// The last location found, and when: reused for a while so agents don't ask every time.
static FOUND: LazyLock<Mutex<Option<(Geo, Instant)>>> = LazyLock::new(|| Mutex::new(None));
/// How long a location found is reused (a laptop can move).
const REUSE_FOR: Duration = Duration::from_secs(10 * 60);

/// Finds where the computer is: its location service first, then its internet address. Reused
/// for ten minutes; `fresh` asks again (Settings' Detect button).
pub async fn locate(http: &reqwest::Client, fresh: bool) -> anyhow::Result<Geo> {
    if !fresh {
        if let Some((g, at)) = FOUND.lock().unwrap().clone() {
            if at.elapsed() < REUSE_FOR {
                return Ok(g);
            }
        }
    }
    let geo = match system_position().await {
        Ok((lat, lon, accuracy_m)) => {
            // A name for the place; the coordinates alone still work for weather and the like.
            let mut g = name_place(http, lat, lon).await.unwrap_or_default();
            g.latitude = Some(lat);
            g.longitude = Some(lon);
            g.source = Source::System { accuracy_m };
            g
        }
        Err(why) => {
            let mut g = from_internet(http).await.map_err(|e| {
                if why.is_empty() { e } else { anyhow!("{e:#} ({why}.)") }
            })?;
            g.source = Source::Internet { why };
            g
        }
    };
    *FOUND.lock().unwrap() = Some((geo.clone(), Instant::now()));
    Ok(geo)
}

// ---------- the computer's location service ----------

/// (latitude, longitude, accuracy in metres) from Windows Location, or why it gave none.
#[cfg(windows)]
async fn system_position() -> Result<(f64, f64, f64), String> {
    // Windows PowerShell (5.1, part of Windows) has .NET Framework's System.Device, which reads
    // Windows Location; PowerShell 7 doesn't. Numbers are written the same in every language.
    const SCRIPT: &str = r#"
$ErrorActionPreference = 'Stop'
try { Add-Type -AssemblyName System.Device } catch { 'UNAVAILABLE'; exit }
$w = New-Object System.Device.Location.GeoCoordinateWatcher([System.Device.Location.GeoPositionAccuracy]::High)
$null = $w.TryStart($false, [TimeSpan]::FromSeconds(3))
$end = (Get-Date).AddSeconds(8)
while ((Get-Date) -lt $end) {
  if ($w.Permission -eq 'Denied') { 'DENIED'; exit }
  $l = $w.Position.Location
  if ($w.Status -eq 'Ready' -and -not $l.IsUnknown) {
    [string]::Format([Globalization.CultureInfo]::InvariantCulture, 'OK {0} {1} {2}', $l.Latitude, $l.Longitude, $l.HorizontalAccuracy)
    exit
  }
  Start-Sleep -Milliseconds 250
}
'NODATA'
"#;
    let exe = std::env::var_os("SystemRoot")
        .map(|r| std::path::PathBuf::from(r).join(r"System32\WindowsPowerShell\v1.0\powershell.exe"))
        .filter(|p| p.is_file())
        .unwrap_or_else(|| "powershell.exe".into());
    let mut cmd = tokio::process::Command::new(exe);
    cmd.args(["-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", SCRIPT])
        .stdin(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .kill_on_drop(true);
    crate::util::hide_window(&mut cmd);
    let out = tokio::time::timeout(Duration::from_secs(20), cmd.output())
        .await
        .map_err(|_| "Windows Location didn't answer in time".to_string())?
        .map_err(|e| format!("couldn't ask Windows Location ({e})"))?;
    read_windows_answer(&String::from_utf8_lossy(&out.stdout))
}

/// Reads the script's last line: "OK lat lon accuracy", "DENIED", "NODATA" or "UNAVAILABLE".
#[cfg(any(windows, test))]
fn read_windows_answer(text: &str) -> Result<(f64, f64, f64), String> {
    let line = text.lines().map(str::trim).filter(|l| !l.is_empty()).last().unwrap_or("");
    let mut words = line.split_whitespace();
    match words.next() {
        Some("OK") => {
            let nums: Vec<f64> = words.filter_map(|w| w.parse().ok()).collect();
            match nums[..] {
                [lat, lon, acc] if (-90.0..=90.0).contains(&lat) && (-180.0..=180.0).contains(&lon) => {
                    Ok((lat, lon, if acc.is_finite() && acc > 0.0 { acc } else { 1000.0 }))
                }
                _ => Err(format!("Windows Location gave an answer that couldn't be read ({line})")),
            }
        }
        Some("DENIED") => Err("Windows Location is turned off or not allowed for desktop apps (Settings › Privacy & \
                               security › Location)"
            .into()),
        Some("NODATA") => Err("Windows Location didn't find a position in time".into()),
        _ => Err("Windows Location isn't available on this computer".into()),
    }
}

/// (latitude, longitude, accuracy in metres) from Core Location, or why it gave none. The first
/// time, macOS asks the user whether AlienLink may use their location.
#[cfg(target_os = "macos")]
async fn system_position() -> Result<(f64, f64, f64), String> {
    tokio::task::spawn_blocking(|| mac::position(Duration::from_secs(15)))
        .await
        .map_err(|e| format!("couldn't ask Location Services ({e})"))?
}

#[cfg(target_os = "macos")]
mod mac {
    use std::time::{Duration, Instant};

    use objc2_core_location::{CLAuthorizationStatus, CLLocationManager};
    use objc2_foundation::{NSDate, NSRunLoop};

    /// Runs this thread's run loop until Core Location has a position, permission is refused or
    /// `limit` passes. The manager is made, used and dropped on this one thread.
    pub fn position(limit: Duration) -> Result<(f64, f64, f64), String> {
        objc2::rc::autoreleasepool(|_| {
            // SAFETY: a manager used on this thread only, which also runs the run loop it reports on.
            let manager = unsafe { CLLocationManager::new() };
            unsafe {
                manager.requestWhenInUseAuthorization();
                manager.startUpdatingLocation();
            }
            let started = Instant::now();
            let run_loop = NSRunLoop::currentRunLoop();
            let result = loop {
                let status = unsafe { manager.authorizationStatus() };
                if status == CLAuthorizationStatus::Denied || status == CLAuthorizationStatus::Restricted {
                    break Err("AlienLink isn't allowed to use Location Services (System Settings › Privacy & Security \
                               › Location Services)"
                        .to_string());
                }
                if let Some(loc) = unsafe { manager.location() } {
                    let c = unsafe { loc.coordinate() };
                    let accuracy = unsafe { loc.horizontalAccuracy() };
                    if accuracy >= 0.0 {
                        break Ok((c.latitude, c.longitude, accuracy.max(1.0)));
                    }
                }
                if started.elapsed() >= limit {
                    break Err(if status == CLAuthorizationStatus::NotDetermined {
                        "Location Services weren't allowed for AlienLink (yet)".to_string()
                    } else {
                        "Location Services didn't find a position in time".to_string()
                    });
                }
                run_loop.runUntilDate(&NSDate::dateWithTimeIntervalSinceNow(0.25));
            };
            unsafe { manager.stopUpdatingLocation() };
            result
        })
    }
}

/// Other systems: no location service is asked; the internet address is used.
#[cfg(not(any(windows, target_os = "macos")))]
async fn system_position() -> Result<(f64, f64, f64), String> {
    Err(String::new())
}

// ---------- naming a position ----------

/// The place at a position, from OpenStreetMap (Nominatim), then BigDataCloud. Both free with no
/// key. The position is rounded to about a kilometre first: enough to name the town, without
/// sending the exact spot.
async fn name_place(http: &reqwest::Client, lat: f64, lon: f64) -> Option<Geo> {
    let (lat, lon) = ((lat * 100.0).round() / 100.0, (lon * 100.0).round() / 100.0);
    let urls = [
        format!("https://nominatim.openstreetmap.org/reverse?format=jsonv2&lat={lat}&lon={lon}&zoom=10&accept-language=en"),
        format!("https://api.bigdatacloud.net/data/reverse-geocode-client?latitude={lat}&longitude={lon}&localityLanguage=en"),
    ];
    for url in urls {
        let answer = async {
            let v: Value = http
                .get(&url)
                .header("User-Agent", "AlienLink/1.0 (desktop app for local AI agents)")
                .timeout(Duration::from_secs(10))
                .send()
                .await?
                .error_for_status()?
                .json()
                .await?;
            anyhow::Ok(v)
        }
        .await;
        if let Some(g) = answer.ok().as_ref().and_then(parse_place) {
            return Some(g);
        }
    }
    None
}

/// Reads a place-naming service's answer: Nominatim's `address`, or BigDataCloud's fields.
fn parse_place(v: &Value) -> Option<Geo> {
    let first = |obj: &Value, keys: &[&str]| {
        keys.iter()
            .find_map(|k| obj.get(*k).and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()))
            .unwrap_or("")
            .to_string()
    };
    let geo = match v.get("address") {
        Some(a) => Geo {
            city: first(a, &["city", "town", "village", "municipality", "county"]),
            region: first(a, &["state", "region", "province"]),
            country: first(a, &["country"]),
            ..Default::default()
        },
        None => Geo {
            city: first(v, &["city", "locality"]),
            region: first(v, &["principalSubdivision"]),
            country: first(v, &["countryName"]),
            ..Default::default()
        },
    };
    (!geo.city.is_empty() || !geo.country.is_empty()).then_some(geo)
}

// ---------- the internet address ----------

/// Free services (HTTPS, no key) that tell a caller where its internet address is, tried in order.
const IP_SOURCES: &[&str] = &["https://ipwho.is/", "https://ipapi.co/json/", "https://get.geojs.io/v1/ip/geo.json"];

async fn from_internet(http: &reqwest::Client) -> anyhow::Result<Geo> {
    let mut failures = Vec::new();
    for url in IP_SOURCES {
        let host = url.split('/').nth(2).unwrap_or(url);
        let result = async {
            let body: Value = http
                .get(*url)
                .header("User-Agent", "AlienLink/1.0 (desktop app for local AI agents)")
                .timeout(Duration::from_secs(10))
                .send()
                .await?
                .error_for_status()?
                .json()
                .await?;
            parse_ip_answer(&body).ok_or_else(|| anyhow!("no location in its answer"))
        }
        .await;
        match result {
            Ok(g) => return Ok(g),
            Err(e) => failures.push(format!("{host}: {}", truncate(&format!("{e:#}"), 120))),
        }
    }
    bail!(
        "Couldn't work out the location ({}). Ask the user where they are, or they can set it in AlienLink's Settings.",
        failures.join("; ")
    )
}

/// Reads an internet-address service's answer. They name things differently: ipwho.is (`country`,
/// `timezone.id`), ipapi.co (`country_name`, with `country` the code), geojs (numbers as text).
fn parse_ip_answer(v: &Value) -> Option<Geo> {
    if v.get("success") == Some(&Value::Bool(false)) || v.get("error") == Some(&Value::Bool(true)) {
        return None;
    }
    let text = |keys: &[&str]| {
        keys.iter()
            .find_map(|k| v.get(*k).and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()))
            .unwrap_or("")
            .to_string()
    };
    let number = |k: &str| match v.get(k) {
        Some(Value::Number(n)) => n.as_f64(),
        Some(Value::String(s)) => s.trim().parse().ok(),
        _ => None,
    };
    let timezone = match v.get("timezone") {
        Some(Value::String(s)) => s.trim().to_string(),
        Some(Value::Object(o)) => o.get("id").and_then(Value::as_str).unwrap_or("").trim().to_string(),
        _ => String::new(),
    };
    let geo = Geo {
        city: text(&["city"]),
        region: text(&["region", "region_name", "regionName"]),
        country: text(&["country_name", "country"]),
        latitude: number("latitude"),
        longitude: number("longitude"),
        timezone,
        source: Source::default(),
    };
    (!geo.city.is_empty() || !geo.country.is_empty()).then_some(geo)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn reads_each_internet_address_service() {
        let ipwho = json!({ "success": true, "city": "Chisinau", "region": "Chișinău Municipality", "country": "Moldova",
            "latitude": 47.0105, "longitude": 28.8638, "timezone": { "id": "Europe/Chisinau", "utc": "+02:00" } });
        let g = parse_ip_answer(&ipwho).unwrap();
        assert_eq!(g.label(), "Chisinau, Chișinău Municipality, Moldova");
        assert_eq!((g.latitude, g.longitude), (Some(47.0105), Some(28.8638)));
        assert_eq!(g.timezone, "Europe/Chisinau");

        // ipapi.co: `country` is the code, `country_name` the name.
        let ipapi = json!({ "city": "Berlin", "region": "Land Berlin", "country": "DE", "country_name": "Germany",
            "latitude": 52.52, "longitude": 13.40, "timezone": "Europe/Berlin" });
        assert_eq!(parse_ip_answer(&ipapi).unwrap().label(), "Berlin, Land Berlin, Germany");

        // geojs: coordinates as text; a region the same as the city isn't repeated.
        let geojs = json!({ "city": "Paris", "region": "Paris", "country": "France", "latitude": "48.8566",
            "longitude": "2.3522", "timezone": "Europe/Paris" });
        let g = parse_ip_answer(&geojs).unwrap();
        assert_eq!(g.label(), "Paris, France");
        assert_eq!(g.latitude, Some(48.8566));

        assert_eq!(parse_ip_answer(&json!({ "success": false, "message": "Reserved range" })), None);
        assert_eq!(parse_ip_answer(&json!({ "error": true, "reason": "RateLimited" })), None);
        assert_eq!(parse_ip_answer(&json!({ "ip": "10.0.0.1" })), None);
    }

    #[test]
    fn names_a_position_from_either_service() {
        let nominatim = json!({ "display_name": "Chișinău, Moldova",
            "address": { "city": "Chișinău", "state": "Chișinău Municipality", "country": "Moldova", "country_code": "md" } });
        assert_eq!(parse_place(&nominatim).unwrap().label(), "Chișinău, Chișinău Municipality, Moldova");
        // A village has `village` instead of `city`.
        let village = json!({ "address": { "village": "Trebujeni", "county": "Orhei", "country": "Moldova" } });
        assert_eq!(parse_place(&village).unwrap().label(), "Trebujeni, Moldova");
        let bdc = json!({ "city": "", "locality": "Bălți", "principalSubdivision": "Bălți", "countryName": "Moldova" });
        assert_eq!(parse_place(&bdc).unwrap().label(), "Bălți, Moldova");
        assert_eq!(parse_place(&json!({ "error": "Unable to geocode" })), None);
    }

    #[test]
    fn reads_what_windows_location_said() {
        assert_eq!(read_windows_answer("OK 47.0105 28.8638 35\r\n"), Ok((47.0105, 28.8638, 35.0)));
        // An unknown accuracy (NaN) counts as about a kilometre.
        assert_eq!(read_windows_answer("OK 47.01 28.86 NaN"), Ok((47.01, 28.86, 1000.0)));
        assert!(read_windows_answer("DENIED").unwrap_err().contains("Privacy & security › Location"));
        assert!(read_windows_answer("NODATA").unwrap_err().contains("in time"));
        assert!(read_windows_answer("").unwrap_err().contains("isn't available"));
        assert!(read_windows_answer("OK 147 28 10").unwrap_err().contains("couldn't be read"));
    }

    #[test]
    fn tells_the_agent_how_the_location_was_found() {
        let system = Geo {
            city: "Chișinău".into(),
            country: "Moldova".into(),
            latitude: Some(47.0245),
            longitude: Some(28.8323),
            source: Source::System { accuracy_m: 42.0 },
            ..Default::default()
        };
        let text = system.describe();
        assert!(text.starts_with("The user is in or near Chișinău, Moldova. Coordinates: latitude 47.0245"), "{text}");
        assert!(text.contains("location service, accurate to about 42 m."), "{text}");

        let internet = Geo {
            city: "Boston".into(),
            country: "United States".into(),
            source: Source::Internet { why: "Windows Location is turned off".into() },
            ..Default::default()
        };
        let text = internet.describe();
        assert!(text.contains("internet connection") && text.contains("(Windows Location is turned off.)"), "{text}");

        // Only coordinates: they stand in for the name.
        let bare = Geo { latitude: Some(1.5), longitude: Some(2.25), ..Default::default() };
        assert_eq!(bare.label(), "latitude 1.5000, longitude 2.2500");
        assert_eq!(distance(1500.0), "1.5 km");
    }
}
