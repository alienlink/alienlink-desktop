//! Exact text on generated pictures. Image models often misspell words, can't write most
//! languages' letters (ă, ș, ț, Cyrillic…) and turn longer text into gibberish, so titles and
//! captions are drawn afterwards with a real font from the system: always spelled right, in any
//! language the font covers. Also trims a picture to its exact size when the model needed the
//! sides rounded up (Qwen-Image wants multiples of 32).

use std::path::PathBuf;

use ab_glyph::{Font, FontVec, PxScale, ScaleFont, point};
use anyhow::{Context, anyhow};
use image::{ImageFormat, Rgba, RgbaImage};
use serde::{Deserialize, Serialize};

/// Text to write on a picture and how.
#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq)]
#[serde(default, rename_all = "camelCase")]
pub struct TextOverlay {
    /// The exact words; a line break starts a new line.
    pub text: String,
    /// "top" | "center" | "bottom" (the default).
    pub position: String,
    /// "small" | "medium" (the default) | "large" | "huge".
    pub size: String,
    /// "white" (the default) | "black" | "yellow" | "red" | "#rrggbb".
    pub color: String,
    /// "outline" (the default: a contrasting edge, readable on any picture) | "band" (a dark
    /// strip behind the text) | "plain".
    pub style: String,
}

impl TextOverlay {
    pub fn is_empty(&self) -> bool {
        self.text.trim().is_empty()
    }

    /// Where the picture should leave room, for the prompt ("top", "center", "bottom").
    pub fn place(&self) -> &str {
        match self.position.as_str() {
            "top" => "top",
            "center" | "middle" => "center",
            _ => "bottom",
        }
    }
}

/// "white", "black", a few names, or "#rrggbb" / "rrggbb"; white when it can't be read.
pub fn parse_color(s: &str) -> [u8; 3] {
    let s = s.trim().to_ascii_lowercase();
    match s.as_str() {
        "" | "white" => [255, 255, 255],
        "black" => [0, 0, 0],
        "yellow" | "gold" => [255, 214, 10],
        "red" => [230, 40, 40],
        "blue" => [40, 110, 240],
        "green" => [40, 180, 80],
        "orange" => [255, 140, 0],
        hex => {
            let h = hex.trim_start_matches('#');
            let byte = |i: usize| h.get(i..i + 2).and_then(|b| u8::from_str_radix(b, 16).ok());
            match (h.len(), byte(0), byte(2), byte(4)) {
                (6, Some(r), Some(g), Some(b)) => [r, g, b],
                _ => [255, 255, 255],
            }
        }
    }
}

/// Fonts to try, bold first, then ones covering more of the world's scripts (Chinese, Japanese,
/// Korean, Indian…), as (file, index inside a collection).
fn font_candidates() -> Vec<(PathBuf, u32)> {
    let mut out: Vec<(PathBuf, u32)> = Vec::new();
    if cfg!(windows) {
        let dir = PathBuf::from(std::env::var("WINDIR").unwrap_or_else(|_| r"C:\Windows".into())).join("Fonts");
        for f in [
            "segoeuib.ttf", "arialbd.ttf", "seguisb.ttf", "segoeui.ttf", "arial.ttf", "msyhbd.ttc", "msyh.ttc", "YuGothB.ttc",
            "malgunbd.ttf", "Nirmala.ttc", "seguisym.ttf",
        ] {
            out.push((dir.join(f), 0));
        }
    } else if cfg!(target_os = "macos") {
        for f in [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/Library/Fonts/Arial Bold.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
            "/Library/Fonts/Arial Unicode.ttf",
            "/System/Library/Fonts/Hiragino Sans GB.ttc",
            "/System/Library/Fonts/AppleSDGothicNeo.ttc",
        ] {
            out.push((PathBuf::from(f), 0));
        }
    } else {
        for f in [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        ] {
            out.push((PathBuf::from(f), 0));
        }
    }
    out
}

/// How many of `text`'s visible characters `font` has no glyph for.
fn missing(font: &FontVec, text: &str) -> usize {
    text.chars().filter(|c| !c.is_whitespace() && !c.is_control()).filter(|c| font.glyph_id(*c).0 == 0).count()
}

/// The first system font that can write every character of `text`; else the one missing fewest.
pub fn font_for(text: &str) -> anyhow::Result<FontVec> {
    let mut best: Option<(usize, FontVec)> = None;
    for (path, index) in font_candidates() {
        let Ok(bytes) = std::fs::read(&path) else { continue };
        let Ok(font) = FontVec::try_from_vec_and_index(bytes, index) else { continue };
        let gaps = missing(&font, text);
        if gaps == 0 {
            return Ok(font);
        }
        if best.as_ref().is_none_or(|(g, _)| gaps < *g) {
            best = Some((gaps, font));
        }
    }
    best.map(|(_, f)| f).ok_or_else(|| anyhow!("no font found on this computer to write the text with"))
}

/// Width of a line at a scale, with kerning.
fn line_width<F: Font>(font: &F, scale: PxScale, line: &str) -> f32 {
    let scaled = font.as_scaled(scale);
    let mut width = 0.0;
    let mut prev = None;
    for c in line.chars() {
        let id = scaled.glyph_id(c);
        if let Some(p) = prev {
            width += scaled.kern(p, id);
        }
        width += scaled.h_advance(id);
        prev = Some(id);
    }
    width
}

/// Splits text into lines no wider than `max_width`, keeping the user's own line breaks. A word
/// wider than the line stays on its own line (the caller shrinks the text then).
pub fn wrap<F: Font>(font: &F, scale: PxScale, text: &str, max_width: f32) -> Vec<String> {
    let mut lines = Vec::new();
    for paragraph in text.trim().lines() {
        let mut line = String::new();
        for word in paragraph.split_whitespace() {
            let candidate = if line.is_empty() { word.to_string() } else { format!("{line} {word}") };
            if !line.is_empty() && line_width(font, scale, &candidate) > max_width {
                lines.push(std::mem::take(&mut line));
                line = word.to_string();
            } else {
                line = candidate;
            }
        }
        if !line.is_empty() {
            lines.push(line);
        }
    }
    lines
}

/// Mixes `rgb` into a pixel with coverage `alpha` (0–1).
fn blend(img: &mut RgbaImage, x: i64, y: i64, rgb: [u8; 3], alpha: f32) {
    if x < 0 || y < 0 || x >= i64::from(img.width()) || y >= i64::from(img.height()) || alpha <= 0.0 {
        return;
    }
    let a = alpha.min(1.0);
    let Rgba(p) = img.get_pixel_mut(x as u32, y as u32);
    for i in 0..3 {
        p[i] = (f32::from(rgb[i]) * a + f32::from(p[i]) * (1.0 - a)).round() as u8;
    }
    p[3] = p[3].max((a * 255.0) as u8);
}

/// Draws one line with its baseline at `baseline`, starting at `x`.
fn draw_line(img: &mut RgbaImage, font: &FontVec, scale: PxScale, line: &str, x: f32, baseline: f32, rgb: [u8; 3], alpha: f32) {
    let scaled = font.as_scaled(scale);
    let mut caret = x;
    let mut prev = None;
    for c in line.chars() {
        let id = scaled.glyph_id(c);
        if let Some(p) = prev {
            caret += scaled.kern(p, id);
        }
        let glyph = id.with_scale_and_position(scale, point(caret, baseline));
        caret += scaled.h_advance(id);
        prev = Some(id);
        if let Some(outlined) = font.outline_glyph(glyph) {
            let b = outlined.px_bounds();
            outlined.draw(|gx, gy, cov| blend(img, b.min.x as i64 + i64::from(gx), b.min.y as i64 + i64::from(gy), rgb, cov * alpha));
        }
    }
}

/// Writes `o.text` on the picture: wrapped to 90% of its width, centred, at the top, centre or
/// bottom, sized to the picture (and shrunk until it fits), readable on any background.
pub fn draw_text(img: &mut RgbaImage, o: &TextOverlay) -> anyhow::Result<()> {
    if o.is_empty() {
        return Ok(());
    }
    let font = font_for(&o.text)?;
    let (w, h) = (img.width() as f32, img.height() as f32);
    let factor = match o.size.as_str() {
        "small" => 0.05,
        "large" => 0.11,
        "huge" => 0.15,
        _ => 0.08,
    };
    let max_width = w * 0.9;
    let mut px = (w.min(h) * factor).max(10.0);
    let (lines, scale) = loop {
        let scale = PxScale::from(px);
        let lines = wrap(&font, scale, &o.text, max_width);
        let scaled = font.as_scaled(scale);
        let block = (scaled.height() + scaled.line_gap()) * lines.len() as f32;
        let too_wide = lines.iter().any(|l| line_width(&font, scale, l) > max_width);
        if (!too_wide && block <= h * 0.45) || px <= 10.0 {
            break (lines, scale);
        }
        px = (px * 0.88).max(10.0);
    };
    let scaled = font.as_scaled(scale);
    let line_height = scaled.height() + scaled.line_gap();
    let block = line_height * lines.len() as f32 - scaled.line_gap();
    let top = match o.place() {
        "top" => h * 0.05,
        "center" => (h - block) / 2.0,
        _ => h * 0.95 - block,
    };
    let color = parse_color(&o.color);
    let light = 0.299 * f32::from(color[0]) + 0.587 * f32::from(color[1]) + 0.114 * f32::from(color[2]) > 140.0;
    let contrast = if light { [0, 0, 0] } else { [255, 255, 255] };
    let widths: Vec<f32> = lines.iter().map(|l| line_width(&font, scale, l)).collect();

    if o.style == "band" {
        let widest = widths.iter().cloned().fold(0.0, f32::max);
        let pad = px * 0.45;
        let (x0, x1) = (((w - widest) / 2.0 - pad).max(0.0), ((w + widest) / 2.0 + pad).min(w));
        let (y0, y1) = ((top - pad).max(0.0), (top + block + pad).min(h));
        for y in y0 as i64..y1 as i64 {
            for x in x0 as i64..x1 as i64 {
                blend(img, x, y, contrast, 0.55);
            }
        }
    }
    for (i, line) in lines.iter().enumerate() {
        let x = (w - widths[i]) / 2.0;
        let baseline = top + scaled.ascent() + line_height * i as f32;
        if o.style != "band" && o.style != "plain" {
            // A contrasting edge all round: readable on bright and dark parts of the picture.
            let r = (px * 0.06).max(1.5);
            for k in 0..16 {
                let a = k as f32 * std::f32::consts::TAU / 16.0;
                draw_line(img, &font, scale, line, x + r * a.cos(), baseline + r * a.sin(), contrast, 0.85);
            }
        }
        draw_line(img, &font, scale, line, x, baseline, color, 1.0);
    }
    Ok(())
}

/// Trims a picture from its centre to `size` when it's bigger.
pub fn crop_center(img: &RgbaImage, size: (u32, u32)) -> RgbaImage {
    let (w, h) = (size.0.min(img.width()), size.1.min(img.height()));
    image::imageops::crop_imm(img, (img.width() - w) / 2, (img.height() - h) / 2, w, h).to_image()
}

/// The finished PNG: trimmed to `exact` if given and bigger, with `overlay` written on. The bytes
/// come back unchanged when there's nothing to do.
pub fn finish(png: &[u8], exact: Option<(u32, u32)>, overlay: Option<&TextOverlay>) -> anyhow::Result<Vec<u8>> {
    let overlay = overlay.filter(|o| !o.is_empty());
    let mut img = image::load_from_memory_with_format(png, ImageFormat::Png).context("couldn't read the picture")?.to_rgba8();
    let crop = exact.filter(|&(w, h)| w < img.width() || h < img.height());
    if crop.is_none() && overlay.is_none() {
        return Ok(png.to_vec());
    }
    if let Some(size) = crop {
        img = crop_center(&img, size);
    }
    if let Some(o) = overlay {
        draw_text(&mut img, o)?;
    }
    let mut out = Vec::new();
    image::DynamicImage::ImageRgba8(img).write_to(&mut std::io::Cursor::new(&mut out), ImageFormat::Png)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blank(w: u32, h: u32) -> Vec<u8> {
        let img = RgbaImage::from_pixel(w, h, Rgba([20, 30, 40, 255]));
        let mut out = Vec::new();
        image::DynamicImage::ImageRgba8(img).write_to(&mut std::io::Cursor::new(&mut out), ImageFormat::Png).unwrap();
        out
    }

    /// Rows of the picture whose pixels changed from the blank background.
    fn changed_rows(png: &[u8]) -> Vec<u32> {
        let img = image::load_from_memory(png).unwrap().to_rgba8();
        (0..img.height()).filter(|&y| (0..img.width()).any(|x| img.get_pixel(x, y).0 != [20, 30, 40, 255])).collect()
    }

    #[test]
    fn reads_colours() {
        assert_eq!(parse_color("white"), [255, 255, 255]);
        assert_eq!(parse_color("#FF8000"), [255, 128, 0]);
        assert_eq!(parse_color("0a0b0c"), [10, 11, 12]);
        assert_eq!(parse_color("not a colour"), [255, 255, 255]);
    }

    #[test]
    fn writes_text_where_asked_in_any_script() {
        let Ok(_) = font_for("A") else {
            eprintln!("no system font here; skipping");
            return;
        };
        let top = TextOverlay { text: "Grand Opening".into(), position: "top".into(), ..Default::default() };
        let out = finish(&blank(512, 512), None, Some(&top)).unwrap();
        let rows = changed_rows(&out);
        assert!(!rows.is_empty(), "the text was drawn");
        assert!(rows.iter().all(|&y| y < 512 / 2), "only the top half changed: {rows:?}");

        let bottom = TextOverlay { text: "Bun venit la Chișinău! Ștefan și Țara".into(), position: "bottom".into(), style: "band".into(), ..Default::default() };
        let rows = changed_rows(&finish(&blank(768, 512), None, Some(&bottom)).unwrap());
        assert!(rows.iter().all(|&y| y > 512 / 2), "only the bottom half changed");

        // Romanian and Cyrillic letters come from a font that has them.
        let font = font_for("Ștefan Привет").unwrap();
        assert_eq!(missing(&font, "Ștefan Привет"), 0);
    }

    #[test]
    fn long_text_wraps_and_shrinks_to_fit() {
        let Ok(font) = font_for("A") else { return };
        let scale = PxScale::from(40.0);
        let lines = wrap(&font, scale, "the quick brown fox jumps over the lazy dog again and again", 300.0);
        assert!(lines.len() > 2, "{lines:?}");
        assert!(lines.iter().all(|l| line_width(&font, scale, l) <= 300.0 || !l.contains(' ')));
        assert_eq!(wrap(&font, scale, "line one\nline two", 10_000.0), ["line one", "line two"]);
        let long = TextOverlay { text: "word ".repeat(200), size: "huge".into(), ..Default::default() };
        let rows = changed_rows(&finish(&blank(400, 300), None, Some(&long)).unwrap());
        assert!(!rows.is_empty() && rows.iter().all(|&y| y < 300));
    }

    /// Writes a sample to look at: `ALIENLINK_TEXT_SAMPLE=<file.png> cargo test --lib text_sample -- --ignored`.
    #[test]
    #[ignore]
    fn text_sample() {
        let path = std::env::var("ALIENLINK_TEXT_SAMPLE").expect("set ALIENLINK_TEXT_SAMPLE");
        // A busy background: a bright-to-dark gradient with stripes, like a photo's sky and ground.
        let img = RgbaImage::from_fn(1280, 720, |x, y| {
            let t = y as f32 / 720.0;
            let stripe = if (x / 40) % 2 == 0 { 25.0 } else { 0.0 };
            Rgba([(250.0 - 200.0 * t + stripe) as u8, (200.0 - 120.0 * t) as u8, (120.0 + 80.0 * t) as u8, 255])
        });
        let mut png = Vec::new();
        image::DynamicImage::ImageRgba8(img).write_to(&mut std::io::Cursor::new(&mut png), ImageFormat::Png).unwrap();
        let title = TextOverlay { text: "Grand Opening".into(), position: "top".into(), size: "large".into(), ..Default::default() };
        let png = finish(&png, None, Some(&title)).unwrap();
        let middle = TextOverlay { text: "Привет, мир!".into(), position: "center".into(), color: "yellow".into(), ..Default::default() };
        let png = finish(&png, None, Some(&middle)).unwrap();
        let caption = TextOverlay {
            text: "Bun venit la brutăria lui Ștefan din Chișinău — pâine caldă în fiecare dimineață".into(),
            position: "bottom".into(),
            size: "small".into(),
            style: "band".into(),
            ..Default::default()
        };
        std::fs::write(&path, finish(&png, None, Some(&caption)).unwrap()).unwrap();
    }

    #[test]
    fn trims_to_the_exact_size_and_leaves_pictures_alone_otherwise() {
        let png = blank(3840, 2176);
        let out = finish(&png, Some((3840, 2160)), None).unwrap();
        let img = image::load_from_memory(&out).unwrap();
        assert_eq!((img.width(), img.height()), (3840, 2160));
        assert_eq!(finish(&png, Some((3840, 2176)), None).unwrap(), png, "nothing to do: same bytes");
        assert_eq!(finish(&png, None, Some(&TextOverlay::default())).unwrap(), png);
    }
}
