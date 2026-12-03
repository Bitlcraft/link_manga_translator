use std::collections::HashSet;
use std::io::Cursor;
use std::sync::OnceLock;

use image::{ImageFormat, ImageReader};
use regex::Regex;
use url::Url;

use crate::core::error::ExtractorError;

#[derive(Debug, Clone, Default)]
pub struct AncestorMeta {
    pub tag: String,
    pub id: String,
    pub classes: String,
}

#[derive(Debug, Clone, Default)]
pub struct ImageCandidate {
    pub url: String,
    pub html_width: Option<u32>,
    pub html_height: Option<u32>,
    pub element_classes: String,
    pub element_id: String,
    pub alt: String,
    pub ancestors: Vec<AncestorMeta>,
    pub from_structured_data: bool,
}

fn sequential_comic_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)(?:^|[/_-])(?:p_?\d+|page[-_]?\d+|ch(?:apter)?[-_]?\d+|\d{2,4})\.(?:png|jpe?g|webp|avif|gif)$")
            .expect("valid comic filename regex")
    })
}

fn contains_any_token(haystack: &str, tokens: &[&str]) -> bool {
    let lower = haystack.to_ascii_lowercase();
    tokens.iter().any(|tok| lower.contains(tok))
}

fn is_reader_marker(classes: &str, id: &str) -> bool {
    const READER_TOKENS: &[&str] = &[
        "reader",
        "chapter",
        "comic",
        "manga",
        "webtoon",
        "viewer",
        "pages",
        "episode",
    ];
    contains_any_token(classes, READER_TOKENS) || contains_any_token(id, READER_TOKENS)
}

fn is_strong_chrome_marker(classes: &str, id: &str) -> bool {
    const CHROME_TOKENS: &[&str] = &[
        "site-logo",
        "ad-banner",
        "adsense",
        "advert",
        "avatar",
        "favicon",
        "footer",
        "navbar",
        "sidebar",
        "social",
        "emoji",
        "spinner",
    ];
    contains_any_token(classes, CHROME_TOKENS) || contains_any_token(id, CHROME_TOKENS)
}

pub fn is_placeholder_url(raw_url: &str) -> bool {
    let lower = raw_url.to_ascii_lowercase();
    let path_part = lower.split(['?', '#']).next().unwrap_or(&lower);
    let file_name = path_part.rsplit('/').next().unwrap_or(path_part);
    matches!(
        file_name,
        "pixel.gif"
            | "spacer.gif"
            | "blank.gif"
            | "transparent.gif"
            | "loading.gif"
            | "spinner.gif"
    ) || file_name.starts_with("1x1.")
        || file_name.starts_with("placeholder.")
}

pub fn is_non_comic_extension(path_lower: &str) -> bool {
    let ext = path_lower.rsplit('/').next().and_then(|seg| seg.rsplit_once('.')).map(|(_, e)| e);
    matches!(
        ext,
        Some("svg" | "ico" | "cur" | "mp4" | "webm" | "m3u8" | "mov" | "avi" | "mkv")
    )
}

pub fn score_candidate(c: &ImageCandidate) -> Option<i32> {
    let parsed = Url::parse(&c.url).ok()?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return None;
    }

    let path_lower = parsed.path().to_ascii_lowercase();
    if is_non_comic_extension(&path_lower) || is_placeholder_url(&c.url) {
        return None;
    }

    const CHROME_PATH_SEGMENTS: &[&str] = &[
        "/chrome/",
        "/ads/",
        "/avatars/",
        "/profile_images/",
        "/favicon",
        "/emoji/",
    ];
    if CHROME_PATH_SEGMENTS.iter().any(|seg| path_lower.contains(seg)) {
        return None;
    }

    if c.html_width == Some(0)
        || c.html_width == Some(1)
        || c.html_height == Some(0)
        || c.html_height == Some(1)
    {
        return None;
    }
    if let (Some(w), Some(h)) = (c.html_width, c.html_height) {
        if w < 150 && h < 150 {
            return None;
        }
        let min_dim = w.min(h);
        let max_dim = w.max(h);
        if min_dim < 120 && max_dim >= min_dim.saturating_mul(4) {
            return None;
        }
    }

    // `ancestors` is ordered innermost-to-outermost.
    let mut in_reader = false;
    let mut in_main_or_article = false;
    let mut inside_chrome_container_without_reader = false;
    let mut has_chrome_ancestor_marker = false;

    for anc in &c.ancestors {
        let tag_lower = anc.tag.to_ascii_lowercase();
        if is_reader_marker(&anc.classes, &anc.id) {
            in_reader = true;
            break;
        }
        if matches!(tag_lower.as_str(), "header" | "nav" | "aside" | "footer") {
            inside_chrome_container_without_reader = true;
            break;
        }
        if matches!(tag_lower.as_str(), "main" | "article") {
            in_main_or_article = true;
        }
        if is_strong_chrome_marker(&anc.classes, &anc.id) {
            has_chrome_ancestor_marker = true;
        }
    }

    if inside_chrome_container_without_reader {
        return None;
    }
    if !in_reader
        && (has_chrome_ancestor_marker
            || is_strong_chrome_marker(&c.element_classes, &c.element_id))
    {
        return None;
    }

    let mut score: i32 = 0;
    if in_reader {
        score += 80;
    }
    if in_main_or_article {
        score += 20;
    }
    if c.from_structured_data {
        score += 40;
    }
    if let (Some(w), Some(h)) = (c.html_width, c.html_height) {
        if w >= 400 && h >= 400 {
            score += 40;
        }
    }
    if sequential_comic_regex().is_match(&path_lower) {
        score += 30;
    }

    let file_name = path_lower.rsplit('/').next().unwrap_or("");
    let elem_meta = format!(
        "{} {} {}",
        c.element_classes.to_ascii_lowercase(),
        c.element_id.to_ascii_lowercase(),
        file_name
    );
    const NEGATIVE_HINTS: &[&str] = &[
        "logo", "icon", "banner", "thumb", "badge", "button", "avatar", "ad-",
    ];
    if NEGATIVE_HINTS.iter().any(|tok| elem_meta.contains(tok)) {
        score -= 60;
    }

    if score >= 0 {
        Some(score)
    } else {
        None
    }
}

fn canonical_dedup_key(raw_url: &str) -> String {
    if let Ok(mut parsed) = Url::parse(raw_url) {
        parsed.set_fragment(None);
        // `url::Url` automatically lowercases scheme & host.
        parsed.to_string()
    } else {
        raw_url.to_string()
    }
}

pub fn deduplicate_urls_preserving_order(urls: Vec<String>) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut out = Vec::with_capacity(urls.len());
    for url in urls {
        let key = canonical_dedup_key(&url);
        if seen.insert(key) {
            out.push(url);
        }
    }
    out
}

pub fn filter_candidates(candidates: Vec<ImageCandidate>) -> Vec<String> {
    let kept: Vec<String> = candidates
        .into_iter()
        .filter(|c| score_candidate(c).is_some())
        .map(|c| c.url)
        .collect();
    deduplicate_urls_preserving_order(kept)
}

fn looks_like_text_markup(bytes: &[u8]) -> bool {
    let prefix_len = bytes.len().min(256);
    let prefix = String::from_utf8_lossy(&bytes[..prefix_len]);
    let trimmed = prefix.trim_start_matches(|ch: char| ch.is_whitespace() || ch == '\u{feff}');
    let lower = trimmed.to_ascii_lowercase();
    lower.starts_with("<svg")
        || lower.starts_with("<?xml")
        || lower.starts_with("<!doctype")
        || lower.starts_with("<html")
}

pub fn is_raster_image_magic(bytes: &[u8]) -> bool {
    if bytes.len() < 12 || looks_like_text_markup(bytes) {
        return false;
    }
    match ImageReader::new(Cursor::new(bytes)).with_guessed_format() {
        Ok(reader) => matches!(
            reader.format(),
            Some(
                ImageFormat::Png
                    | ImageFormat::Jpeg
                    | ImageFormat::WebP
                    | ImageFormat::Gif
                    | ImageFormat::Bmp
                    | ImageFormat::Tiff
                    | ImageFormat::Avif
            )
        ),
        Err(_) => false,
    }
}

pub fn mime_for_image_format(fmt: ImageFormat) -> &'static str {
    match fmt {
        ImageFormat::Png => "image/png",
        ImageFormat::Jpeg => "image/jpeg",
        ImageFormat::WebP => "image/webp",
        ImageFormat::Gif => "image/gif",
        ImageFormat::Bmp => "image/bmp",
        ImageFormat::Tiff => "image/tiff",
        ImageFormat::Avif => "image/avif",
        _ => "application/octet-stream",
    }
}

pub fn validate_downloaded_image(
    bytes: &[u8],
    content_type: Option<&str>,
    allow_small: bool,
) -> Result<(String, u32, u32), ExtractorError> {
    if bytes.len() < 32 {
        return Err(ExtractorError::NoImagesFound(
            "Downloaded payload too small to be a valid comic image".to_string(),
        ));
    }

    if let Some(ct) = content_type {
        let ct_lower = ct.to_ascii_lowercase();
        if ct_lower.contains("svg") || ct_lower.contains("icon") {
            return Err(ExtractorError::NoImagesFound(format!(
                "Rejected non-comic image content type '{ct}'"
            )));
        }
    }

    if looks_like_text_markup(bytes) {
        return Err(ExtractorError::NoImagesFound(
            "Rejected SVG/HTML/XML payload where raster image was expected".to_string(),
        ));
    }

    let reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| ExtractorError::NoImagesFound(format!("Failed to inspect image header: {e}")))?;

    let fmt = reader.format().ok_or_else(|| {
        ExtractorError::NoImagesFound("Unrecognized raster image format".to_string())
    })?;

    if !matches!(
        fmt,
        ImageFormat::Png
            | ImageFormat::Jpeg
            | ImageFormat::WebP
            | ImageFormat::Gif
            | ImageFormat::Bmp
            | ImageFormat::Tiff
            | ImageFormat::Avif
    ) {
        return Err(ExtractorError::NoImagesFound(format!(
            "Unsupported image format: {fmt:?}"
        )));
    }

    let (w, h) = reader.into_dimensions().map_err(|e| {
        ExtractorError::NoImagesFound(format!("Corrupt or unreadable image header: {e}"))
    })?;

    if w <= 1 || h <= 1 {
        return Err(ExtractorError::NoImagesFound(format!(
            "Rejected tracking-pixel image dimensions {w}x{h}"
        )));
    }

    if !allow_small {
        if w < 150 && h < 150 {
            return Err(ExtractorError::NoImagesFound(format!(
                "Rejected small chrome/icon image dimensions {w}x{h}"
            )));
        }
        let min_dim = w.min(h);
        let max_dim = w.max(h);
        if min_dim < 120 && max_dim >= min_dim.saturating_mul(4) {
            return Err(ExtractorError::NoImagesFound(format!(
                "Rejected banner-ratio image dimensions {w}x{h}"
            )));
        }
    }

    Ok((mime_for_image_format(fmt).to_string(), w, h))
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{ImageBuffer, Rgb};

    fn make_png_bytes(w: u32, h: u32) -> Vec<u8> {
        let img: ImageBuffer<Rgb<u8>, Vec<u8>> = ImageBuffer::from_pixel(w, h, Rgb([200, 210, 220]));
        let mut cursor = Cursor::new(Vec::new());
        img.write_to(&mut cursor, ImageFormat::Png).unwrap();
        cursor.into_inner()
    }

    #[test]
    fn score_candidate_rejects_chrome_and_keeps_reader_pages() {
        let logo = ImageCandidate {
            url: "https://example.com/assets/logo.png".to_string(),
            html_width: Some(48),
            html_height: Some(48),
            element_classes: "site-logo".to_string(),
            ancestors: vec![
                AncestorMeta { tag: "nav".into(), ..Default::default() },
                AncestorMeta { tag: "header".into(), ..Default::default() },
            ],
            ..Default::default()
        };
        assert!(score_candidate(&logo).is_none());

        let banner = ImageCandidate {
            url: "https://example.com/ad_top.png".to_string(),
            html_width: Some(728),
            html_height: Some(90),
            element_classes: "ad-banner".to_string(),
            ancestors: vec![AncestorMeta { tag: "aside".into(), ..Default::default() }],
            ..Default::default()
        };
        assert!(score_candidate(&banner).is_none());

        let avatar = ImageCandidate {
            url: "https://example.com/avatar.jpg".to_string(),
            html_width: Some(64),
            html_height: Some(64),
            element_classes: "avatar".to_string(),
            ..Default::default()
        };
        assert!(score_candidate(&avatar).is_none());

        let pixel = ImageCandidate {
            url: "https://example.com/pixel.gif".to_string(),
            ..Default::default()
        };
        assert!(score_candidate(&pixel).is_none());

        let footer_icon_no_dims = ImageCandidate {
            url: "https://example.com/footer_icon.png".to_string(),
            element_classes: "icon".to_string(),
            ..Default::default()
        };
        assert!(score_candidate(&footer_icon_no_dims).is_none());

        let comic_page = ImageCandidate {
            url: "https://example.com/img/seq_ja_p01.png".to_string(),
            ancestors: vec![
                AncestorMeta { tag: "div".into(), classes: "reader".into(), ..Default::default() },
                AncestorMeta { tag: "main".into(), ..Default::default() },
            ],
            ..Default::default()
        };
        assert!(score_candidate(&comic_page).unwrap() >= 80);
    }

    #[test]
    fn deduplicate_preserves_distinct_urls_and_order() {
        let urls = vec![
            "https://example.com/p_00.png".to_string(),
            "https://example.com/p_01.png".to_string(),
            "HTTPS://EXAMPLE.COM/p_00.png".to_string(),
            "https://example.com/p_02.png".to_string(),
        ];
        let deduped = deduplicate_urls_preserving_order(urls);
        assert_eq!(
            deduped,
            vec![
                "https://example.com/p_00.png",
                "https://example.com/p_01.png",
                "https://example.com/p_02.png",
            ]
        );
    }

    #[test]
    fn validate_downloaded_image_checks_magic_dimensions_and_rejects_svg_or_tiny() {
        let valid_png = make_png_bytes(400, 600);
        let (mime, w, h) = validate_downloaded_image(&valid_png, Some("image/png"), false).unwrap();
        assert_eq!(mime, "image/png");
        assert_eq!((w, h), (400, 600));

        let small_png = make_png_bytes(48, 48);
        assert!(validate_downloaded_image(&small_png, Some("image/png"), false).is_err());
        assert!(validate_downloaded_image(&small_png, Some("image/png"), true).is_ok());

        let tiny_1x1 = make_png_bytes(1, 1);
        assert!(validate_downloaded_image(&tiny_1x1, Some("image/png"), true).is_err());

        let svg = b"<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"500\" height=\"500\"></svg>";
        assert!(validate_downloaded_image(svg, Some("image/svg+xml"), true).is_err());
        assert!(validate_downloaded_image(b"not an image payload at all 1234567890", None, true).is_err());
    }
}
