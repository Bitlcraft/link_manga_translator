use std::sync::OnceLock;

use regex::Regex;
use scraper::{ElementRef, Html, Selector};
use serde_json::Value;
use url::Url;

use crate::core::error::ExtractorError;
use crate::core::types::ExtractedImage;
use crate::extract::ExtractOptions;
use crate::extract::auth::ResolvedAuth;
use crate::extract::downloader;
use crate::extract::filter::{self, AncestorMeta, ImageCandidate};

#[derive(Debug, Clone)]
pub enum GenericExtractOutcome {
    DirectImage(ExtractedImage),
    CandidateUrls {
        canonical_url: String,
        provider: String,
        title: Option<String>,
        urls: Vec<String>,
        warnings: Vec<String>,
    },
}

const LAZY_IMAGE_ATTRS: &[&str] = &[
    "data-hi-res-src",
    "data-full-src",
    "data-original",
    "data-lazy-src",
    "data-src",
    "data-url",
    "data-echo",
    "data-lazy",
    "data-image",
];

fn bg_image_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r#"(?i)background(?:-image)?\s*:[^;]*url\(\s*['"]?([^'")\s]+)['"]?\s*\)"#)
            .expect("valid background-image regex")
    })
}

fn script_url_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r#"(?i)["'](((?:https?:)?//[^"'\s<>]+|/[^"'\s<>]+)\.(?:png|jpe?g|webp|gif|avif)(?:\?[^"'\s<>]*)?)["']"#,
        )
        .expect("valid script url regex")
    })
}

fn is_dangerous_scheme(raw: &str) -> bool {
    let lower = raw.trim().to_ascii_lowercase();
    const BLOCKED: &[&str] = &[
        "data:",
        "javascript:",
        "blob:",
        "mailto:",
        "ftp:",
        "about:",
        "file:",
        "tel:",
        "sms:",
        "vbscript:",
    ];
    BLOCKED.iter().any(|s| lower.starts_with(s))
}

pub fn resolve_candidate_url(raw: &str, base: &Url) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.starts_with('#') || is_dangerous_scheme(trimmed) {
        return None;
    }
    let joined = base.join(trimmed).ok()?;
    if !matches!(joined.scheme(), "http" | "https") || !joined.has_host() {
        return None;
    }
    Some(joined.to_string())
}

fn split_srcset_entries(srcset: &str) -> Vec<String> {
    let raw_parts: Vec<&str> = srcset.split(',').collect();
    let mut entries: Vec<String> = Vec::new();

    for part in raw_parts {
        if entries.is_empty() {
            entries.push(part.to_string());
            continue;
        }
        let prev_trimmed = entries.last().expect("non-empty").trim();
        let prev_has_space = prev_trimmed.chars().any(char::is_whitespace);
        let next_starts_with_space = part.starts_with(char::is_whitespace);
        let next_trimmed = part.trim_start();
        let next_looks_like_new_url = next_trimmed.starts_with("http://")
            || next_trimmed.starts_with("https://")
            || next_trimmed.starts_with("//");

        if prev_has_space || next_starts_with_space || next_looks_like_new_url {
            entries.push(part.to_string());
        } else if let Some(last) = entries.last_mut() {
            last.push(',');
            last.push_str(part);
        }
    }

    entries
}

pub fn select_best_srcset_url(srcset: &str, base: &Url) -> Option<String> {
    let mut best: Option<(f64, String)> = None;

    for entry in split_srcset_entries(srcset) {
        let trimmed = entry.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let raw_url = match parts.next() {
            Some(u) => u,
            None => continue,
        };
        let resolved = match resolve_candidate_url(raw_url, base) {
            Some(u) => u,
            None => continue,
        };
        if let Ok(parsed) = Url::parse(&resolved) {
            let path_lower = parsed.path().to_ascii_lowercase();
            if filter::is_non_comic_extension(&path_lower) || filter::is_placeholder_url(&resolved) {
                continue;
            }
        }

        let score = if let Some(desc) = parts.next() {
            let d = desc.trim().to_ascii_lowercase();
            if let Some(num_str) = d.strip_suffix('w') {
                num_str.parse::<f64>().unwrap_or(1.0)
            } else if let Some(num_str) = d.strip_suffix('x') {
                num_str.parse::<f64>().unwrap_or(1.0) * 1000.0
            } else {
                1.0
            }
        } else {
            1.0
        };

        let replace = match &best {
            None => true,
            Some((best_score, _)) => score > *best_score,
        };
        if replace {
            best = Some((score, resolved));
        }
    }

    best.map(|(_, u)| u)
}

fn parse_html_dim(val: Option<&str>) -> Option<u32> {
    let raw = val?.trim();
    if raw.is_empty() || raw.ends_with('%') {
        return None;
    }
    let digits = raw
        .strip_suffix("px")
        .unwrap_or(raw)
        .trim();
    digits.parse::<u32>().ok()
}

fn collect_ancestors(el: ElementRef<'_>) -> Vec<AncestorMeta> {
    el.ancestors()
        .filter_map(ElementRef::wrap)
        .map(|anc| AncestorMeta {
            tag: anc.value().name().to_string(),
            id: anc.value().attr("id").unwrap_or("").to_string(),
            classes: anc.value().attr("class").unwrap_or("").to_string(),
        })
        .collect()
}

fn extract_img_best_url(img: ElementRef<'_>, base: &Url) -> Option<String> {
    for attr in LAZY_IMAGE_ATTRS {
        if let Some(val) = img.value().attr(attr) {
            if let Some(resolved) = resolve_candidate_url(val, base) {
                if !filter::is_placeholder_url(&resolved) {
                    return Some(resolved);
                }
            }
        }
    }

    for srcset_attr in ["data-srcset", "srcset"] {
        if let Some(val) = img.value().attr(srcset_attr) {
            if let Some(best) = select_best_srcset_url(val, base) {
                return Some(best);
            }
        }
    }

    if let Some(val) = img.value().attr("src") {
        if let Some(resolved) = resolve_candidate_url(val, base) {
            return Some(resolved);
        }
    }

    None
}

fn extract_picture_best_candidate(picture: ElementRef<'_>, base: &Url) -> Option<ImageCandidate> {
    let img_sel = Selector::parse("img").ok()?;
    let source_sel = Selector::parse("source").ok()?;

    let child_img = picture.select(&img_sel).next();

    // 1. Prefer explicit lazy-load attribute on child <img> if non-placeholder
    if let Some(img) = child_img {
        for attr in LAZY_IMAGE_ATTRS {
            if let Some(val) = img.value().attr(attr) {
                if let Some(resolved) = resolve_candidate_url(val, base) {
                    if !filter::is_placeholder_url(&resolved) {
                        return Some(ImageCandidate {
                            url: resolved,
                            html_width: parse_html_dim(img.value().attr("width")),
                            html_height: parse_html_dim(img.value().attr("height")),
                            element_classes: img.value().attr("class").unwrap_or("").to_string(),
                            element_id: img.value().attr("id").unwrap_or("").to_string(),
                            alt: img.value().attr("alt").unwrap_or("").to_string(),
                            ancestors: collect_ancestors(picture),
                            from_structured_data: false,
                        });
                    }
                }
            }
        }
    }

    // 2. Check <source> elements (skipping image/svg+xml)
    let mut best_source_url: Option<String> = None;
    for src_el in picture.select(&source_sel) {
        if let Some(ty) = src_el.value().attr("type") {
            if ty.to_ascii_lowercase().contains("svg") {
                continue;
            }
        }
        for attr in ["data-srcset", "srcset"] {
            if let Some(val) = src_el.value().attr(attr) {
                if let Some(u) = select_best_srcset_url(val, base) {
                    best_source_url = Some(u);
                    break;
                }
            }
        }
        if best_source_url.is_none() {
            for attr in ["data-src", "src"] {
                if let Some(val) = src_el.value().attr(attr) {
                    if let Some(u) = resolve_candidate_url(val, base) {
                        if !filter::is_placeholder_url(&u) {
                            best_source_url = Some(u);
                            break;
                        }
                    }
                }
            }
        }
        if best_source_url.is_some() {
            break;
        }
    }

    let url = best_source_url.or_else(|| child_img.and_then(|img| extract_img_best_url(img, base)))?;

    let (html_width, html_height, element_classes, element_id, alt) = if let Some(img) = child_img {
        (
            parse_html_dim(img.value().attr("width")),
            parse_html_dim(img.value().attr("height")),
            img.value().attr("class").unwrap_or("").to_string(),
            img.value().attr("id").unwrap_or("").to_string(),
            img.value().attr("alt").unwrap_or("").to_string(),
        )
    } else {
        (
            None,
            None,
            picture.value().attr("class").unwrap_or("").to_string(),
            picture.value().attr("id").unwrap_or("").to_string(),
            String::new(),
        )
    };

    Some(ImageCandidate {
        url,
        html_width,
        html_height,
        element_classes,
        element_id,
        alt,
        ancestors: collect_ancestors(picture),
        from_structured_data: false,
    })
}

fn collect_urls_from_json(value: &Value, base: &Url, out: &mut Vec<String>) {
    match value {
        Value::String(s) => {
            if let Some(resolved) = resolve_candidate_url(s, base) {
                if let Ok(u) = Url::parse(&resolved) {
                    let path_lower = u.path().to_ascii_lowercase();
                    let has_img_ext = [
                        ".png", ".jpg", ".jpeg", ".webp", ".gif", ".avif",
                    ]
                    .iter()
                    .any(|ext| path_lower.ends_with(ext));
                    if has_img_ext || path_lower.contains("/img/") || path_lower.contains("/image") {
                        out.push(resolved);
                    }
                }
            }
        }
        Value::Array(arr) => {
            for item in arr {
                collect_urls_from_json(item, base, out);
            }
        }
        Value::Object(map) => {
            const PRIORITY_KEYS: &[&str] = &[
                "images",
                "pages",
                "chapter",
                "urls",
                "media",
                "files",
                "slides",
                "image",
                "contentUrl",
                "associatedMedia",
                "hasPart",
                "url",
                "src",
                "props",
                "pageProps",
                "data",
            ];
            for key in PRIORITY_KEYS {
                if let Some(v) = map.get(*key) {
                    collect_urls_from_json(v, base, out);
                }
            }
            for (k, v) in map {
                if !PRIORITY_KEYS.contains(&k.as_str()) {
                    collect_urls_from_json(v, base, out);
                }
            }
        }
        _ => {}
    }
}

fn extract_json_ld_urls(value: &Value, base: &Url, out: &mut Vec<String>) {
    match value {
        Value::Array(arr) => {
            for item in arr {
                extract_json_ld_urls(item, base, out);
            }
        }
        Value::Object(map) => {
            for key in ["image", "contentUrl", "associatedMedia", "hasPart"] {
                if let Some(v) = map.get(key) {
                    collect_urls_from_json(v, base, out);
                }
            }
        }
        _ => {}
    }
}

pub fn extract_from_html(
    html: &str,
    final_url: &Url,
    opts: &ExtractOptions,
) -> Result<(Option<String>, Vec<String>, Vec<String>), ExtractorError> {
    let doc = Html::parse_document(html);

    let title = Selector::parse("title")
        .ok()
        .and_then(|sel| doc.select(&sel).next())
        .map(|el| el.text().collect::<String>().trim().to_string())
        .filter(|t| !t.is_empty());

    let base_url = Selector::parse("base[href]")
        .ok()
        .and_then(|sel| doc.select(&sel).next())
        .and_then(|el| el.value().attr("href"))
        .and_then(|href| resolve_candidate_url(href, final_url))
        .and_then(|resolved| Url::parse(&resolved).ok())
        .unwrap_or_else(|| final_url.clone());

    // Tier A: DOM-order extraction (picture, img, [style])
    let mut tier_a_candidates = Vec::new();
    if let Ok(dom_sel) = Selector::parse("picture, img, [style]") {
        for el in doc.select(&dom_sel) {
            let tag = el.value().name();
            if tag.eq_ignore_ascii_case("picture") {
                if let Some(cand) = extract_picture_best_candidate(el, &base_url) {
                    tier_a_candidates.push(cand);
                }
            } else if tag.eq_ignore_ascii_case("img") {
                let inside_picture = el
                    .ancestors()
                    .filter_map(ElementRef::wrap)
                    .any(|anc| anc.value().name().eq_ignore_ascii_case("picture"));
                if inside_picture {
                    continue;
                }
                if let Some(url) = extract_img_best_url(el, &base_url) {
                    tier_a_candidates.push(ImageCandidate {
                        url,
                        html_width: parse_html_dim(el.value().attr("width")),
                        html_height: parse_html_dim(el.value().attr("height")),
                        element_classes: el.value().attr("class").unwrap_or("").to_string(),
                        element_id: el.value().attr("id").unwrap_or("").to_string(),
                        alt: el.value().attr("alt").unwrap_or("").to_string(),
                        ancestors: collect_ancestors(el),
                        from_structured_data: false,
                    });
                }
            } else if let Some(style) = el.value().attr("style") {
                for cap in bg_image_regex().captures_iter(style) {
                    if let Some(m) = cap.get(1) {
                        if let Some(url) = resolve_candidate_url(m.as_str(), &base_url) {
                            tier_a_candidates.push(ImageCandidate {
                                url,
                                html_width: None,
                                html_height: None,
                                element_classes: el.value().attr("class").unwrap_or("").to_string(),
                                element_id: el.value().attr("id").unwrap_or("").to_string(),
                                alt: String::new(),
                                ancestors: collect_ancestors(el),
                                from_structured_data: false,
                            });
                        }
                    }
                }
            }
        }
    }

    let mut urls = filter::filter_candidates(tier_a_candidates);

    // Tier B: __NEXT_DATA__ & JSON-LD structured scripts
    if urls.is_empty() {
        let mut raw_structured_urls = Vec::new();
        if let Ok(next_sel) = Selector::parse("script#__NEXT_DATA__") {
            for script in doc.select(&next_sel) {
                let text = script.inner_html();
                if let Ok(json_val) = serde_json::from_str::<Value>(&text) {
                    collect_urls_from_json(&json_val, &base_url, &mut raw_structured_urls);
                }
            }
        }
        if let Ok(ld_sel) = Selector::parse(r#"script[type="application/ld+json"]"#) {
            for script in doc.select(&ld_sel) {
                let text = script.inner_html();
                if let Ok(json_val) = serde_json::from_str::<Value>(&text) {
                    extract_json_ld_urls(&json_val, &base_url, &mut raw_structured_urls);
                }
            }
        }
        let structured_cands = raw_structured_urls
            .into_iter()
            .map(|url| ImageCandidate {
                url,
                from_structured_data: true,
                ..Default::default()
            })
            .collect();
        urls = filter::filter_candidates(structured_cands);
    }

    // Tier C: Inline <script> JS URL arrays
    if urls.is_empty() {
        let mut raw_script_urls = Vec::new();
        if let Ok(script_sel) = Selector::parse("script:not([src])") {
            for script in doc.select(&script_sel) {
                let ty = script.value().attr("type").unwrap_or("").to_ascii_lowercase();
                if !ty.is_empty() && !ty.contains("javascript") && ty != "module" {
                    continue;
                }
                let text = script
                    .inner_html()
                    .replace(r"\/", "/")
                    .replace(r"\u002F", "/")
                    .replace(r"\u002f", "/");
                for cap in script_url_regex().captures_iter(&text) {
                    if let Some(m) = cap.get(1) {
                        if let Some(resolved) = resolve_candidate_url(m.as_str(), &base_url) {
                            raw_script_urls.push(resolved);
                        }
                    }
                }
            }
        }
        let script_cands = raw_script_urls
            .into_iter()
            .map(|url| ImageCandidate {
                url,
                from_structured_data: true,
                ..Default::default()
            })
            .collect();
        urls = filter::filter_candidates(script_cands);
    }

    // Tier D: Meta fallback (og:image / twitter:image)
    if urls.is_empty() {
        let mut meta_cands = Vec::new();
        if let Ok(meta_sel) = Selector::parse(
            r#"meta[property="og:image"], meta[property="og:image:url"], meta[name="twitter:image"], meta[name="twitter:image:src"]"#,
        ) {
            for meta in doc.select(&meta_sel) {
                if let Some(content) = meta.value().attr("content") {
                    if let Some(url) = resolve_candidate_url(content, &base_url) {
                        meta_cands.push(ImageCandidate {
                            url,
                            from_structured_data: true,
                            ..Default::default()
                        });
                    }
                }
            }
        }
        urls = filter::filter_candidates(meta_cands);
    }

    if urls.is_empty() {
        return Err(ExtractorError::NoImagesFound(final_url.to_string()));
    }

    let mut warnings = Vec::new();
    let max_images = opts.max_images.max(1);
    if urls.len() > max_images {
        warnings.push(format!(
            "Truncated extracted image list from {} to max_images ({})",
            urls.len(),
            max_images
        ));
        urls.truncate(max_images);
    }

    Ok((title, urls, warnings))
}

pub async fn extract_generic(
    target_url: &Url,
    client: &reqwest::Client,
    auth: &ResolvedAuth,
    opts: &ExtractOptions,
) -> Result<GenericExtractOutcome, ExtractorError> {
    let resp = downloader::send_get_with_short_retry(client, auth, target_url, None).await?;
    let status = resp.status();
    let final_url = resp.url().clone();

    if !status.is_success() {
        return Err(downloader::map_http_status(
            status,
            final_url.as_str(),
            resp.headers(),
        ));
    }

    let content_type = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.split(';').next().unwrap_or(s).trim().to_ascii_lowercase())
        .unwrap_or_default();

    let bytes = downloader::read_body_capped(resp, opts.max_image_bytes, final_url.as_str()).await?;

    if content_type == "image/svg+xml" || content_type.contains("icon") {
        return Err(ExtractorError::NoImagesFound(final_url.to_string()));
    }

    let is_direct_image = content_type.starts_with("image/")
        || ((content_type.is_empty() || content_type == "application/octet-stream")
            && filter::is_raster_image_magic(&bytes));

    if is_direct_image {
        let ct_opt = if content_type.is_empty() {
            None
        } else {
            Some(content_type.as_str())
        };
        let (mime_type, width, height) =
            filter::validate_downloaded_image(&bytes, ct_opt, true)?;
        return Ok(GenericExtractOutcome::DirectImage(ExtractedImage {
            index: 0,
            source_url: final_url.to_string(),
            bytes,
            mime_type,
            width,
            height,
        }));
    }

    let html = String::from_utf8_lossy(&bytes);
    let (title, urls, warnings) = extract_from_html(&html, &final_url, opts)?;

    Ok(GenericExtractOutcome::CandidateUrls {
        canonical_url: final_url.to_string(),
        provider: "generic_html".to_string(),
        title,
        urls,
        warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn select_best_srcset_url_picks_highest_descriptor_and_handles_cdn_commas() {
        let base = Url::parse("https://example.com/comic/ch1").unwrap();
        let srcset = "https://example.com/img/chrome/lowres_400.png 400w, https://example.com/img/fixture/seq_ja_p03.png 900w";
        assert_eq!(
            select_best_srcset_url(srcset, &base).as_deref(),
            Some("https://example.com/img/fixture/seq_ja_p03.png")
        );

        let cdn_srcset = "https://cdn.example.com/cdn-cgi/image/w=400,q=80/p1.jpg 1x, https://cdn.example.com/cdn-cgi/image/w=1200,q=90/p1.jpg 2x";
        assert_eq!(
            select_best_srcset_url(cdn_srcset, &base).as_deref(),
            Some("https://cdn.example.com/cdn-cgi/image/w=1200,q=90/p1.jpg")
        );
    }

    #[test]
    fn resolve_candidate_url_handles_base_and_rejects_dangerous_schemes() {
        let base = Url::parse("https://example.com/cdn/ch1/").unwrap();
        assert_eq!(
            resolve_candidate_url("01.png", &base).as_deref(),
            Some("https://example.com/cdn/ch1/01.png")
        );
        assert_eq!(
            resolve_candidate_url("//img.example.com/02.png", &base).as_deref(),
            Some("https://img.example.com/02.png")
        );
        assert_eq!(
            resolve_candidate_url("/../../etc/passwd.png?x=1", &base).as_deref(),
            Some("https://example.com/etc/passwd.png?x=1")
        );
        assert!(resolve_candidate_url("javascript:alert(1)", &base).is_none());
        assert!(resolve_candidate_url("data:image/png;base64,AAA", &base).is_none());
        assert!(resolve_candidate_url("blob:https://example.com/123", &base).is_none());
    }

    #[test]
    fn extract_from_html_supports_base_picture_lazy_background_next_jsonld_script_and_og() {
        let opts = ExtractOptions::default();
        let page_url = Url::parse("https://example.com/read/1").unwrap();

        let html_dom = r#"
        <html>
          <head>
            <title>Test Chapter</title>
            <base href="https://cdn.example.com/ch1/"/>
            <meta property="og:image" content="https://cdn.example.com/preview_og.png"/>
          </head>
          <body>
            <div class="reader">
              <img src="pixel.gif" data-src="01.png"/>
              <picture>
                <source srcset="https://cdn.example.com/img/chrome/lowres_400.png 400w, 02.png 1200w"/>
                <img src="https://cdn.example.com/img/chrome/lowres_400.png" srcset="https://cdn.example.com/img/chrome/lowres_400.png 400w, 02.png 1200w"/>
              </picture>
              <div style="background-image: url('03.png')"></div>
            </div>
          </body>
        </html>"#;
        let (title, urls, _) = extract_from_html(html_dom, &page_url, &opts).unwrap();
        assert_eq!(title.as_deref(), Some("Test Chapter"));
        assert_eq!(
            urls,
            vec![
                "https://cdn.example.com/ch1/01.png",
                "https://cdn.example.com/ch1/02.png",
                "https://cdn.example.com/ch1/03.png",
            ]
        );

        let html_next = r#"<html><body><script id="__NEXT_DATA__" type="application/json">{"props":{"pageProps":{"chapter":{"images":["https://cdn.example.com/p1.png","https://cdn.example.com/p2.png"]}}}}</script></body></html>"#;
        let (_, next_urls, _) = extract_from_html(html_next, &page_url, &opts).unwrap();
        assert_eq!(
            next_urls,
            vec!["https://cdn.example.com/p1.png", "https://cdn.example.com/p2.png"]
        );

        let html_script = r#"<html><body><script>window.__PAGES__ = ["https:\/\/cdn.example.com\/s1.png", "/s2.webp"];</script></body></html>"#;
        let (_, script_urls, _) = extract_from_html(html_script, &page_url, &opts).unwrap();
        assert_eq!(
            script_urls,
            vec!["https://cdn.example.com/s1.png", "https://example.com/s2.webp"]
        );

        let html_og = r#"<html><head><meta property="og:image" content="https://cdn.example.com/og.png"/></head><body><p>Minimal</p></body></html>"#;
        let (_, og_urls, _) = extract_from_html(html_og, &page_url, &opts).unwrap();
        assert_eq!(og_urls, vec!["https://cdn.example.com/og.png"]);
    }

    #[test]
    fn extract_from_html_checks_immediate_parent_for_chrome_picture_and_reader() {
        let opts = ExtractOptions::default();
        let page_url = Url::parse("https://example.com/comic/ch1").unwrap();

        let html = r#"
        <html>
          <body>
            <header><img src="/chrome_header.png"/></header>
            <nav><img src="/chrome_nav.png"/></nav>
            <aside><img src="/chrome_aside.png"/></aside>
            <picture>
              <source srcset="/pages/hi.webp 1200w"/>
              <img src="/pages/fallback.jpg"/>
            </picture>
            <div class="reader">
              <img src="/pages/logo_p01.png"/>
            </div>
            <footer><img src="/chrome_footer.png"/></footer>
          </body>
        </html>"#;

        let (_, urls, _) = extract_from_html(html, &page_url, &opts).unwrap();
        assert_eq!(
            urls,
            vec![
                "https://example.com/pages/hi.webp",
                "https://example.com/pages/logo_p01.png",
            ]
        );
    }
}
