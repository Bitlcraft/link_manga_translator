use std::collections::HashSet;
use std::sync::Arc;
use std::time::Duration;

use reqwest::header::{CONTENT_TYPE, HeaderMap, RETRY_AFTER};
use reqwest::{Client, Response, StatusCode};
use tokio::sync::Semaphore;
use tokio::task::JoinSet;
use url::Url;

use crate::core::error::ExtractorError;
use crate::core::types::ExtractedImage;
use crate::extract::ExtractOptions;
use crate::extract::auth::ResolvedAuth;
use crate::extract::filter;

#[derive(Debug, Clone)]
pub struct DownloadCandidate {
    pub url: String,
    pub referer: Option<String>,
    pub twitter_size_fallback: bool,
    pub allow_small: bool,
    pub fallback_urls: Vec<String>,
}

impl DownloadCandidate {
    pub fn new(url: String, referer: Option<String>, twitter_size_fallback: bool) -> Self {
        Self {
            url,
            referer,
            twitter_size_fallback,
            allow_small: false,
            fallback_urls: Vec::new(),
        }
    }
}

pub fn normalize_x_photo_url(raw_url: &str, size_name: &str) -> String {
    let Ok(mut parsed) = Url::parse(raw_url) else {
        return raw_url.to_string();
    };
    let kept_pairs: Vec<(String, String)> = parsed
        .query_pairs()
        .filter(|(k, _)| k != "name")
        .map(|(k, v)| (k.into_owned(), v.into_owned()))
        .collect();
    {
        let mut qp = parsed.query_pairs_mut();
        qp.clear();
        for (k, v) in kept_pairs {
            qp.append_pair(&k, &v);
        }
        qp.append_pair("name", size_name);
    }
    parsed.to_string()
}

pub fn strip_name_query_param(raw_url: &str) -> String {
    let Ok(mut parsed) = Url::parse(raw_url) else {
        return raw_url.to_string();
    };
    let kept_pairs: Vec<(String, String)> = parsed
        .query_pairs()
        .filter(|(k, _)| k != "name")
        .map(|(k, v)| (k.into_owned(), v.into_owned()))
        .collect();
    if kept_pairs.is_empty() {
        parsed.set_query(None);
    } else {
        let mut qp = parsed.query_pairs_mut();
        qp.clear();
        for (k, v) in kept_pairs {
            qp.append_pair(&k, &v);
        }
    }
    parsed.to_string()
}

pub fn build_twitter_fallback_urls(raw_url: &str) -> Vec<String> {
    let candidates = [
        normalize_x_photo_url(raw_url, "orig"),
        normalize_x_photo_url(raw_url, "4096x4096"),
        normalize_x_photo_url(raw_url, "large"),
        strip_name_query_param(raw_url),
    ];
    let mut seen = HashSet::new();
    let mut out = Vec::with_capacity(candidates.len());
    for u in candidates {
        if seen.insert(u.clone()) {
            out.push(u);
        }
    }
    out
}

pub fn map_http_status(status: StatusCode, url: &str, headers: &HeaderMap) -> ExtractorError {
    let code = status.as_u16();
    if matches!(code, 401 | 403) {
        return ExtractorError::AuthRequired {
            status: code,
            url: url.to_string(),
        };
    }
    if code == 429 {
        return ExtractorError::HttpStatus {
            status: 429,
            url: url.to_string(),
            message: "Rate limited (HTTP 429)".to_string(),
        };
    }
    let mut message = status.canonical_reason().unwrap_or("HTTP error").to_string();
    if let Some(cf) = headers.get("cf-mitigated").and_then(|v| v.to_str().ok()) {
        message = format!("{message} (cf-mitigated: {cf})");
    }
    ExtractorError::HttpStatus {
        status: code,
        url: url.to_string(),
        message,
    }
}

pub fn map_reqwest_error(err: reqwest::Error, url: &str) -> ExtractorError {
    if err.is_timeout() {
        ExtractorError::Network(format!("Request timeout for {url}: {err}"))
    } else {
        ExtractorError::Network(format!("Request failed for {url}: {err}"))
    }
}

fn is_transient_retryable_status(status: StatusCode) -> bool {
    matches!(status.as_u16(), 429 | 502 | 503 | 504)
}

fn retry_delay_from_headers(headers: &HeaderMap) -> Duration {
    let secs = headers
        .get(RETRY_AFTER)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(1)
        .clamp(1, 2);
    Duration::from_secs(secs)
}

pub async fn send_get_with_short_retry(
    client: &Client,
    auth: &ResolvedAuth,
    url: &Url,
    default_referer: Option<&str>,
) -> Result<Response, ExtractorError> {
    let url_str = url.as_str();
    let req = auth.apply_common_headers(client.get(url.clone()), default_referer, url);
    let resp = req.send().await.map_err(|e| map_reqwest_error(e, url_str))?;

    if is_transient_retryable_status(resp.status()) {
        let delay = retry_delay_from_headers(resp.headers());
        tokio::time::sleep(delay).await;
        let retry_req = auth.apply_common_headers(client.get(url.clone()), default_referer, url);
        return retry_req
            .send()
            .await
            .map_err(|e| map_reqwest_error(e, url_str));
    }

    Ok(resp)
}

pub async fn read_body_capped(
    mut resp: Response,
    max_bytes: usize,
    url: &str,
) -> Result<Vec<u8>, ExtractorError> {
    if let Some(len) = resp.content_length() {
        if len > max_bytes as u64 {
            return Err(ExtractorError::Network(format!(
                "Response content-length ({len} bytes) exceeds limit ({max_bytes} bytes) for {url}"
            )));
        }
    }

    let initial_cap = resp
        .content_length()
        .map(|l| (l as usize).min(max_bytes).min(4 * 1024 * 1024))
        .unwrap_or(0);
    let mut buf = Vec::with_capacity(initial_cap);

    while let Some(chunk) = resp
        .chunk()
        .await
        .map_err(|e| map_reqwest_error(e, url))?
    {
        if buf.len().saturating_add(chunk.len()) > max_bytes {
            return Err(ExtractorError::Network(format!(
                "Response body exceeded max_image_bytes ({max_bytes} bytes) for {url}"
            )));
        }
        buf.extend_from_slice(&chunk);
    }

    Ok(buf)
}

pub async fn download_one_candidate(
    index: usize,
    client: &Client,
    auth: &ResolvedAuth,
    candidate: &DownloadCandidate,
    canonical_page_url: &str,
    opts: &ExtractOptions,
) -> Result<ExtractedImage, ExtractorError> {
    let parsed_base = Url::parse(&candidate.url)
        .map_err(|e| ExtractorError::InvalidUrl(candidate.url.clone(), e.to_string()))?;

    let is_pbs = parsed_base
        .host_str()
        .is_some_and(|h| h.eq_ignore_ascii_case("pbs.twimg.com"));

    let mut urls_to_try = if candidate.twitter_size_fallback || is_pbs {
        build_twitter_fallback_urls(&candidate.url)
    } else {
        vec![candidate.url.clone()]
    };
    for fb in &candidate.fallback_urls {
        if !urls_to_try.contains(fb) {
            urls_to_try.push(fb.clone());
        }
    }

    let referer = candidate.referer.as_deref().or(Some(canonical_page_url));
    let mut last_net_err: Option<ExtractorError> = None;

    for (attempt_idx, url_str) in urls_to_try.iter().enumerate() {
        let parsed = Url::parse(url_str)
            .map_err(|e| ExtractorError::InvalidUrl(url_str.clone(), e.to_string()))?;

        // Retry once on transient network/timeout/body-decode errors before falling back
        let mut retry_err: Option<ExtractorError> = None;
        for try_num in 0..2 {
            if try_num > 0 {
                tokio::time::sleep(Duration::from_millis(800)).await;
            }
            let resp = match send_get_with_short_retry(client, auth, &parsed, referer).await {
                Ok(r) => r,
                Err(e) => {
                    retry_err = Some(e);
                    continue;
                }
            };
            let status = resp.status();

            if status == StatusCode::NOT_FOUND && attempt_idx + 1 < urls_to_try.len() {
                retry_err = None;
                break;
            }

            if !status.is_success() {
                return Err(map_http_status(status, url_str, resp.headers()));
            }

            let effective_url = resp.url().to_string();
            let content_type = resp
                .headers()
                .get(CONTENT_TYPE)
                .and_then(|v| v.to_str().ok())
                .map(|s| s.split(';').next().unwrap_or(s).trim().to_ascii_lowercase());

            match read_body_capped(resp, opts.max_image_bytes, &effective_url).await {
                Ok(bytes) => {
                    let (mime_type, width, height) = filter::validate_downloaded_image(
                        &bytes,
                        content_type.as_deref(),
                        candidate.allow_small,
                    )?;
                    return Ok(ExtractedImage {
                        index,
                        source_url: effective_url,
                        bytes,
                        mime_type,
                        width,
                        height,
                    });
                }
                Err(e) => {
                    retry_err = Some(e);
                }
            }
        }

        if let Some(e) = retry_err {
            last_net_err = Some(e);
        }
    }

    if let Some(err) = last_net_err {
        return Err(err);
    }

    Err(ExtractorError::HttpStatus {
        status: 404,
        url: candidate.url.clone(),
        message: "Not Found".to_string(),
    })
}

pub async fn download_all(
    client: &Client,
    auth: Arc<ResolvedAuth>,
    candidates: &[DownloadCandidate],
    canonical_page_url: &str,
    opts: &ExtractOptions,
    warnings: &mut Vec<String>,
) -> Result<Vec<ExtractedImage>, ExtractorError> {
    if candidates.is_empty() {
        return Err(ExtractorError::NoImagesFound(canonical_page_url.to_string()));
    }

    let sem = Arc::new(Semaphore::new(opts.concurrency.max(1)));
    let opts_arc = Arc::new(opts.clone());
    let canonical_arc = Arc::new(canonical_page_url.to_string());
    let mut join_set = JoinSet::new();

    for (idx, cand) in candidates.iter().cloned().enumerate() {
        let sem_c = Arc::clone(&sem);
        let client_c = client.clone();
        let auth_c = Arc::clone(&auth);
        let opts_c = Arc::clone(&opts_arc);
        let canonical_c = Arc::clone(&canonical_arc);

        join_set.spawn(async move {
            let _permit = sem_c
                .acquire_owned()
                .await
                .map_err(|e| ExtractorError::Network(format!("Download semaphore closed: {e}")))?;
            let res =
                download_one_candidate(idx, &client_c, &auth_c, &cand, &canonical_c, &opts_c).await;
            Ok::<(usize, String, Result<ExtractedImage, ExtractorError>), ExtractorError>((
                idx,
                cand.url,
                res,
            ))
        });
    }

    let mut ordered_results: Vec<(usize, String, Result<ExtractedImage, ExtractorError>)> =
        Vec::with_capacity(candidates.len());

    while let Some(joined) = join_set.join_next().await {
        let item = joined
            .map_err(|e| ExtractorError::Network(format!("Download task panicked: {e}")))??;
        ordered_results.push(item);
    }

    ordered_results.sort_by_key(|(idx, _, _)| *idx);

    let mut images = Vec::with_capacity(ordered_results.len());
    let mut first_non_filter_err: Option<ExtractorError> = None;
    let mut first_filter_err: Option<ExtractorError> = None;

    for (_, url, res) in ordered_results {
        match res {
            Ok(mut img) => {
                img.index = images.len();
                images.push(img);
            }
            Err(err @ ExtractorError::AuthRequired { .. }) => {
                return Err(err);
            }
            Err(err @ ExtractorError::NoImagesFound(_)) => {
                warnings.push(format!("Skipped invalid image candidate {url}: {err}"));
                if first_filter_err.is_none() {
                    first_filter_err = Some(err);
                }
            }
            Err(err) => {
                if first_non_filter_err.is_none() {
                    first_non_filter_err = Some(err);
                }
            }
        }
    }

    if let Some(err) = first_non_filter_err {
        return Err(err);
    }

    if images.is_empty() {
        return Err(first_filter_err
            .unwrap_or_else(|| ExtractorError::NoImagesFound(canonical_page_url.to_string())));
    }

    Ok(images)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_x_photo_url_deduplicates_name_param() {
        let u1 = "http://127.0.0.1:8080/img/orig_test/ja_manga_01.png?name=orig";
        let norm1 = normalize_x_photo_url(u1, "orig");
        assert_eq!(norm1.matches("name=").count(), 1);
        assert!(norm1.ends_with("?name=orig"));

        let u2 = "https://pbs.twimg.com/media/ABC123?format=jpg&name=small";
        let norm2 = normalize_x_photo_url(u2, "orig");
        assert_eq!(norm2.matches("name=").count(), 1);
        assert!(norm2.contains("format=jpg"));
        assert!(norm2.contains("name=orig"));
    }

    #[test]
    fn build_twitter_fallback_urls_orders_orig_4096_large_bare() {
        let u = "http://127.0.0.1:8080/img/orig_fallback/en_comic_01.png";
        let chain = build_twitter_fallback_urls(u);
        assert_eq!(
            chain,
            vec![
                "http://127.0.0.1:8080/img/orig_fallback/en_comic_01.png?name=orig",
                "http://127.0.0.1:8080/img/orig_fallback/en_comic_01.png?name=4096x4096",
                "http://127.0.0.1:8080/img/orig_fallback/en_comic_01.png?name=large",
                "http://127.0.0.1:8080/img/orig_fallback/en_comic_01.png",
            ]
        );
    }
}
