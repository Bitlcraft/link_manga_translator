use reqwest::header::{ACCEPT, REFERER};
use serde::Deserialize;
use url::Url;

use crate::core::error::{AppError, ExtractorError};
use crate::extract::ExtractOptions;
use crate::extract::auth::ResolvedAuth;
use crate::extract::downloader::DownloadCandidate;

#[derive(Debug, Clone)]
pub struct PixivPlan {
    pub canonical_url: String,
    pub provider: String,
    pub title: Option<String>,
    pub candidates: Vec<DownloadCandidate>,
    pub warnings: Vec<String>,
}

pub fn is_pixiv_url(url: &Url) -> bool {
    let Some(host) = url.host_str() else {
        return false;
    };
    let host_lower = host.to_ascii_lowercase();
    host_lower == "pixiv.net" || host_lower.ends_with(".pixiv.net")
}

pub fn extract_illust_id(url: &Url) -> Option<String> {
    // Matches /artworks/138131644, /en/artworks/138131644, /i/138131644
    let segments: Vec<&str> = url.path_segments()?.collect();
    for (i, seg) in segments.iter().enumerate() {
        if (*seg == "artworks" || *seg == "i") && i + 1 < segments.len() {
            let cand = segments[i + 1];
            if !cand.is_empty() && cand.chars().all(|c| c.is_ascii_digit()) {
                return Some(cand.to_string());
            }
        }
    }
    // Matches member_illust.php?illust_id=138131644
    for (k, v) in url.query_pairs() {
        if k == "illust_id" && !v.is_empty() && v.chars().all(|c| c.is_ascii_digit()) {
            return Some(v.into_owned());
        }
    }
    None
}

#[derive(Debug, Deserialize)]
struct PixivPagesResp {
    #[serde(default)]
    error: bool,
    #[serde(default)]
    message: String,
    #[serde(default)]
    body: Vec<PixivPageItem>,
}

#[derive(Debug, Deserialize)]
struct PixivPageItem {
    urls: PixivPageUrls,
}

#[derive(Debug, Deserialize)]
struct PixivPageUrls {
    original: Option<String>,
    regular: Option<String>,
    small: Option<String>,
}

#[derive(Debug, Deserialize)]
struct PixivIllustResp {
    #[serde(default)]
    error: bool,
    body: Option<PixivIllustBody>,
}

#[derive(Debug, Deserialize)]
struct PixivIllustBody {
    #[serde(rename = "illustTitle")]
    illust_title: Option<String>,
    #[serde(rename = "userName")]
    user_name: Option<String>,
}

pub async fn extract_pixiv_plan(
    url: &Url,
    client: &reqwest::Client,
    auth: &ResolvedAuth,
    opts: &ExtractOptions,
) -> Result<PixivPlan, AppError> {
    let illust_id = extract_illust_id(url).ok_or_else(|| {
        ExtractorError::NoImagesFound(format!(
            "Не удалось извлечь ID работы Pixiv из ссылки: {url}"
        ))
    })?;

    let canonical_url = format!("https://www.pixiv.net/artworks/{illust_id}");
    let pages_api = format!("https://www.pixiv.net/ajax/illust/{illust_id}/pages?lang=en");
    let illust_api = format!("https://www.pixiv.net/ajax/illust/{illust_id}?lang=en");

    let req = client
        .get(&pages_api)
        .header(ACCEPT, "application/json")
        .header(REFERER, &canonical_url);
    let _ = auth;

    let resp = req
        .send()
        .await
        .map_err(|e| ExtractorError::Network(format!("{pages_api}: {e}")))?;

    let status = resp.status();
    if status.as_u16() == 401 || status.as_u16() == 403 {
        return Err(ExtractorError::AuthRequired {
            status: status.as_u16(),
            url: format!(
                "{canonical_url} (для R-18 или закрытых работ Pixiv добавьте cookie PHPSESSID в «Cookies / Авторизация»)"
            ),
        }
        .into());
    }
    if !status.is_success() {
        return Err(ExtractorError::HttpStatus {
            url: pages_api,
            status: status.as_u16(),
            message: format!("Pixiv API HTTP {status}"),
        }
        .into());
    }

    let parsed: PixivPagesResp = resp.json().await.map_err(|e| {
        ExtractorError::Network(format!("Не удалось разобрать ответ Pixiv API: {e}"))
    })?;

    if parsed.error || parsed.body.is_empty() {
        let msg = if parsed.message.is_empty() {
            format!(
                "{canonical_url} (Pixiv не вернул страницы — возможно, работа R-18; добавьте cookie PHPSESSID)"
            )
        } else {
            format!(
                "{canonical_url} (Pixiv API: {}; для R-18 укажите cookie PHPSESSID)",
                parsed.message
            )
        };
        return Err(ExtractorError::AuthRequired {
            status: 403,
            url: msg,
        }
        .into());
    }

    let mut candidates = Vec::new();
    for item in parsed.body.into_iter().take(opts.max_images) {
        // Prefer Pixiv's 1200px `regular` (img-master) first so multi-page manga downloads fast
        // without i.pximg.net throttling/timeouts, with automatic fallback to `original` and `small`.
        let mut urls: Vec<String> = Vec::new();
        for u in [item.urls.regular, item.urls.original, item.urls.small]
            .into_iter()
            .flatten()
        {
            if !urls.contains(&u) {
                urls.push(u);
            }
        }
        if let Some(primary) = urls.first().cloned() {
            let mut cand = DownloadCandidate::new(
                primary,
                Some("https://www.pixiv.net/".to_string()),
                false,
            );
            cand.fallback_urls = urls.into_iter().skip(1).collect();
            candidates.push(cand);
        }
    }

    if candidates.is_empty() {
        return Err(ExtractorError::NoImagesFound(canonical_url).into());
    }

    // Best-effort fetch title
    let mut title = None;
    let title_req = client
        .get(&illust_api)
        .header(ACCEPT, "application/json")
        .header(REFERER, &canonical_url);
    if let Ok(r) = title_req.send().await {
        if let Ok(info) = r.json::<PixivIllustResp>().await {
            if !info.error {
                if let Some(body) = info.body {
                    title = match (body.illust_title, body.user_name) {
                        (Some(t), Some(u)) if !t.is_empty() && !u.is_empty() => {
                            Some(format!("{t} — {u}"))
                        }
                        (Some(t), _) if !t.is_empty() => Some(t),
                        _ => None,
                    };
                }
            }
        }
    }

    Ok(PixivPlan {
        canonical_url,
        provider: "pixiv_ajax".to_string(),
        title,
        candidates,
        warnings: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_pixiv_artwork_urls() {
        let u1 = Url::parse("https://www.pixiv.net/en/artworks/138131644#1").unwrap();
        assert!(is_pixiv_url(&u1));
        assert_eq!(extract_illust_id(&u1).as_deref(), Some("138131644"));

        let u2 = Url::parse("https://www.pixiv.net/artworks/98765432").unwrap();
        assert!(is_pixiv_url(&u2));
        assert_eq!(extract_illust_id(&u2).as_deref(), Some("98765432"));

        let u3 = Url::parse("https://www.pixiv.net/member_illust.php?mode=medium&illust_id=555111").unwrap();
        assert_eq!(extract_illust_id(&u3).as_deref(), Some("555111"));
    }
}
