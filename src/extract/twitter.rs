use std::collections::HashSet;

use reqwest::header::{AUTHORIZATION, HeaderMap, SERVER, USER_AGENT};
use reqwest::{Client, StatusCode};
use scraper::{Html, Selector};
use serde_json::Value;
use url::Url;

use crate::core::error::ExtractorError;
use crate::extract::ExtractOptions;
use crate::extract::auth::ResolvedAuth;
use crate::extract::downloader::{self, DownloadCandidate};

pub const X_PUBLIC_BEARER: &str = "AAAAAAAAAAAAAAAAAAAAANRILgAAAAAAnNwIzUejRCOuH5E6I8xnZz4puTs%3D1Zv7ttfk8LF81IUq16cHjhLTvJu4FA33AGWWjCpTnA";

const X_GRAPHQL_QUERY_IDS: &[&str] = &[
    "0hWvDhmW8YQ-S_ib3azIrw",
    "xOhkmRac04YFZmOzU9PJHg",
];

const X_GRAPHQL_FEATURES: &str = r#"{"creator_subscriptions_tweet_preview_api_enabled":true,"communities_web_enable_tweet_community_results_fetch":true,"c9s_tweet_anatomy_moderator_badge_enabled":true,"articles_preview_enabled":true,"responsive_web_edit_tweet_api_enabled":true,"graphql_is_translatable_rweb_tweet_is_translatable_enabled":true,"view_counts_everywhere_api_enabled":true,"longform_notetweets_consumption_enabled":true,"responsive_web_twitter_article_tweet_consumption_enabled":true,"tweet_awards_web_tipping_enabled":false,"creator_subscriptions_quote_tweet_preview_enabled":false,"freedom_of_speech_not_reach_fetch_enabled":true,"standardized_nudges_misinfo":true,"tweet_with_visibility_results_prefer_gql_limited_actions_policy_enabled":true,"rweb_video_timestamps_enabled":true,"longform_notetweets_rich_text_read_enabled":true,"longform_notetweets_inline_media_enabled":true,"responsive_web_enhance_cards_enabled":false}"#;

const X_GRAPHQL_FIELD_TOGGLES: &str = r#"{"withArticleRichContentState":true,"withArticlePlainText":false,"withGrokAnalyze":false,"withDisallowedReplyControls":false}"#;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TweetRef {
    pub tweet_id: String,
    pub username: Option<String>,
    pub canonical_url: String,
    pub path_segment: String,
}

#[derive(Debug, Clone)]
pub struct TwitterExtractPlan {
    pub canonical_url: String,
    pub provider: String,
    pub title: Option<String>,
    pub candidates: Vec<DownloadCandidate>,
    pub warnings: Vec<String>,
}

#[derive(Debug, Default)]
struct ExtractAttemptState {
    saw_auth_status: Option<u16>,
    saw_rate_limit: bool,
    saw_not_found: bool,
    saw_video_only: bool,
    saw_network_timeout: bool,
    warnings: Vec<String>,
}

pub fn is_twitter_url(url: &Url) -> bool {
    let Some(host) = url.host_str() else {
        return false;
    };
    matches!(
        host.to_ascii_lowercase().as_str(),
        "x.com"
            | "www.x.com"
            | "mobile.x.com"
            | "twitter.com"
            | "www.twitter.com"
            | "mobile.twitter.com"
            | "m.twitter.com"
            | "fxtwitter.com"
            | "www.fxtwitter.com"
            | "d.fxtwitter.com"
            | "g.fxtwitter.com"
            | "fixupx.com"
            | "www.fixupx.com"
            | "vxtwitter.com"
            | "www.vxtwitter.com"
            | "c.vxtwitter.com"
            | "twittpr.com"
            | "www.twittpr.com"
            | "xcancel.com"
            | "www.xcancel.com"
    )
}

pub fn parse_tweet_ref(url: &Url) -> Result<TweetRef, ExtractorError> {
    let segments: Vec<&str> = url
        .path_segments()
        .map(|s| s.filter(|seg| !seg.is_empty()).collect())
        .unwrap_or_default();

    let (username, tweet_id) = match segments.as_slice() {
        ["i", "web", "status" | "statuses", id, ..] => (None, *id),
        ["i", "status" | "statuses", id, ..] => (None, *id),
        ["status" | "statuses", id, ..] => (None, *id),
        [user, "status" | "statuses", id, ..] if !user.eq_ignore_ascii_case("i") => {
            (Some((*user).to_string()), *id)
        }
        _ => {
            return Err(ExtractorError::InvalidUrl(
                url.to_string(),
                "Expected a Twitter/X status URL like https://x.com/<user>/status/<id>".to_string(),
            ));
        }
    };

    if tweet_id.is_empty() || !tweet_id.bytes().all(|b| b.is_ascii_digit()) {
        return Err(ExtractorError::InvalidUrl(
            url.to_string(),
            format!("Invalid numeric tweet ID '{tweet_id}'"),
        ));
    }

    let path_segment = match &username {
        Some(user) => format!("{user}/status/{tweet_id}"),
        None => format!("i/status/{tweet_id}"),
    };
    let canonical_url = format!("https://x.com/{path_segment}");

    Ok(TweetRef {
        tweet_id: tweet_id.to_string(),
        username,
        canonical_url,
        path_segment,
    })
}

/// Compute X Syndication API `token` matching:
/// `((Number(id) / 1e15) * Math.PI).toString(36).replace(/(0+|\.)/g, '')`
pub fn compute_syndication_token(tweet_id: &str) -> String {
    let Ok(id_num) = tweet_id.parse::<f64>() else {
        return "0".to_string();
    };
    let val = (id_num / 1e15) * std::f64::consts::PI;
    if !val.is_finite() || val <= 0.0 {
        return "1".to_string();
    }

    const DIGITS: &[u8; 36] = b"0123456789abcdefghijklmnopqrstuvwxyz";
    let mut int_part = val.trunc() as u64;
    let mut frac_part = val - (int_part as f64);

    let mut int_chars = Vec::new();
    if int_part == 0 {
        int_chars.push('0');
    } else {
        while int_part > 0 {
            let rem = (int_part % 36) as usize;
            int_chars.push(DIGITS[rem] as char);
            int_part /= 36;
        }
        int_chars.reverse();
    }

    let mut out = String::new();
    for ch in int_chars {
        if ch != '0' {
            out.push(ch);
        }
    }

    for _ in 0..12 {
        frac_part *= 36.0;
        let d = (frac_part.floor() as usize).min(35);
        frac_part -= d as f64;
        let ch = DIGITS[d] as char;
        if ch != '0' {
            out.push(ch);
        }
        if frac_part <= 1e-15 {
            break;
        }
    }

    if out.is_empty() {
        "1".to_string()
    } else {
        out
    }
}

pub fn is_excluded_x_media_url(raw_url: &str) -> bool {
    let lower = raw_url.to_ascii_lowercase();
    if !(lower.starts_with("http://") || lower.starts_with("https://")) {
        return true;
    }
    const EXCLUDED_PATTERNS: &[&str] = &[
        "/card_img/",
        "/profile_images/",
        "/ext_tw_video_thumb/",
        "/amplify_video_thumb/",
        "/tweet_video_thumb/",
        "abs.twimg.com/",
        "/emoji/",
        ".mp4",
        ".m3u8",
        ".svg",
        ".ico",
    ];
    EXCLUDED_PATTERNS.iter().any(|pat| lower.contains(pat))
}

pub fn finalize_photo_urls(urls: Vec<String>, max_images: usize) -> (Vec<String>, bool) {
    let mut seen = HashSet::new();
    let mut out = Vec::new();

    for raw in urls {
        if is_excluded_x_media_url(&raw) {
            continue;
        }
        let norm = downloader::normalize_x_photo_url(&raw, "orig");
        if seen.insert(norm.clone()) {
            out.push(norm);
        }
    }

    let limit = max_images.max(1);
    let truncated = out.len() > limit;
    if truncated {
        out.truncate(limit);
    }
    (out, truncated)
}

fn unwrap_graphql_tweet_result(mut node: &Value) -> Option<&Value> {
    for _ in 0..4 {
        let typename = node.get("__typename").and_then(Value::as_str).unwrap_or("");
        if typename == "TweetTombstone" || typename == "TweetUnavailable" {
            return None;
        }
        if typename == "TweetWithVisibilityResults" {
            if let Some(inner) = node.get("tweet") {
                node = inner;
                continue;
            }
        }
        break;
    }
    if node.is_object() {
        Some(node)
    } else {
        None
    }
}

fn extract_media_list_photos(media_arr: &[Value], out_urls: &mut Vec<String>, saw_video: &mut bool) {
    for item in media_arr {
        let ty = item.get("type").and_then(Value::as_str).unwrap_or("");
        if ty.eq_ignore_ascii_case("photo") || ty.eq_ignore_ascii_case("image") {
            let url = item
                .get("media_url_https")
                .or_else(|| item.get("media_url"))
                .or_else(|| item.get("url"))
                .and_then(Value::as_str);
            if let Some(u) = url {
                out_urls.push(u.to_string());
            }
        } else if ty.eq_ignore_ascii_case("video") || ty.eq_ignore_ascii_case("animated_gif") {
            *saw_video = true;
        }
    }
}

fn parse_graphql_payload(root: &Value) -> (Option<String>, Vec<String>, bool, bool) {
    let result_node = root
        .pointer("/data/tweetResult/result")
        .or_else(|| root.pointer("/data/tweet_result/result"));

    let Some(raw_result) = result_node else {
        return (None, Vec::new(), false, false);
    };

    if raw_result
        .get("__typename")
        .and_then(Value::as_str)
        .is_some_and(|t| t == "TweetTombstone" || t == "TweetUnavailable")
    {
        return (None, Vec::new(), true, false);
    }

    let Some(tweet) = unwrap_graphql_tweet_result(raw_result) else {
        return (None, Vec::new(), true, false);
    };

    let title = tweet
        .pointer("/legacy/full_text")
        .and_then(Value::as_str)
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    let mut urls = Vec::new();
    let mut saw_video = false;

    let media_opt = tweet
        .pointer("/legacy/extended_entities/media")
        .and_then(Value::as_array)
        .or_else(|| tweet.pointer("/legacy/entities/media").and_then(Value::as_array));

    if let Some(media) = media_opt {
        extract_media_list_photos(media, &mut urls, &mut saw_video);
    }

    // Quoted tweet fallback only if main tweet has 0 media items
    if urls.is_empty() && !saw_video {
        if let Some(quoted_raw) = tweet.pointer("/quoted_status_result/result") {
            if let Some(quoted) = unwrap_graphql_tweet_result(quoted_raw) {
                let q_media = quoted
                    .pointer("/legacy/extended_entities/media")
                    .and_then(Value::as_array)
                    .or_else(|| quoted.pointer("/legacy/entities/media").and_then(Value::as_array));
                if let Some(media) = q_media {
                    extract_media_list_photos(media, &mut urls, &mut saw_video);
                }
            }
        }
    }

    (title, urls, false, saw_video)
}

fn parse_syndication_payload(root: &Value) -> (Option<String>, Vec<String>, bool, bool) {
    let typename = root.get("__typename").and_then(Value::as_str).unwrap_or("");
    if typename == "TweetTombstone" || typename == "TweetUnavailable" {
        return (None, Vec::new(), true, false);
    }
    if root.as_object().is_some_and(|m| m.is_empty()) {
        return (None, Vec::new(), true, false);
    }

    let title = root
        .get("text")
        .and_then(Value::as_str)
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    let mut urls = Vec::new();
    let mut saw_video = false;

    if let Some(details) = root.get("mediaDetails").and_then(Value::as_array) {
        extract_media_list_photos(details, &mut urls, &mut saw_video);
    } else if let Some(photos) = root.get("photos").and_then(Value::as_array) {
        for p in photos {
            if let Some(u) = p.get("url").and_then(Value::as_str) {
                urls.push(u.to_string());
            }
        }
    }

    if urls.is_empty() && !saw_video {
        if let Some(quoted) = root.get("quoted_tweet") {
            if let Some(details) = quoted.get("mediaDetails").and_then(Value::as_array) {
                extract_media_list_photos(details, &mut urls, &mut saw_video);
            } else if let Some(photos) = quoted.get("photos").and_then(Value::as_array) {
                for p in photos {
                    if let Some(u) = p.get("url").and_then(Value::as_str) {
                        urls.push(u.to_string());
                    }
                }
            }
        }
    }

    (title, urls, false, saw_video)
}

fn parse_fxtwitter_payload(root: &Value) -> (Option<String>, Vec<String>, bool) {
    let Some(tweet) = root.get("tweet") else {
        return (None, Vec::new(), false);
    };

    let title = tweet
        .get("text")
        .and_then(Value::as_str)
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    let mut urls = Vec::new();
    let mut saw_video = false;

    if let Some(media) = tweet.get("media") {
        if let Some(photos) = media
            .get("photos")
            .and_then(Value::as_array)
            .filter(|p| !p.is_empty())
        {
            for p in photos {
                let ty = p.get("type").and_then(Value::as_str).unwrap_or("photo");
                if ty.eq_ignore_ascii_case("photo") {
                    if let Some(u) = p.get("url").and_then(Value::as_str) {
                        urls.push(u.to_string());
                    }
                }
            }
        } else if let Some(all) = media.get("all").and_then(Value::as_array) {
            for item in all {
                let ty = item.get("type").and_then(Value::as_str).unwrap_or("");
                if ty.eq_ignore_ascii_case("photo") {
                    if let Some(u) = item
                        .get("url")
                        .or_else(|| item.get("media_url_https"))
                        .or_else(|| item.get("media_url"))
                        .and_then(Value::as_str)
                    {
                        urls.push(u.to_string());
                    }
                } else if ty.eq_ignore_ascii_case("video")
                    || ty.eq_ignore_ascii_case("gif")
                    || ty.eq_ignore_ascii_case("animated_gif")
                {
                    saw_video = true;
                }
            }
        }

        if media
            .get("videos")
            .and_then(Value::as_array)
            .is_some_and(|v| !v.is_empty())
        {
            saw_video = true;
        }
    }

    if urls.is_empty() && !saw_video {
        if let Some(quote_photos) = tweet.pointer("/quote/media/photos").and_then(Value::as_array) {
            for p in quote_photos {
                if let Some(u) = p.get("url").and_then(Value::as_str) {
                    urls.push(u.to_string());
                }
            }
        }
    }

    (title, urls, saw_video)
}

fn parse_vxtwitter_payload(root: &Value) -> (Option<String>, Vec<String>, bool) {
    let title = root
        .get("text")
        .and_then(Value::as_str)
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    let mut urls = Vec::new();
    let mut saw_video = false;

    if let Some(ext) = root.get("media_extended").and_then(Value::as_array) {
        if !ext.is_empty() {
            extract_media_list_photos(ext, &mut urls, &mut saw_video);
        }
    }

    if urls.is_empty() && !saw_video {
        if let Some(media_urls) = root.get("mediaURLs").and_then(Value::as_array) {
            for item in media_urls {
                if let Some(u) = item.as_str() {
                    if !is_excluded_x_media_url(u) {
                        urls.push(u.to_string());
                    }
                }
            }
        }
    }

    if urls.is_empty() && !saw_video {
        let qrt = root.get("qrt").or_else(|| root.get("quote"));
        if let Some(q) = qrt {
            if let Some(ext) = q.get("media_extended").and_then(Value::as_array) {
                extract_media_list_photos(ext, &mut urls, &mut saw_video);
            } else if let Some(media_urls) = q.get("mediaURLs").and_then(Value::as_array) {
                for item in media_urls {
                    if let Some(u) = item.as_str() {
                        if !is_excluded_x_media_url(u) {
                            urls.push(u.to_string());
                        }
                    }
                }
            }
        }
    }

    (title, urls, saw_video)
}

fn record_status_failure(state: &mut ExtractAttemptState, status: StatusCode) {
    let code = status.as_u16();
    if matches!(code, 401 | 403) {
        if state.saw_auth_status.is_none() {
            state.saw_auth_status = Some(code);
        }
    } else if code == 429 {
        state.saw_rate_limit = true;
    } else if code == 404 {
        state.saw_not_found = true;
    }
}

fn is_reqwest_timeout(err: &reqwest::Error) -> bool {
    if err.is_timeout() {
        return true;
    }
    let msg = err.to_string().to_ascii_lowercase();
    msg.contains("timed out") || msg.contains("timeout")
}

fn is_cloudflare_challenge(status: StatusCode, headers: &HeaderMap, body: &str) -> bool {
    if status != StatusCode::FORBIDDEN && status != StatusCode::SERVICE_UNAVAILABLE {
        return false;
    }
    if headers.contains_key("cf-mitigated") {
        return true;
    }
    let server_is_cf = headers
        .get(SERVER)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|s| s.to_ascii_lowercase().contains("cloudflare"));
    let body_lower = body.to_ascii_lowercase();
    let has_cf_marker = body_lower.contains("just a moment")
        || body_lower.contains("cf-chl")
        || body_lower.contains("_cf_chl")
        || body_lower.contains("attention required! | cloudflare");
    has_cf_marker || (server_is_cf && body_lower.contains("<html"))
}

fn build_plan(
    tweet_ref: &TweetRef,
    provider: &str,
    title: Option<String>,
    raw_urls: Vec<String>,
    opts: &ExtractOptions,
    state: &mut ExtractAttemptState,
) -> Option<TwitterExtractPlan> {
    let (urls, truncated) = finalize_photo_urls(raw_urls, opts.max_images);
    if urls.is_empty() {
        return None;
    }
    if truncated {
        state.warnings.push(format!(
            "Truncated X/Twitter photo list to max_images ({})",
            opts.max_images.max(1)
        ));
    }
    let candidates = urls
        .into_iter()
        .map(|url| DownloadCandidate {
            url,
            referer: Some(tweet_ref.canonical_url.clone()),
            twitter_size_fallback: true,
            allow_small: false,
            fallback_urls: Vec::new(),
        })
        .collect();

    Some(TwitterExtractPlan {
        canonical_url: tweet_ref.canonical_url.clone(),
        provider: provider.to_string(),
        title,
        candidates,
        warnings: std::mem::take(&mut state.warnings),
    })
}

async fn query_graphql_tweet(
    client: &Client,
    api_base: &str,
    tweet_id: &str,
    auth: &ResolvedAuth,
    guest_token: Option<&str>,
    state: &mut ExtractAttemptState,
) -> Option<(Option<String>, Vec<String>)> {
    let base = api_base.trim_end_matches('/');
    let variables = serde_json::json!({
        "tweetId": tweet_id,
        "withCommunity": false,
        "includePromotedContent": false,
        "withVoice": false,
    })
    .to_string();

    for query_id in X_GRAPHQL_QUERY_IDS {
        let endpoint = format!("{base}/graphql/{query_id}/TweetResultByRestId");
        let Ok(mut url) = Url::parse(&endpoint) else {
            continue;
        };
        url.query_pairs_mut()
            .append_pair("variables", &variables)
            .append_pair("features", X_GRAPHQL_FEATURES)
            .append_pair("fieldToggles", X_GRAPHQL_FIELD_TOGGLES);

        let mut req = client.get(url);
        if let Some(gt) = guest_token {
            let authz = auth
                .authorization_header
                .clone()
                .unwrap_or_else(|| format!("Bearer {X_PUBLIC_BEARER}"));
            req = req
                .header(AUTHORIZATION, authz)
                .header("x-guest-token", gt)
                .header(USER_AGENT, &auth.user_agent);
        } else {
            req = auth.apply_x_api_headers(req, X_PUBLIC_BEARER);
        }

        let resp = match req.send().await {
            Ok(r) => r,
            Err(e) => {
                if is_reqwest_timeout(&e) {
                    state.saw_network_timeout = true;
                }
                state
                    .warnings
                    .push(format!("X GraphQL ({query_id}) request failed: {e}"));
                continue;
            }
        };

        let status = resp.status();
        if matches!(status.as_u16(), 404 | 422) {
            record_status_failure(state, status);
            continue;
        }
        if !status.is_success() {
            record_status_failure(state, status);
            state
                .warnings
                .push(format!("X GraphQL ({query_id}) returned HTTP {status}"));
            return None;
        }

        let json_val = match resp.json::<Value>().await {
            Ok(v) => v,
            Err(e) => {
                if is_reqwest_timeout(&e) {
                    state.saw_network_timeout = true;
                }
                state
                    .warnings
                    .push(format!("X GraphQL ({query_id}) returned invalid JSON"));
                return None;
            }
        };

        let (title, urls, is_tombstone, saw_video) = parse_graphql_payload(&json_val);
        if saw_video {
            state.saw_video_only = true;
        }
        if is_tombstone {
            state
                .warnings
                .push("X GraphQL returned TweetTombstone".to_string());
            return None;
        }
        if !urls.is_empty() {
            return Some((title, urls));
        }
        return None;
    }

    None
}

async fn try_guest_activate(
    client: &Client,
    api_base: &str,
    auth: &ResolvedAuth,
    state: &mut ExtractAttemptState,
) -> Option<String> {
    let trimmed = api_base.trim_end_matches('/');
    // Production `https://x.com/i/api/1.1/guest/activate.json` returns 403, whereas
    // `https://api.x.com/1.1/guest/activate.json` returns 200. Preserve custom mock bases verbatim!
    let guest_base = if trimmed.eq_ignore_ascii_case("https://x.com/i/api") {
        "https://api.x.com"
    } else {
        trimmed
    };
    let activate_url = format!("{guest_base}/1.1/guest/activate.json");
    let authz = auth
        .authorization_header
        .clone()
        .unwrap_or_else(|| format!("Bearer {X_PUBLIC_BEARER}"));

    let resp = match client
        .post(&activate_url)
        .header(AUTHORIZATION, authz)
        .header(USER_AGENT, &auth.user_agent)
        .send()
        .await
    {
        Ok(r) => r,
        Err(e) => {
            if is_reqwest_timeout(&e) {
                state.saw_network_timeout = true;
            }
            state
                .warnings
                .push(format!("X guest activate request failed: {e}"));
            return None;
        }
    };

    if !resp.status().is_success() {
        record_status_failure(state, resp.status());
        state.warnings.push(format!(
            "X guest activate returned HTTP {}",
            resp.status()
        ));
        return None;
    }

    let json_val = match resp.json::<Value>().await {
        Ok(v) => v,
        Err(e) => {
            if is_reqwest_timeout(&e) {
                state.saw_network_timeout = true;
            }
            return None;
        }
    };
    json_val
        .get("guest_token")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
}

pub async fn extract_twitter_plan(
    target_url: &Url,
    client: &Client,
    auth: &ResolvedAuth,
    opts: &ExtractOptions,
) -> Result<TwitterExtractPlan, ExtractorError> {
    let tweet_ref = parse_tweet_ref(target_url)?;
    let mut state = ExtractAttemptState::default();
    let endpoints = &opts.x_endpoints;

    // Path 1: Authenticated GraphQL (when auth_token + ct0 are present)
    if auth.has_x_auth() {
        if let Some((title, urls)) = query_graphql_tweet(
            client,
            &endpoints.api_base,
            &tweet_ref.tweet_id,
            auth,
            None,
            &mut state,
        )
        .await
        {
            if let Some(plan) = build_plan(
                &tweet_ref,
                "twitter_auth_graphql",
                title,
                urls,
                opts,
                &mut state,
            ) {
                return Ok(plan);
            }
        }
    }

    // Path 2, Tier 1: Syndication
    {
        let token = compute_syndication_token(&tweet_ref.tweet_id);
        let syn_base = endpoints.syndication_base.trim_end_matches('/');
        if let Ok(mut syn_url) = Url::parse(&format!("{syn_base}/tweet-result")) {
            syn_url
                .query_pairs_mut()
                .append_pair("id", &tweet_ref.tweet_id)
                .append_pair("lang", "en")
                .append_pair("token", &token);
            match client
                .get(syn_url)
                .header(USER_AGENT, &auth.user_agent)
                .send()
                .await
            {
                Ok(resp) => {
                    let status = resp.status();
                    if status.is_success() {
                        match resp.json::<Value>().await {
                            Ok(json_val) => {
                                let (title, urls, is_tombstone, saw_video) =
                                    parse_syndication_payload(&json_val);
                                if saw_video {
                                    state.saw_video_only = true;
                                }
                                if is_tombstone {
                                    state
                                        .warnings
                                        .push("Syndication returned TweetTombstone".to_string());
                                } else if let Some(plan) = build_plan(
                                    &tweet_ref,
                                    "twitter_syndication",
                                    title,
                                    urls,
                                    opts,
                                    &mut state,
                                ) {
                                    return Ok(plan);
                                }
                            }
                            Err(e) => {
                                if is_reqwest_timeout(&e) {
                                    state.saw_network_timeout = true;
                                }
                            }
                        }
                    } else {
                        record_status_failure(&mut state, status);
                    }
                }
                Err(e) => {
                    if is_reqwest_timeout(&e) {
                        state.saw_network_timeout = true;
                    }
                    state
                        .warnings
                        .push(format!("Syndication request failed: {e}"));
                }
            }
        }
    }

    // Path 2, Tier 2: Guest Token + GraphQL
    if !state.saw_video_only {
        if let Some(guest_token) =
            try_guest_activate(client, &endpoints.api_base, auth, &mut state).await
        {
            if let Some((title, urls)) = query_graphql_tweet(
                client,
                &endpoints.api_base,
                &tweet_ref.tweet_id,
                auth,
                Some(&guest_token),
                &mut state,
            )
            .await
            {
                if let Some(plan) = build_plan(
                    &tweet_ref,
                    "twitter_guest_graphql",
                    title,
                    urls,
                    opts,
                    &mut state,
                ) {
                    return Ok(plan);
                }
            }
        }
    }

    // Path 2, Tier 3: FxTwitter
    {
        let fx_base = endpoints.fxtwitter_base.trim_end_matches('/');
        let fx_url = format!("{fx_base}/{}", tweet_ref.path_segment);
        match client
            .get(&fx_url)
            .header(USER_AGENT, &auth.user_agent)
            .send()
            .await
        {
            Ok(resp) => {
                let status = resp.status();
                if status.is_success() {
                    match resp.json::<Value>().await {
                        Ok(json_val) => {
                            let (title, urls, saw_video) = parse_fxtwitter_payload(&json_val);
                            if saw_video {
                                state.saw_video_only = true;
                            }
                            if let Some(plan) = build_plan(
                                &tweet_ref,
                                "twitter_fxtwitter",
                                title,
                                urls,
                                opts,
                                &mut state,
                            ) {
                                return Ok(plan);
                            }
                        }
                        Err(e) => {
                            if is_reqwest_timeout(&e) {
                                state.saw_network_timeout = true;
                            }
                        }
                    }
                } else {
                    record_status_failure(&mut state, status);
                }
            }
            Err(e) => {
                if is_reqwest_timeout(&e) {
                    state.saw_network_timeout = true;
                }
                state.warnings.push(format!("FxTwitter request failed: {e}"));
            }
        }
    }

    // Path 2, Tier 4: VxTwitter
    {
        let vx_base = endpoints.vxtwitter_base.trim_end_matches('/');
        let vx_url = format!("{vx_base}/{}", tweet_ref.path_segment);
        match client
            .get(&vx_url)
            .header(USER_AGENT, &auth.user_agent)
            .send()
            .await
        {
            Ok(resp) => {
                let status = resp.status();
                if status == StatusCode::FORBIDDEN {
                    let headers = resp.headers().clone();
                    let body = match resp.text().await {
                        Ok(b) => b,
                        Err(e) => {
                            if is_reqwest_timeout(&e) {
                                state.saw_network_timeout = true;
                            }
                            String::new()
                        }
                    };
                    if is_cloudflare_challenge(status, &headers, &body) {
                        state.warnings.push(
                            "VxTwitter blocked by Cloudflare challenge (HTTP 403); skipping to HTML Meta"
                                .to_string(),
                        );
                    } else {
                        record_status_failure(&mut state, status);
                    }
                } else if status.is_success() {
                    match resp.json::<Value>().await {
                        Ok(json_val) => {
                            let (title, urls, saw_video) = parse_vxtwitter_payload(&json_val);
                            if saw_video {
                                state.saw_video_only = true;
                            }
                            if let Some(plan) = build_plan(
                                &tweet_ref,
                                "twitter_vxtwitter",
                                title,
                                urls,
                                opts,
                                &mut state,
                            ) {
                                return Ok(plan);
                            }
                        }
                        Err(e) => {
                            if is_reqwest_timeout(&e) {
                                state.saw_network_timeout = true;
                            }
                        }
                    }
                } else {
                    record_status_failure(&mut state, status);
                }
            }
            Err(e) => {
                if is_reqwest_timeout(&e) {
                    state.saw_network_timeout = true;
                }
                state.warnings.push(format!("VxTwitter request failed: {e}"));
            }
        }
    }

    // Path 2, Tier 5: HTML Meta
    {
        let web_base = endpoints.web_base.trim_end_matches('/');
        let is_prod_web = web_base.eq_ignore_ascii_case("https://x.com")
            || web_base.eq_ignore_ascii_case("https://twitter.com");
        let web_url = format!("{web_base}/{}", tweet_ref.path_segment);
        match client
            .get(&web_url)
            .header(USER_AGENT, &auth.user_agent)
            .send()
            .await
        {
            Ok(resp) => {
                let status = resp.status();
                if status.is_success() {
                    match resp.text().await {
                        Ok(html) => {
                            let doc = Html::parse_document(&html);
                            let mut urls = Vec::new();
                            if let Ok(sel) = Selector::parse(
                                r#"meta[property="og:image"], meta[property="og:image:url"], meta[name="twitter:image"], meta[name="twitter:image:src"]"#,
                            ) {
                                for el in doc.select(&sel) {
                                    if let Some(content) = el.value().attr("content") {
                                        let trimmed = content.trim();
                                        if is_excluded_x_media_url(trimmed) {
                                            continue;
                                        }
                                        if is_prod_web
                                            && !trimmed
                                                .to_ascii_lowercase()
                                                .contains("pbs.twimg.com/media/")
                                        {
                                            continue;
                                        }
                                        urls.push(trimmed.to_string());
                                    }
                                }
                            }

                            if let Some(plan) = build_plan(
                                &tweet_ref,
                                "twitter_html_meta",
                                None,
                                urls,
                                opts,
                                &mut state,
                            ) {
                                return Ok(plan);
                            }

                            let html_lower = html.to_ascii_lowercase();
                            if html_lower.contains("age-restricted adult content")
                                || html_lower.contains("log in to x")
                            {
                                if state.saw_auth_status.is_none() {
                                    state.saw_auth_status = Some(403);
                                }
                            }
                        }
                        Err(e) => {
                            if is_reqwest_timeout(&e) {
                                state.saw_network_timeout = true;
                            }
                        }
                    }
                } else {
                    record_status_failure(&mut state, status);
                }
            }
            Err(e) => {
                if is_reqwest_timeout(&e) {
                    state.saw_network_timeout = true;
                }
                state.warnings.push(format!("X HTML Meta request failed: {e}"));
            }
        }
    }

    if let Some(status) = state.saw_auth_status {
        if !state.saw_video_only {
            return Err(ExtractorError::AuthRequired {
                status,
                url: tweet_ref.canonical_url,
            });
        }
    }

    if state.saw_rate_limit {
        return Err(ExtractorError::HttpStatus {
            status: 429,
            url: tweet_ref.canonical_url,
            message: "X/Twitter rate limit exceeded (HTTP 429)".to_string(),
        });
    }

    if state.saw_video_only {
        return Err(ExtractorError::NoImagesFound(format!(
            "No photo media found at {} (tweet contains only video/GIF or link-card media)",
            tweet_ref.canonical_url
        )));
    }

    if state.saw_not_found {
        return Err(ExtractorError::HttpStatus {
            status: 404,
            url: tweet_ref.canonical_url,
            message: "Tweet not found or deleted".to_string(),
        });
    }

    if state.saw_network_timeout {
        return Err(ExtractorError::Network(format!(
            "Request timeout across X/Twitter fallback chain for {}",
            tweet_ref.canonical_url
        )));
    }

    Err(ExtractorError::NoImagesFound(tweet_ref.canonical_url))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognizes_all_twitter_and_mirror_hosts() {
        for host in [
            "x.com",
            "www.x.com",
            "mobile.x.com",
            "twitter.com",
            "www.twitter.com",
            "mobile.twitter.com",
            "m.twitter.com",
            "fxtwitter.com",
            "d.fxtwitter.com",
            "g.fxtwitter.com",
            "vxtwitter.com",
            "c.vxtwitter.com",
            "fixupx.com",
            "twittpr.com",
            "xcancel.com",
        ] {
            let u = Url::parse(&format!("https://{host}/user/status/12345")).unwrap();
            assert!(is_twitter_url(&u), "Expected {host} to be recognized");
        }
        assert!(!is_twitter_url(&Url::parse("https://example.com/user/status/12345").unwrap()));
        assert!(!is_twitter_url(&Url::parse("https://notx.com/user/status/12345").unwrap()));
    }

    #[test]
    fn canonicalizes_status_urls_stripping_photo_suffix_and_tracking_params() {
        let u1 = Url::parse(
            "https://x.com/MaMailmail90200/status/2122903489047408940?a=VZHwOFeiMx8wWvzwblk&s=20",
        )
        .unwrap();
        let r1 = parse_tweet_ref(&u1).unwrap();
        assert_eq!(r1.tweet_id, "2122903489047408940");
        assert_eq!(r1.username.as_deref(), Some("MaMailmail90200"));
        assert_eq!(
            r1.canonical_url,
            "https://x.com/MaMailmail90200/status/2122903489047408940"
        );

        let u2 = Url::parse("https://twitter.com/i/status/1004/photo/1?a=1&s=20").unwrap();
        let r2 = parse_tweet_ref(&u2).unwrap();
        assert_eq!(r2.tweet_id, "1004");
        assert_eq!(r2.username, None);
        assert_eq!(r2.canonical_url, "https://x.com/i/status/1004");

        let u3 = Url::parse("https://fxtwitter.com/i/web/status/999888/photo/2").unwrap();
        let r3 = parse_tweet_ref(&u3).unwrap();
        assert_eq!(r3.canonical_url, "https://x.com/i/status/999888");

        let bad = Url::parse("https://x.com/user/status/not_numeric").unwrap();
        assert!(matches!(parse_tweet_ref(&bad), Err(ExtractorError::InvalidUrl(_, _))));
    }

    #[test]
    fn syndication_token_and_media_filtering_work_and_preserve_20_order() {
        assert_eq!(
            compute_syndication_token("2122903489047408940"),
            "559aq7qracjzr1p"
        );

        let raw: Vec<String> = (0..20)
            .map(|i| format!("https://pbs.twimg.com/media/PAGE_{i:02}.jpg?format=jpg&name=small"))
            .collect();
        let mut with_noise = raw.clone();
        with_noise.push("https://pbs.twimg.com/profile_images/123/avatar_400x400.jpg".to_string());
        with_noise.push("https://pbs.twimg.com/card_img/456/card.png".to_string());
        with_noise.push("https://pbs.twimg.com/ext_tw_video_thumb/789/vid.jpg".to_string());

        let (finalized, truncated) = finalize_photo_urls(with_noise, 100);
        assert!(!truncated);
        assert_eq!(finalized.len(), 20);
        for (i, u) in finalized.iter().enumerate() {
            assert!(u.contains(&format!("PAGE_{i:02}.jpg")));
            assert!(u.contains("name=orig"));
            assert_eq!(u.matches("name=").count(), 1);
        }
    }

    #[test]
    fn graphql_visibility_wrapper_and_vxtwitter_image_type_parse_cleanly() {
        let gql = serde_json::json!({
            "data": {
                "tweetResult": {
                    "result": {
                        "__typename": "TweetWithVisibilityResults",
                        "tweet": {
                            "legacy": {
                                "full_text": "Visible tweet",
                                "extended_entities": {
                                    "media": [
                                        {"type": "video", "media_url_https": "https://pbs.twimg.com/ext_tw_video_thumb/1.jpg"},
                                        {"type": "photo", "media_url_https": "https://pbs.twimg.com/media/GOOD1.jpg"}
                                    ]
                                }
                            }
                        }
                    }
                }
            }
        });
        let (title, urls, tomb, saw_vid) = parse_graphql_payload(&gql);
        assert_eq!(title.as_deref(), Some("Visible tweet"));
        assert!(!tomb);
        assert!(saw_vid);
        assert_eq!(urls, vec!["https://pbs.twimg.com/media/GOOD1.jpg"]);

        let vx = serde_json::json!({
            "text": "Vx post",
            "media_extended": [
                {"type": "video", "url": "https://video.twimg.com/v.mp4"},
                {"type": "image", "url": "https://pbs.twimg.com/media/VX1.png"}
            ],
            "mediaURLs": ["https://pbs.twimg.com/media/VX1.png"]
        });
        let (_, vx_urls, vx_vid) = parse_vxtwitter_payload(&vx);
        assert!(vx_vid);
        assert_eq!(vx_urls, vec!["https://pbs.twimg.com/media/VX1.png"]);
    }

    #[test]
    fn fxtwitter_falls_back_to_all_when_photos_empty_and_excludes_tweet_video_thumb() {
        let fx = serde_json::json!({
            "tweet": {
                "text": "Fallback to all",
                "media": {
                    "photos": [],
                    "all": [
                        {"type": "video", "url": "https://video.twimg.com/v.mp4"},
                        {"type": "image", "url": "https://pbs.twimg.com/media/IGNORED_IMAGE_TYPE.jpg"},
                        {"type": "photo", "url": "https://pbs.twimg.com/media/FROM_ALL_1.jpg"},
                        {"type": "photo", "url": "https://pbs.twimg.com/media/FROM_ALL_2.png"}
                    ]
                }
            }
        });
        let (title, urls, saw_vid) = parse_fxtwitter_payload(&fx);
        assert_eq!(title.as_deref(), Some("Fallback to all"));
        assert!(saw_vid);
        assert_eq!(
            urls,
            vec![
                "https://pbs.twimg.com/media/FROM_ALL_1.jpg",
                "https://pbs.twimg.com/media/FROM_ALL_2.png",
            ]
        );

        assert!(is_excluded_x_media_url(
            "https://pbs.twimg.com/tweet_video_thumb/ABC123.jpg"
        ));

        let empty_headers = HeaderMap::new();
        assert!(is_cloudflare_challenge(
            StatusCode::FORBIDDEN,
            &empty_headers,
            "<html><title>Attention Required! | Cloudflare</title></html>"
        ));
        assert!(is_cloudflare_challenge(
            StatusCode::FORBIDDEN,
            &empty_headers,
            "<script>window._cf_chl_opt={};</script>"
        ));
        assert!(is_cloudflare_challenge(
            StatusCode::FORBIDDEN,
            &empty_headers,
            "<div id=\"cf-chl-widget\"></div>"
        ));
        assert!(!is_cloudflare_challenge(
            StatusCode::FORBIDDEN,
            &empty_headers,
            r#"{"error":"forbidden"}"#
        ));
    }
}
