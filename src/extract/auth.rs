use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use cookie_store::{CookieStore, RawCookie};
use reqwest::header::{AUTHORIZATION, COOKIE, HeaderValue, REFERER};
use reqwest::{Client, RequestBuilder, redirect};
use reqwest_cookie_store::CookieStoreMutex;
use url::Url;

use crate::core::error::ExtractorError;
use crate::core::types::AuthConfig;

pub const DEFAULT_USER_AGENT: &str = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NetscapeCookie {
    pub domain: String,
    pub include_subdomains: bool,
    pub path: String,
    pub secure: bool,
    pub expires: i64,
    pub name: String,
    pub value: String,
    pub http_only: bool,
}

fn non_empty_trimmed(opt: &Option<String>) -> Option<String> {
    opt.as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
}

fn current_unix_timestamp() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

pub fn load_netscape_cookies_file(path: &Path) -> Result<String, ExtractorError> {
    std::fs::read_to_string(path).map_err(|e| {
        ExtractorError::InvalidCookies(format!("Failed to read cookies file '{}': {e}", path.display()))
    })
}

/// Parse Netscape `cookies.txt` content.
///
/// - Strips optional UTF-8 BOM.
/// - Preserves `#HttpOnly_` entries with `http_only = true`.
/// - Skips blank lines, comment lines, malformed lines (`!= 7` tab-separated fields, empty domain/name,
///   non-integer expiry), negative expirations (`expires < 0`), and expired cookies (`expires > 0 && expires <= now_unix`),
///   recording warnings instead of failing the entire batch.
/// - Preserves `expires == 0` as session cookies (`expires: 0`).
pub fn parse_netscape_cookies_txt(raw: &str, now_unix: i64) -> (Vec<NetscapeCookie>, Vec<String>) {
    let cleaned = raw.strip_prefix('\u{feff}').unwrap_or(raw);
    let mut cookies = Vec::new();
    let mut warnings = Vec::new();

    for (idx, raw_line) in cleaned.lines().enumerate() {
        let line_no = idx + 1;
        let line = raw_line.trim_end_matches('\r');
        if line.trim().is_empty() {
            continue;
        }

        let (http_only, body) = if let Some(rest) = line.strip_prefix("#HttpOnly_") {
            (true, rest)
        } else if line.trim_start().starts_with('#') {
            continue;
        } else {
            (false, line)
        };

        let cols: Vec<&str> = body.split('\t').collect();
        if cols.len() != 7 {
            warnings.push(format!(
                "Line {line_no} in cookies.txt skipped: expected 7 tab-separated columns, found {}",
                cols.len()
            ));
            continue;
        }

        let domain = cols[0].trim();
        let include_subdomains = cols[1].trim().eq_ignore_ascii_case("TRUE");
        let raw_path = cols[2].trim();
        let path = if raw_path.is_empty() || !raw_path.starts_with('/') {
            "/".to_string()
        } else {
            raw_path.to_string()
        };
        let secure = cols[3].trim().eq_ignore_ascii_case("TRUE");
        let expires_str = cols[4].trim();
        let name = cols[5].trim();
        let value = cols[6];

        if domain.is_empty() || name.is_empty() {
            warnings.push(format!(
                "Line {line_no} in cookies.txt skipped: empty domain or cookie name"
            ));
            continue;
        }

        let expires = match expires_str.parse::<i64>() {
            Ok(v) => v,
            Err(_) => {
                warnings.push(format!(
                    "Line {line_no} in cookies.txt skipped: invalid expiration timestamp '{expires_str}'"
                ));
                continue;
            }
        };

        if expires < 0 {
            warnings.push(format!(
                "Line {line_no} in cookies.txt skipped: invalid negative expiration ({expires}) for cookie '{name}' for '{domain}'"
            ));
            continue;
        }

        if expires > 0 && expires <= now_unix {
            warnings.push(format!(
                "Line {line_no} in cookies.txt skipped: expired cookie '{name}' for '{domain}'"
            ));
            continue;
        }

        cookies.push(NetscapeCookie {
            domain: domain.to_string(),
            include_subdomains,
            path,
            secure,
            expires,
            name: name.to_string(),
            value: value.to_string(),
            http_only,
        });
    }

    (cookies, warnings)
}

/// Parse a raw `Cookie` header string into `(name, value)` pairs.
///
/// - Strips optional case-insensitive `"Cookie:"` prefix.
/// - Splits on `;` and parses each `name=value` using `split_once('=')` so `=` inside values
///   (e.g. `c=3=4`) is preserved verbatim.
pub fn parse_raw_cookie_header(raw: &str) -> Vec<(String, String)> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }

    let without_prefix = if trimmed
        .as_bytes()
        .get(..7)
        .is_some_and(|p| p.eq_ignore_ascii_case(b"cookie:"))
    {
        trimmed[7..].trim()
    } else {
        trimmed
    };

    let mut pairs = Vec::new();
    for segment in without_prefix.split(';') {
        let seg = segment.trim();
        if seg.is_empty() {
            continue;
        }
        if let Some((k, v)) = seg.split_once('=') {
            let key = k.trim();
            let val = v.trim();
            if !key.is_empty() {
                pairs.push((key.to_string(), val.to_string()));
            }
        }
    }
    pairs
}

fn is_x_cookie_domain(domain: &str) -> bool {
    let d = domain.trim().trim_start_matches('.').to_ascii_lowercase();
    d == "x.com"
        || d == "twitter.com"
        || d.ends_with(".x.com")
        || d.ends_with(".twitter.com")
}

fn format_host_for_url(host: &str) -> String {
    if host.contains(':') && !host.starts_with('[') {
        format!("[{host}]")
    } else {
        host.to_string()
    }
}

#[derive(Debug)]
pub struct ResolvedAuth {
    pub cookie_jar: Arc<CookieStoreMutex>,
    pub x_auth_token: Option<String>,
    pub x_ct0: Option<String>,
    pub authorization_header: Option<String>,
    pub user_agent: String,
    pub referer_override: Option<String>,
    pub target_host: Option<String>,
    pub target_raw_ct0: Option<String>,
    pub extra_x_cookies: Vec<(String, String)>,
    pub warnings: Vec<String>,
}

impl ResolvedAuth {
    pub fn from_config(auth: &AuthConfig, target_url: &Url) -> Self {
        Self::from_config_at(auth, target_url, current_unix_timestamp())
    }

    pub fn from_config_at(auth: &AuthConfig, target_url: &Url, now_unix: i64) -> Self {
        let mut store = CookieStore::default();
        let mut warnings = Vec::new();

        let mut netscape_x_auth_token: Option<String> = None;
        let mut netscape_x_ct0: Option<String> = None;
        let mut extra_x_cookies: Vec<(String, String)> = Vec::new();

        if let Some(ref raw_netscape) = auth.netscape_cookies_txt {
            if !raw_netscape.trim().is_empty() {
                let (parsed_cookies, mut parse_warnings) =
                    parse_netscape_cookies_txt(raw_netscape, now_unix);
                warnings.append(&mut parse_warnings);

                for c in parsed_cookies {
                    let host_clean = c.domain.trim_start_matches('.').to_ascii_lowercase();
                    let host_for_url = format_host_for_url(&host_clean);
                    let scheme = if c.secure { "https" } else { "http" };
                    let origin_str = format!("{scheme}://{host_for_url}{}", c.path);
                    let fallback_origin_str = format!("{scheme}://{host_for_url}/");
                    let origin_url = Url::parse(&origin_str)
                        .or_else(|_| Url::parse(&fallback_origin_str));

                    if let Ok(origin) = origin_url {
                        let mut builder = RawCookie::build((c.name.clone(), c.value.clone()))
                            .path(c.path.clone())
                            .secure(c.secure)
                            .http_only(c.http_only);

                        if c.include_subdomains || c.domain.starts_with('.') {
                            builder = builder.domain(host_clean.clone());
                        }

                        // CRITICAL: cookie_store 0.21.1 treats CookieExpiration::from(0u64) as expired!
                        // Only set .expires(...) when expires > 0; leave unset for session cookies (0).
                        if c.expires > 0 {
                            if let Ok(dt) = cookie::time::OffsetDateTime::from_unix_timestamp(c.expires) {
                                builder = builder.expires(dt);
                            }
                        }

                        let raw_cookie = builder.build();
                        if let Err(err) = store.insert_raw(&raw_cookie, &origin) {
                            warnings.push(format!(
                                "Skipped cookie '{}' for '{}': {err}",
                                c.name, c.domain
                            ));
                        }
                    } else {
                        warnings.push(format!(
                            "Skipped cookie '{}' with invalid domain '{}'",
                            c.name, c.domain
                        ));
                    }

                    if is_x_cookie_domain(&c.domain) {
                        if c.name == "auth_token" && !c.value.is_empty() {
                            netscape_x_auth_token = Some(c.value.clone());
                        } else if c.name == "ct0" && !c.value.is_empty() {
                            netscape_x_ct0 = Some(c.value.clone());
                        } else if !c.value.is_empty() {
                            extra_x_cookies.push((c.name, c.value));
                        }
                    }
                }
            }
        }

        let mut raw_x_auth_token: Option<String> = None;
        let mut raw_x_ct0: Option<String> = None;
        let mut target_raw_ct0: Option<String> = None;

        if let Some(ref raw_header) = auth.raw_cookie_header {
            let pairs = parse_raw_cookie_header(raw_header);
            if !pairs.is_empty() {
                if let Some(host) = target_url.host_str() {
                    let host_for_url = format_host_for_url(&host.to_ascii_lowercase());
                    let origin_str = format!("{}://{}/", target_url.scheme(), host_for_url);
                    if let Ok(origin_url) = Url::parse(&origin_str) {
                        for (name, value) in &pairs {
                            let raw_cookie = RawCookie::build((name.clone(), value.clone()))
                                .path("/")
                                .build();
                            if let Err(err) = store.insert_raw(&raw_cookie, &origin_url) {
                                warnings.push(format!(
                                    "Skipped raw cookie '{name}' for '{host}': {err}"
                                ));
                            }
                        }
                    }
                }

                for (name, value) in pairs {
                    if name == "auth_token" && !value.is_empty() {
                        raw_x_auth_token = Some(value);
                    } else if name == "ct0" && !value.is_empty() {
                        target_raw_ct0 = Some(value.clone());
                        raw_x_ct0 = Some(value);
                    }
                }
            }
        }

        let x_auth_token = non_empty_trimmed(&auth.x_auth_token)
            .or(netscape_x_auth_token)
            .or(raw_x_auth_token);
        let x_ct0 = non_empty_trimmed(&auth.x_ct0)
            .or(netscape_x_ct0)
            .or(raw_x_ct0);

        Self {
            cookie_jar: Arc::new(CookieStoreMutex::new(store)),
            x_auth_token,
            x_ct0,
            authorization_header: non_empty_trimmed(&auth.authorization_header),
            user_agent: non_empty_trimmed(&auth.user_agent)
                .unwrap_or_else(|| DEFAULT_USER_AGENT.to_string()),
            referer_override: non_empty_trimmed(&auth.referer_override),
            target_host: target_url.host_str().map(|h| h.to_ascii_lowercase()),
            target_raw_ct0,
            extra_x_cookies,
            warnings,
        }
    }

    pub fn has_x_auth(&self) -> bool {
        self.x_auth_token.is_some() && self.x_ct0.is_some()
    }

    pub fn is_same_host(&self, url: &Url) -> bool {
        match (&self.target_host, url.host_str()) {
            (Some(a), Some(b)) => a.eq_ignore_ascii_case(b),
            _ => false,
        }
    }

    pub fn effective_referer<'a>(&'a self, default_referer: Option<&'a str>) -> Option<&'a str> {
        self.referer_override.as_deref().or(default_referer)
    }

    pub fn apply_common_headers(
        &self,
        mut req: RequestBuilder,
        default_referer: Option<&str>,
        request_url: &Url,
    ) -> RequestBuilder {
        if self.is_same_host(request_url) {
            if let Some(ref authz) = self.authorization_header {
                if let Ok(val) = HeaderValue::from_str(authz) {
                    req = req.header(AUTHORIZATION, val);
                }
            }
            if let Some(ref ct0) = self.target_raw_ct0 {
                if let Ok(val) = HeaderValue::from_str(ct0) {
                    req = req.header("x-csrf-token", val);
                }
            }
        }

        if let Some(referer) = self.effective_referer(default_referer) {
            if let Ok(val) = HeaderValue::from_str(referer) {
                req = req.header(REFERER, val);
            }
        }

        req
    }

    pub fn apply_x_api_headers(&self, mut req: RequestBuilder, default_bearer: &str) -> RequestBuilder {
        let authz_value = self
            .authorization_header
            .clone()
            .unwrap_or_else(|| format!("Bearer {default_bearer}"));
        if let Ok(val) = HeaderValue::from_str(&authz_value) {
            req = req.header(AUTHORIZATION, val);
        }

        let referer = self.referer_override.as_deref().unwrap_or("https://x.com/");
        if let Ok(val) = HeaderValue::from_str(referer) {
            req = req.header(REFERER, val);
        }

        if let (Some(auth_token), Some(ct0)) = (&self.x_auth_token, &self.x_ct0) {
            let mut cookie_parts = vec![
                format!("auth_token={auth_token}"),
                format!("ct0={ct0}"),
            ];
            for (k, v) in &self.extra_x_cookies {
                if k != "auth_token" && k != "ct0" {
                    cookie_parts.push(format!("{k}={v}"));
                }
            }
            let cookie_header = cookie_parts.join("; ");
            if let Ok(val) = HeaderValue::from_str(&cookie_header) {
                req = req.header(COOKIE, val);
            }
            if let Ok(val) = HeaderValue::from_str(ct0) {
                req = req.header("x-csrf-token", val);
            }
            req = req
                .header("x-twitter-auth-type", "OAuth2Session")
                .header("x-twitter-active-user", "yes");
        }

        req
    }
}

pub fn build_http_client(resolved: &ResolvedAuth, timeout_secs: u64) -> Result<Client, ExtractorError> {
    let total_secs = timeout_secs.max(1);
    let connect_secs = total_secs.clamp(1, 10);

    Client::builder()
        .cookie_provider(Arc::clone(&resolved.cookie_jar))
        .user_agent(&resolved.user_agent)
        .connect_timeout(Duration::from_secs(connect_secs))
        .timeout(Duration::from_secs(total_secs))
        .redirect(redirect::Policy::limited(10))
        .build()
        .map_err(|e| ExtractorError::Network(format!("Failed to build HTTP client: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn netscape_parser_handles_httponly_session_expired_and_malformed_lines() {
        let now = 1_700_000_000i64;
        let txt = "\u{feff}# Netscape HTTP Cookie File\n\
            \n\
            bad_three_col\tFALSE\t/\n\
            127.0.0.1\tFALSE\t/\tFALSE\tnot_an_int\tbad_exp\tval\n\
            127.0.0.1\tFALSE\t/\tFALSE\t1000\texpired_tok\told\n\
            127.0.0.1\tFALSE\t/\tFALSE\t0\tsession_tok\tsess_val\n\
            #HttpOnly_127.0.0.1\tFALSE\t/\tFALSE\t1924905600\thttponly_tok\tsecret_123\n\
            .x.com\tTRUE\t/\tTRUE\t1924905600\tauth_token\ttok123\n\
            .x.com\tTRUE\t/\tTRUE\t1924905600\tct0\tcsrf456\n";

        let (cookies, warnings) = parse_netscape_cookies_txt(txt, now);
        assert_eq!(cookies.len(), 4);
        assert_eq!(warnings.len(), 3);

        assert_eq!(cookies[0].name, "session_tok");
        assert_eq!(cookies[0].expires, 0);
        assert!(!cookies[0].http_only);

        assert_eq!(cookies[1].name, "httponly_tok");
        assert!(cookies[1].http_only);
        assert_eq!(cookies[1].value, "secret_123");

        assert_eq!(cookies[2].name, "auth_token");
        assert!(cookies[2].secure);
        assert!(cookies[2].include_subdomains);
    }

    #[test]
    fn raw_cookie_header_strips_prefix_and_preserves_equals_in_value() {
        let pairs = parse_raw_cookie_header("Cookie:  a=1;b=2 ; c=3=4 ");
        assert_eq!(
            pairs,
            vec![
                ("a".to_string(), "1".to_string()),
                ("b".to_string(), "2".to_string()),
                ("c".to_string(), "3=4".to_string()),
            ]
        );

        let pairs_lower = parse_raw_cookie_header("cookie: session=valid_tok; theme=dark");
        assert_eq!(
            pairs_lower,
            vec![
                ("session".to_string(), "valid_tok".to_string()),
                ("theme".to_string(), "dark".to_string()),
            ]
        );

        assert!(parse_raw_cookie_header("   ").is_empty());
    }

    #[test]
    fn resolved_auth_isolates_domains_paths_and_extracts_secure_x_tokens() {
        let now = 1_700_000_000i64;
        let netscape = "\
            #HttpOnly_127.0.0.1\tFALSE\t/manga\tFALSE\t1924905600\thttponly_tok\tsecret_123\n\
            127.0.0.1\tFALSE\t/restricted\tFALSE\t1924905600\tsecret_path\tno_leak\n\
            other.example\tFALSE\t/\tFALSE\t1924905600\tforeign_tok\tno_leak\n\
            127.0.0.1\tFALSE\t/\tFALSE\t0\tsess_tok\tsess_ok\n\
            .x.com\tTRUE\t/\tTRUE\t1924905600\tauth_token\tx_tok_val\n\
            .x.com\tTRUE\t/\tTRUE\t1924905600\tct0\tx_ct0_val\n";

        let auth_cfg = AuthConfig {
            netscape_cookies_txt: Some(netscape.to_string()),
            ..Default::default()
        };
        let target = Url::parse("http://127.0.0.1:8080/manga/ch12").unwrap();
        let resolved = ResolvedAuth::from_config_at(&auth_cfg, &target, now);

        assert_eq!(resolved.x_auth_token.as_deref(), Some("x_tok_val"));
        assert_eq!(resolved.x_ct0.as_deref(), Some("x_ct0_val"));

        let jar = resolved.cookie_jar.lock().unwrap();

        let manga_vals: Vec<(String, String)> = jar
            .get_request_values(&Url::parse("http://127.0.0.1:8080/manga/ch12").unwrap())
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        assert!(manga_vals.contains(&("httponly_tok".to_string(), "secret_123".to_string())));
        assert!(manga_vals.contains(&("sess_tok".to_string(), "sess_ok".to_string())));
        assert!(!manga_vals.iter().any(|(k, _)| k == "auth_token" || k == "foreign_tok" || k == "secret_path"));

        let public_vals: Vec<(String, String)> = jar
            .get_request_values(&Url::parse("http://127.0.0.1:8080/public").unwrap())
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        assert!(public_vals.contains(&("sess_tok".to_string(), "sess_ok".to_string())));
        assert!(!public_vals.iter().any(|(k, _)| k == "httponly_tok" || k == "secret_path" || k == "foreign_tok" || k == "auth_token"));
    }

    #[test]
    fn raw_cookie_header_scoped_to_target_host_and_extracts_x_tokens() {
        let auth_cfg = AuthConfig {
            raw_cookie_header: Some("auth_token=raw_tok; ct0=raw_ct0; extra=1=2".to_string()),
            ..Default::default()
        };
        let target = Url::parse("http://127.0.0.1:9000/auth/x_csrf").unwrap();
        let resolved = ResolvedAuth::from_config(&auth_cfg, &target);

        assert_eq!(resolved.x_auth_token.as_deref(), Some("raw_tok"));
        assert_eq!(resolved.x_ct0.as_deref(), Some("raw_ct0"));
        assert_eq!(resolved.target_raw_ct0.as_deref(), Some("raw_ct0"));

        let jar = resolved.cookie_jar.lock().unwrap();
        let target_vals: Vec<(&str, &str)> = jar.get_request_values(&target).collect();
        assert_eq!(target_vals.len(), 3);

        let external = Url::parse("https://cdn.other.example/img.png").unwrap();
        assert_eq!(jar.get_request_values(&external).count(), 0);
    }

    #[test]
    fn raw_cookie_header_handles_non_ascii_utf8_without_panic() {
        assert_eq!(
            parse_raw_cookie_header("🍪🍪a=1"),
            vec![("🍪🍪a".to_string(), "1".to_string())]
        );
        assert_eq!(
            parse_raw_cookie_header("名前=値;x=1"),
            vec![
                ("名前".to_string(), "値".to_string()),
                ("x".to_string(), "1".to_string()),
            ]
        );
        assert_eq!(
            parse_raw_cookie_header("Cookie: 🍪=値; y=2"),
            vec![
                ("🍪".to_string(), "値".to_string()),
                ("y".to_string(), "2".to_string()),
            ]
        );
    }

    #[test]
    fn netscape_parser_skips_negative_expires_while_keeping_zero_session() {
        let now = 1_700_000_000i64;
        let txt = "\
            127.0.0.1\tFALSE\t/\tFALSE\t-1\tneg_one\tbad\n\
            127.0.0.1\tFALSE\t/\tFALSE\t-999\tneg_many\tbad\n\
            127.0.0.1\tFALSE\t/\tFALSE\t0\tsess_ok\tgood\n";

        let (cookies, warnings) = parse_netscape_cookies_txt(txt, now);
        assert_eq!(cookies.len(), 1);
        assert_eq!(cookies[0].name, "sess_ok");
        assert_eq!(cookies[0].expires, 0);
        assert_eq!(warnings.len(), 2);
        assert!(warnings.iter().all(|w| w.contains("negative expiration")));
    }
}
