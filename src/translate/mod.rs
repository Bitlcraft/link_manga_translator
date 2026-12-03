pub mod client;
pub mod llama_server;
pub mod prompt;

pub use client::LlamaCppClient;
pub use llama_server::{LlamaServerConfig, LlamaServerProcess};

use async_trait::async_trait;
use url::{Host, Url};

use crate::core::{
    error::{AppError, TranslateError},
    types::{DetectedLanguage, OcrBubble},
};

#[async_trait]
pub trait RussianTranslator: Send + Sync {
    async fn translate_page_bubbles(
        &self,
        bubbles: &[OcrBubble],
        source_lang: DetectedLanguage,
    ) -> Result<Vec<String>, AppError>;

    async fn translate_single(
        &self,
        text: &str,
        source_lang: DetectedLanguage,
    ) -> Result<String, AppError>;
}

/// Compile/runtime-enforced offline security invariant:
/// rejects any non-loopback host, non-HTTP(S) scheme, or embedded credentials.
pub fn validate_loopback_endpoint(raw_url: &str) -> Result<Url, TranslateError> {
    let parsed = Url::parse(raw_url)
        .map_err(|e| TranslateError::NonLoopbackEndpoint(format!("{raw_url} ({e})")))?;

    if !matches!(parsed.scheme(), "http" | "https") {
        return Err(TranslateError::NonLoopbackEndpoint(raw_url.to_string()));
    }

    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(TranslateError::NonLoopbackEndpoint(raw_url.to_string()));
    }

    let is_loopback = match parsed.host() {
        Some(Host::Domain(domain)) => domain.eq_ignore_ascii_case("localhost"),
        Some(Host::Ipv4(ipv4)) => ipv4.to_string() == "127.0.0.1" && ipv4.is_loopback(),
        Some(Host::Ipv6(ipv6)) => ipv6.is_loopback(),
        None => false,
    };

    if !is_loopback {
        return Err(TranslateError::NonLoopbackEndpoint(raw_url.to_string()));
    }

    Ok(parsed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_loopback_endpoint_accepts_loopback_hosts() {
        assert!(validate_loopback_endpoint("http://127.0.0.1:8080/v1/chat/completions").is_ok());
        assert!(validate_loopback_endpoint("http://localhost:11434/completion").is_ok());
        assert!(validate_loopback_endpoint("http://LOCALHOST:8080/v1").is_ok());
        assert!(validate_loopback_endpoint("http://[::1]:8080/health").is_ok());
        assert!(validate_loopback_endpoint("https://127.0.0.1:8443/v1").is_ok());
    }

    #[test]
    fn validate_loopback_endpoint_rejects_external_and_malformed_hosts() {
        for bad in [
            "",
            "https://api.openai.com/v1/chat/completions",
            "https://api.anthropic.com/v1/messages",
            "http://example.com:8080/v1",
            "http://0.0.0.0:8080/v1",
            "http://192.168.1.50:8080/v1",
            "http://127.0.0.2:8080/v1",
            "http://[::ffff:127.0.0.1]:8080/v1",
            "http://localhost.evil.com:8080/v1",
            "http://127.0.0.1@evil.com/v1",
            "ftp://127.0.0.1/model.gguf",
            "http://user@127.0.0.1:8080/v1",
            "not-a-url",
        ] {
            let err = validate_loopback_endpoint(bad).unwrap_err();
            assert!(
                matches!(err, TranslateError::NonLoopbackEndpoint(_)),
                "expected NonLoopbackEndpoint for {bad}, got {err:?}"
            );
        }
    }
}
