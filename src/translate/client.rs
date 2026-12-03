use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use serde_json::Value;

use crate::core::{
    config::{AppConfig, TargetLanguage},
    error::{AppError, TranslateError},
    types::{DetectedLanguage, OcrBubble},
};
use crate::translate::{
    RussianTranslator,
    llama_server::{LlamaServerConfig, LlamaServerProcess},
    prompt::{
        DEFAULT_MAX_BATCH_BUBBLES, DEFAULT_MAX_BATCH_CHARS, build_single_prompt_for_target,
        clean_single_response, contains_cjk_or_hangul, contains_cyrillic, is_translatable_text,
        normalize_non_translatable, parse_batch_response, plan_page_batches_for_target,
        try_extract_partial_batch,
    },
    validate_loopback_endpoint,
};

#[derive(Clone)]
pub struct LlamaCppClient {
    endpoint_base: String,
    http: reqwest::Client,
    max_retries: usize,
    target_language: TargetLanguage,
    _server: Option<Arc<LlamaServerProcess>>,
}

impl LlamaCppClient {
    pub fn new(endpoint_base: impl Into<String>, timeout_secs: u64) -> Result<Self, TranslateError> {
        let raw = endpoint_base.into();
        let trimmed = raw.trim().trim_end_matches('/').to_string();
        validate_loopback_endpoint(&trimmed)?;

        let http = reqwest::Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(timeout_secs.max(120)))
            .build()
            .map_err(|e| {
                TranslateError::RequestFailed(format!("Failed to construct HTTP client: {e}"))
            })?;

        Ok(Self {
            endpoint_base: trimmed,
            http,
            max_retries: 1,
            target_language: TargetLanguage::Russian,
            _server: None,
        })
    }

    pub fn with_target_language(mut self, target: TargetLanguage) -> Self {
        self.target_language = target;
        self
    }

    pub fn from_server(
        server: LlamaServerProcess,
        timeout_secs: u64,
    ) -> Result<Self, TranslateError> {
        let base_url = server.base_url().to_string();
        let mut client = Self::new(base_url, timeout_secs)?;
        client._server = Some(Arc::new(server));
        Ok(client)
    }

    pub async fn from_app_config(config: &AppConfig) -> Result<Self, AppError> {
        let server_cfg = LlamaServerConfig::from_runtime(config)?;
        let server = LlamaServerProcess::start(server_cfg).await?;
        Ok(Self::from_server(server, config.request_timeout_secs)?
            .with_target_language(config.target_language))
    }

    pub fn endpoint_base(&self) -> &str {
        &self.endpoint_base
    }

    async fn post_chat_completion(
        &self,
        system: &str,
        user: &str,
        max_tokens: u32,
    ) -> Result<String, TranslateError> {
        let chat_url = format!("{}/v1/chat/completions", self.endpoint_base);
        validate_loopback_endpoint(&chat_url)?;

        let payload = serde_json::json!({
            "messages": [
                { "role": "system", "content": system },
                { "role": "user", "content": user }
            ],
            "temperature": 0.1,
            "max_tokens": max_tokens,
            "stream": false
        });

        let mut last_err: Option<TranslateError> = None;
        for attempt in 0..=self.max_retries {
            validate_loopback_endpoint(&chat_url)?;
            let send_res = self.http.post(&chat_url).json(&payload).send().await;

            match send_res {
                Ok(resp) => {
                    let status = resp.status();
                    if status.as_u16() == 503 {
                        last_err = Some(TranslateError::ServerUnavailable(
                            "llama-server returned HTTP 503 (loading or busy)".to_string(),
                        ));
                    } else if !status.is_success() {
                        let body_text = resp.text().await.unwrap_or_default();
                        last_err = Some(TranslateError::RequestFailed(format!(
                            "HTTP {status} from {chat_url}: {body_text}"
                        )));
                        if !status.is_server_error() {
                            break;
                        }
                    } else {
                        let json_val: Value = resp.json().await.map_err(|e| {
                            TranslateError::MalformedOutput(format!(
                                "Failed to decode JSON response from {chat_url}: {e}"
                            ))
                        })?;
                        return extract_completion_content(&json_val);
                    }
                }
                Err(err) => {
                    last_err = Some(TranslateError::RequestFailed(format!(
                        "Loopback request to {chat_url} failed: {err}"
                    )));
                }
            }

            if attempt < self.max_retries {
                tokio::time::sleep(Duration::from_millis(150)).await;
            }
        }

        Err(last_err.unwrap_or_else(|| {
            TranslateError::RequestFailed("Unknown llama-server request error".to_string())
        }))
    }
}

fn extract_completion_content(val: &Value) -> Result<String, TranslateError> {
    if let Some(content) = val
        .get("choices")
        .and_then(|c| c.get(0))
        .and_then(|c0| c0.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(|s| s.as_str())
    {
        return Ok(content.to_string());
    }

    if let Some(text) = val
        .get("choices")
        .and_then(|c| c.get(0))
        .and_then(|c0| c0.get("text"))
        .and_then(|s| s.as_str())
    {
        return Ok(text.to_string());
    }

    if let Some(content) = val.get("content").and_then(|s| s.as_str()) {
        return Ok(content.to_string());
    }

    Err(TranslateError::MalformedOutput(format!(
        "Missing choices[0].message.content in response: {val}"
    )))
}

fn needs_single_fallback(
    source_text: &str,
    candidate: &str,
    lang: &DetectedLanguage,
    target: TargetLanguage,
) -> bool {
    let cand_trimmed = candidate.trim();
    if cand_trimmed.is_empty() {
        return true;
    }
    if target == TargetLanguage::Russian && *lang == DetectedLanguage::Russian {
        return false;
    }
    if target == TargetLanguage::English && *lang == DetectedLanguage::English {
        return false;
    }
    // If the model left Japanese/Korean/Chinese script untranslated, retry single.
    if contains_cjk_or_hangul(cand_trimmed) {
        if target.uses_cyrillic() {
            if !contains_cyrillic(cand_trimmed) {
                return true;
            }
        } else {
            return true;
        }
    }
    // If the model literally echoed a non-empty alphabetic source unchanged, retry single.
    let src_trimmed = source_text.trim();
    if src_trimmed.chars().any(|c| c.is_alphabetic())
        && cand_trimmed.eq_ignore_ascii_case(src_trimmed)
    {
        if target.uses_cyrillic() {
            if !contains_cyrillic(cand_trimmed) {
                return true;
            }
        } else if lang.code() != target.code() {
            return true;
        }
    }
    false
}

#[async_trait]
impl RussianTranslator for LlamaCppClient {
    async fn translate_page_bubbles(
        &self,
        bubbles: &[OcrBubble],
        source_lang: DetectedLanguage,
    ) -> Result<Vec<String>, AppError> {
        if bubbles.is_empty() {
            return Ok(Vec::new());
        }

        let plan = plan_page_batches_for_target(
            bubbles,
            &source_lang,
            self.target_language,
            DEFAULT_MAX_BATCH_BUBBLES,
            DEFAULT_MAX_BATCH_CHARS,
        );
        let mut outputs = vec![String::new(); bubbles.len()];

        for (idx, passthrough) in plan.passthroughs {
            outputs[idx] = passthrough;
        }

        if plan.chunks.is_empty() {
            return Ok(outputs);
        }

        for chunk in plan.chunks {
            let max_tokens = ((chunk.active_indices.len() * 128) as u32).clamp(256, 2048);

            let slot_results: Vec<Option<String>> = match self
                .post_chat_completion(&chunk.system_prompt, &chunk.user_prompt, max_tokens)
                .await
            {
                Ok(raw) => match parse_batch_response(&raw, chunk.active_indices.len()) {
                    Ok(parsed) => parsed.into_iter().map(Some).collect(),
                    Err(parse_err) => {
                        tracing::warn!(
                            "Batch translation parse failed ({parse_err}); attempting partial recovery + single fallback"
                        );
                        try_extract_partial_batch(&raw, chunk.active_indices.len())
                    }
                },
                Err(err @ TranslateError::NonLoopbackEndpoint(_))
                | Err(err @ TranslateError::ServerUnavailable(_)) => return Err(err.into()),
                Err(batch_err) => {
                    tracing::warn!(
                        "Batch completion failed ({batch_err}); falling back to single-bubble calls"
                    );
                    vec![None; chunk.active_indices.len()]
                }
            };

            for (local_idx, &orig_idx) in chunk.active_indices.iter().enumerate() {
                let bubble = &bubbles[orig_idx];
                let item_lang = if bubble.detected_language != DetectedLanguage::Auto {
                    bubble.detected_language.clone()
                } else {
                    source_lang.clone()
                };

                let candidate = slot_results.get(local_idx).and_then(|opt| opt.as_deref());
                let resolved = match candidate {
                    Some(text)
                        if !needs_single_fallback(
                            &bubble.raw_text,
                            text,
                            &item_lang,
                            self.target_language,
                        ) =>
                    {
                        text.trim().to_string()
                    }
                    _ => self.translate_single(&bubble.raw_text, item_lang).await?,
                };
                outputs[orig_idx] = resolved;
            }
        }

        Ok(outputs)
    }

    async fn translate_single(
        &self,
        text: &str,
        source_lang: DetectedLanguage,
    ) -> Result<String, AppError> {
        if !is_translatable_text(text) {
            return Ok(normalize_non_translatable(text));
        }

        let (sys, usr) = build_single_prompt_for_target(text, &source_lang, self.target_language);
        let raw = self.post_chat_completion(&sys, &usr, 256).await?;
        let cleaned = clean_single_response(&raw, text);
        if cleaned.is_empty() {
            return Err(TranslateError::MalformedOutput(
                "Single-bubble translation returned empty output".to_string(),
            )
            .into());
        }
        Ok(cleaned)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::types::BoundingBox;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, Request, Respond, ResponseTemplate};

    fn bubble(id: usize, raw_text: &str, lang: DetectedLanguage) -> OcrBubble {
        OcrBubble {
            id,
            bbox: BoundingBox {
                x: 0.0,
                y: 0.0,
                width: 120.0,
                height: 80.0,
            },
            is_vertical: false,
            raw_text: raw_text.to_string(),
            detected_language: lang,
            confidence: 0.9,
            line_boxes: Vec::new(),
        }
    }

    #[test]
    fn constructor_rejects_non_loopback_hosts() {
        for bad in [
            "https://api.openai.com/v1",
            "https://example.invalid/v1",
            "http://0.0.0.0:8080",
            "http://192.168.1.25:8080",
            "http://127.0.0.1@evil.invalid:8080",
        ] {
            let err = LlamaCppClient::new(bad, 30).err().unwrap();
            assert!(matches!(err, TranslateError::NonLoopbackEndpoint(_)));
        }
    }

    #[tokio::test]
    async fn empty_and_punctuation_only_pages_make_zero_http_calls() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(200))
            .expect(0)
            .mount(&server)
            .await;

        let client = LlamaCppClient::new(server.uri(), 30).unwrap();
        let empty_res = client
            .translate_page_bubbles(&[], DetectedLanguage::Japanese)
            .await
            .unwrap();
        assert!(empty_res.is_empty());

        let punct_only = vec![
            bubble(0, "！？", DetectedLanguage::Japanese),
            bubble(1, "   ", DetectedLanguage::Japanese),
        ];
        let punct_res = client
            .translate_page_bubbles(&punct_only, DetectedLanguage::Japanese)
            .await
            .unwrap();
        assert_eq!(punct_res, vec!["!?".to_string(), String::new()]);
    }

    struct PartialFallbackResponder;

    impl Respond for PartialFallbackResponder {
        fn respond(&self, req: &Request) -> ResponseTemplate {
            let body: Value = serde_json::from_slice(&req.body).unwrap();
            let user_msg = body["messages"][1]["content"].as_str().unwrap_or("");
            if user_msg.contains("respond ONLY with JSON") {
                // Deliberately omit id 1 and leave id 2 untranslated Japanese
                ResponseTemplate::new(200).set_body_json(serde_json::json!({
                    "choices": [{
                        "message": {
                            "content": r#"{"translations":[{"id":0,"ru":"Сюда!"},{"id":2,"ru":"待って"}]}"#
                        }
                    }]
                }))
            } else if user_msg.contains("お待たせ") {
                ResponseTemplate::new(200).set_body_json(serde_json::json!({
                    "choices": [{"message": {"content": "Извини за ожидание!"}}]
                }))
            } else {
                ResponseTemplate::new(200).set_body_json(serde_json::json!({
                    "choices": [{"message": {"content": "Подожди!"}}]
                }))
            }
        }
    }

    #[tokio::test]
    async fn partial_batch_failure_and_untranslated_item_trigger_single_fallback() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(PartialFallbackResponder)
            .expect(3) // 1 batch + 2 single fallbacks (id 0 is kept from partial!)
            .mount(&server)
            .await;

        let client = LlamaCppClient::new(server.uri(), 30).unwrap();
        let bubbles = vec![
            bubble(0, "こっち！", DetectedLanguage::Japanese),
            bubble(1, "！？", DetectedLanguage::Japanese),
            bubble(2, "お待たせ！", DetectedLanguage::Japanese),
            bubble(3, "待って！", DetectedLanguage::Japanese),
        ];

        let out = client
            .translate_page_bubbles(&bubbles, DetectedLanguage::Japanese)
            .await
            .unwrap();
        assert_eq!(
            out,
            vec![
                "Сюда!".to_string(),
                "!?".to_string(),
                "Извини за ожидание!".to_string(),
                "Подожди!".to_string(),
            ]
        );
    }
}
