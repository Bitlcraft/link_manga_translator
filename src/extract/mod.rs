pub mod auth;
pub mod downloader;
pub mod filter;
pub mod generic;
pub mod pixiv;
pub mod twitter;

use std::sync::Arc;

use async_trait::async_trait;

use crate::core::{
    config::{AppConfig, XEndpointConfig},
    error::{AppError, ExtractorError},
    types::{AuthConfig, ExtractionResult},
};

use auth::ResolvedAuth;
use downloader::DownloadCandidate;
use generic::GenericExtractOutcome;

#[derive(Debug, Clone)]
pub struct ExtractOptions {
    pub x_endpoints: XEndpointConfig,
    pub max_images: usize,
    pub max_image_bytes: usize,
    pub timeout_secs: u64,
    pub concurrency: usize,
}

impl Default for ExtractOptions {
    fn default() -> Self {
        Self {
            x_endpoints: XEndpointConfig::default(),
            max_images: 100,
            max_image_bytes: 32 * 1024 * 1024,
            timeout_secs: 30,
            concurrency: 4,
        }
    }
}

impl ExtractOptions {
    pub fn from_env() -> Self {
        Self {
            x_endpoints: XEndpointConfig::from_env(),
            ..Self::default()
        }
    }

    pub fn from_app_config(cfg: &AppConfig) -> Self {
        Self {
            x_endpoints: cfg.x_endpoints.clone(),
            concurrency: cfg.max_concurrent_downloads.max(1),
            timeout_secs: cfg.request_timeout_secs.max(1),
            ..Self::default()
        }
    }
}

#[async_trait]
pub trait ImageExtractor: Send + Sync {
    async fn extract(
        &self,
        url: &str,
        auth: &AuthConfig,
        opts: &ExtractOptions,
    ) -> Result<ExtractionResult, AppError>;
}

#[derive(Debug, Default)]
pub struct DefaultImageExtractor;

pub async fn extract_images(
    url: &str,
    auth: &AuthConfig,
    opts: &ExtractOptions,
) -> Result<ExtractionResult, AppError> {
    DefaultImageExtractor.extract(url, auth, opts).await
}

#[async_trait]
impl ImageExtractor for DefaultImageExtractor {
    async fn extract(
        &self,
        url: &str,
        auth: &AuthConfig,
        opts: &ExtractOptions,
    ) -> Result<ExtractionResult, AppError> {
        let parsed = url::Url::parse(url.trim())
            .map_err(|e| ExtractorError::InvalidUrl(url.to_string(), e.to_string()))?;
        if !matches!(parsed.scheme(), "http" | "https") {
            return Err(ExtractorError::UnsupportedScheme(parsed.scheme().to_string()).into());
        }

        let resolved_auth = Arc::new(ResolvedAuth::from_config(auth, &parsed));
        let client = auth::build_http_client(&resolved_auth, opts.timeout_secs)?;

        if twitter::is_twitter_url(&parsed) {
            let plan = twitter::extract_twitter_plan(&parsed, &client, &resolved_auth, opts).await?;
            let mut warnings = resolved_auth.warnings.clone();
            warnings.extend(plan.warnings);

            let images = downloader::download_all(
                &client,
                resolved_auth,
                &plan.candidates,
                &plan.canonical_url,
                opts,
                &mut warnings,
            )
            .await?;

            return Ok(ExtractionResult {
                canonical_url: plan.canonical_url,
                provider: plan.provider,
                title: plan.title,
                images,
                warnings,
            });
        }

        if pixiv::is_pixiv_url(&parsed) {
            let plan = pixiv::extract_pixiv_plan(&parsed, &client, &resolved_auth, opts).await?;
            let mut warnings = resolved_auth.warnings.clone();
            warnings.extend(plan.warnings);

            let images = downloader::download_all(
                &client,
                resolved_auth,
                &plan.candidates,
                &plan.canonical_url,
                opts,
                &mut warnings,
            )
            .await?;

            return Ok(ExtractionResult {
                canonical_url: plan.canonical_url,
                provider: plan.provider,
                title: plan.title,
                images,
                warnings,
            });
        }

        match generic::extract_generic(&parsed, &client, &resolved_auth, opts).await? {
            GenericExtractOutcome::DirectImage(img) => Ok(ExtractionResult {
                canonical_url: img.source_url.clone(),
                provider: "direct_image".to_string(),
                title: None,
                images: vec![img],
                warnings: resolved_auth.warnings.clone(),
            }),
            GenericExtractOutcome::CandidateUrls {
                canonical_url,
                provider,
                title,
                urls,
                warnings: gen_warnings,
            } => {
                let mut warnings = resolved_auth.warnings.clone();
                warnings.extend(gen_warnings);

                let candidates: Vec<DownloadCandidate> = urls
                    .into_iter()
                    .map(|u| DownloadCandidate::new(u, Some(canonical_url.clone()), false))
                    .collect();

                let images = downloader::download_all(
                    &client,
                    resolved_auth,
                    &candidates,
                    &canonical_url,
                    opts,
                    &mut warnings,
                )
                .await?;

                Ok(ExtractionResult {
                    canonical_url,
                    provider,
                    title,
                    images,
                    warnings,
                })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn extract_options_from_app_config_maps_settings() {
        let mut cfg = AppConfig::from_base_dir(PathBuf::from(r"C:\tmp\lmt"));
        cfg.max_concurrent_downloads = 6;
        cfg.request_timeout_secs = 45;
        cfg.x_endpoints.fxtwitter_base = "http://127.0.0.1:9999/fx".to_string();

        let opts = ExtractOptions::from_app_config(&cfg);
        assert_eq!(opts.concurrency, 6);
        assert_eq!(opts.timeout_secs, 45);
        assert_eq!(opts.x_endpoints.fxtwitter_base, "http://127.0.0.1:9999/fx");
    }

    #[tokio::test]
    async fn rejects_invalid_url_and_unsupported_scheme() {
        let extractor = DefaultImageExtractor;
        let opts = ExtractOptions::default();
        let auth = AuthConfig::default();

        let bad = extractor.extract("not a valid url", &auth, &opts).await;
        assert!(matches!(bad, Err(AppError::Extract(ExtractorError::InvalidUrl(_, _)))));

        let ftp = extractor.extract("ftp://example.com/comic.png", &auth, &opts).await;
        assert!(matches!(
            ftp,
            Err(AppError::Extract(ExtractorError::UnsupportedScheme(s))) if s == "ftp"
        ));
    }
}
