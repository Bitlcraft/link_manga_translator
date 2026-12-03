pub mod events;

pub use events::{
    CancellationToken, HeadlessRunResult, PipelineEvent, PipelineEventSink, PipelinePage,
};

use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use async_trait::async_trait;
use image::{ImageFormat, ImageReader};
use serde::Serialize;

use crate::core::{
    config::AppConfig,
    error::{AppError, ExtractorError, RenderError},
    types::{
        AuthConfig, BoundingBox, DetectedLanguage, ExtractedImage, OcrBubble, OcrPageResult,
        ReadingDirection, TranslatedBubble, TranslatedPage,
    },
};
use crate::extract::{DefaultImageExtractor, ExtractOptions, ImageExtractor};
use crate::ocr::{DefaultOcrPipeline, OcrPipeline};
use crate::translate::{
    LlamaCppClient, LlamaServerConfig, LlamaServerProcess, RussianTranslator,
    prompt::{is_translatable_text, normalize_non_translatable},
};

pub fn resolve_llama_server_config(config: &AppConfig) -> Result<LlamaServerConfig, AppError> {
    if let Some(ref custom_gguf) = config.selected_gguf_path {
        if custom_gguf.is_file()
            && std::fs::metadata(custom_gguf)
                .map(|m| m.len() > 0)
                .unwrap_or(false)
        {
            let inv = crate::runtime::RuntimeManager::new(config.clone()).inspect();
            let server_exe = inv.llama_server_exe.ok_or_else(|| {
                crate::core::error::RuntimeError::MissingAsset {
                    name: "llama-server.exe".to_string(),
                    expected_path: config
                        .runtime_dir
                        .join("llama")
                        .join("llama-server.exe")
                        .display()
                        .to_string(),
                }
            })?;
            let dll_search_dirs = crate::runtime::collect_llama_dll_search_dirs(&server_exe, config);
            let gpu_layers = if !config.prefer_gpu {
                0
            } else if config.llama_gpu_layers < 0 {
                99
            } else {
                config.llama_gpu_layers
            };
            return Ok(LlamaServerConfig {
                server_exe,
                model_path: custom_gguf.clone(),
                dll_search_dirs,
                host: "127.0.0.1".to_string(),
                port: config.llama_port,
                ctx_size: config.llama_ctx_size.max(2048),
                gpu_layers,
                threads: None,
                startup_timeout: std::time::Duration::from_secs(
                    config.request_timeout_secs.max(120),
                ),
            });
        }
    }

    LlamaServerConfig::from_runtime(config)
}

pub struct LazyLlamaTranslator {
    config: AppConfig,
    cancel: CancellationToken,
    client: tokio::sync::Mutex<Option<Arc<LlamaCppClient>>>,
}

impl LazyLlamaTranslator {
    pub fn new(config: AppConfig, cancel: CancellationToken) -> Self {
        Self {
            config,
            cancel,
            client: tokio::sync::Mutex::new(None),
        }
    }

    async fn get_or_start(&self) -> Result<Arc<LlamaCppClient>, AppError> {
        if self.cancel.is_cancelled() {
            return Err(AppError::Cancelled);
        }

        let mut guard = self.client.lock().await;
        if let Some(ref existing) = *guard {
            return Ok(Arc::clone(existing));
        }

        if self.cancel.is_cancelled() {
            return Err(AppError::Cancelled);
        }

        let server_cfg = resolve_llama_server_config(&self.config)?;

        let server = tokio::select! {
            biased;
            _ = self.cancel.cancelled() => return Err(AppError::Cancelled),
            res = LlamaServerProcess::start(server_cfg) => res?,
        };

        let client = Arc::new(
            LlamaCppClient::from_server(server, self.config.request_timeout_secs)?
                .with_target_language(self.config.target_language),
        );
        *guard = Some(Arc::clone(&client));
        Ok(client)
    }
}

#[async_trait]
impl RussianTranslator for LazyLlamaTranslator {
    async fn translate_page_bubbles(
        &self,
        bubbles: &[OcrBubble],
        source_lang: DetectedLanguage,
    ) -> Result<Vec<String>, AppError> {
        if self.cancel.is_cancelled() {
            return Err(AppError::Cancelled);
        }
        if bubbles.is_empty() {
            return Ok(Vec::new());
        }
        if !bubbles.iter().any(|b| is_translatable_text(&b.raw_text)) {
            return Ok(bubbles
                .iter()
                .map(|b| normalize_non_translatable(&b.raw_text))
                .collect());
        }

        let client = self.get_or_start().await?;
        tokio::select! {
            biased;
            _ = self.cancel.cancelled() => Err(AppError::Cancelled),
            res = client.translate_page_bubbles(bubbles, source_lang) => res,
        }
    }

    async fn translate_single(
        &self,
        text: &str,
        source_lang: DetectedLanguage,
    ) -> Result<String, AppError> {
        if self.cancel.is_cancelled() {
            return Err(AppError::Cancelled);
        }
        if !is_translatable_text(text) {
            return Ok(normalize_non_translatable(text));
        }

        let client = self.get_or_start().await?;
        tokio::select! {
            biased;
            _ = self.cancel.cancelled() => Err(AppError::Cancelled),
            res = client.translate_single(text, source_lang) => res,
        }
    }
}

pub fn build_translator_for_run(
    config: &AppConfig,
    cancel: &CancellationToken,
) -> Result<Arc<dyn RussianTranslator>, AppError> {
    if let Ok(raw_url) = std::env::var("LMT_LLAMA_SERVER_URL") {
        let trimmed = raw_url.trim();
        if !trimmed.is_empty() {
            let client = LlamaCppClient::new(trimmed.to_string(), config.request_timeout_secs)?;
            return Ok(Arc::new(client));
        }
    }
    Ok(Arc::new(LazyLlamaTranslator::new(
        config.clone(),
        cancel.clone(),
    )))
}

pub async fn shutdown_translator(translator: Arc<dyn RussianTranslator>) {
    let _ = tokio::task::spawn_blocking(move || {
        drop(translator);
    })
    .await;
}

pub struct TranslationPipeline {
    pub extractor: Arc<dyn ImageExtractor>,
    pub ocr: Arc<dyn OcrPipeline>,
    pub translator: Arc<dyn RussianTranslator>,
}

impl TranslationPipeline {
    pub async fn run_url(
        &self,
        url: &str,
        auth: &AuthConfig,
        opts: &ExtractOptions,
        lang_hint: DetectedLanguage,
        cancel: &CancellationToken,
        sink: &PipelineEventSink,
    ) -> Result<HeadlessRunResult, AppError> {
        if cancel.is_cancelled() {
            sink.emit(PipelineEvent::Cancelled);
            return Err(AppError::Cancelled);
        }

        sink.emit(PipelineEvent::StageStarted(
            "Extracting images".to_string(),
        ));
        let extraction = tokio::select! {
            biased;
            _ = cancel.cancelled() => {
                sink.emit(PipelineEvent::Cancelled);
                return Err(AppError::Cancelled);
            }
            res = self.extractor.extract(url, auth, opts) => match res {
                Ok(ex) => ex,
                Err(err) => {
                    sink.emit(PipelineEvent::Failed(err.to_string()));
                    return Err(err);
                }
            },
        };

        for warning in &extraction.warnings {
            sink.emit(PipelineEvent::Warning(warning.clone()));
        }

        if extraction.images.is_empty() {
            let err: AppError = ExtractorError::NoImagesFound(url.to_string()).into();
            sink.emit(PipelineEvent::Failed(err.to_string()));
            return Err(err);
        }

        process_images_pipeline(
            Arc::clone(&self.ocr),
            Arc::clone(&self.translator),
            extraction.canonical_url,
            extraction.provider,
            extraction.title,
            extraction.warnings,
            extraction.images,
            lang_hint,
            cancel,
            sink,
        )
        .await
    }

    pub async fn run_local_images(
        &self,
        image_paths: &[PathBuf],
        lang_hint: DetectedLanguage,
        cancel: &CancellationToken,
        sink: &PipelineEventSink,
    ) -> Result<HeadlessRunResult, AppError> {
        let images = load_local_images_from_paths(image_paths, cancel, sink).await?;
        process_images_pipeline(
            Arc::clone(&self.ocr),
            Arc::clone(&self.translator),
            "local-images".to_string(),
            "local".to_string(),
            None,
            Vec::new(),
            images,
            lang_hint,
            cancel,
            sink,
        )
        .await
    }
}

pub async fn run_url_from_config(
    config: &AppConfig,
    url: &str,
    auth: &AuthConfig,
    lang_hint: DetectedLanguage,
    cancel: &CancellationToken,
    sink: &PipelineEventSink,
) -> Result<HeadlessRunResult, AppError> {
    if cancel.is_cancelled() {
        sink.emit(PipelineEvent::Cancelled);
        return Err(AppError::Cancelled);
    }

    sink.emit(PipelineEvent::StageStarted(
        "Extracting images".to_string(),
    ));
    let extractor = DefaultImageExtractor;
    let opts = ExtractOptions::from_app_config(config);

    let extraction = tokio::select! {
        biased;
        _ = cancel.cancelled() => {
            sink.emit(PipelineEvent::Cancelled);
            return Err(AppError::Cancelled);
        }
        res = extractor.extract(url, auth, &opts) => match res {
            Ok(ex) => ex,
            Err(err) => {
                sink.emit(PipelineEvent::Failed(err.to_string()));
                return Err(err);
            }
        },
    };

    for warning in &extraction.warnings {
        sink.emit(PipelineEvent::Warning(warning.clone()));
    }

    if extraction.images.is_empty() {
        let err: AppError = ExtractorError::NoImagesFound(url.to_string()).into();
        sink.emit(PipelineEvent::Failed(err.to_string()));
        return Err(err);
    }

    // Initialize OCR and translator ONLY after extraction yields >= 1 image.
    let ocr: Arc<dyn OcrPipeline> = Arc::new(DefaultOcrPipeline::lazy(config.clone()));
    let translator = match build_translator_for_run(config, cancel) {
        Ok(t) => t,
        Err(err) => {
            sink.emit(PipelineEvent::Failed(err.to_string()));
            return Err(err);
        }
    };

    let result = process_images_pipeline(
        ocr,
        Arc::clone(&translator),
        extraction.canonical_url,
        extraction.provider,
        extraction.title,
        extraction.warnings,
        extraction.images,
        lang_hint,
        cancel,
        sink,
    )
    .await;

    shutdown_translator(translator).await;
    result
}

pub async fn run_local_images_from_config(
    config: &AppConfig,
    image_paths: &[PathBuf],
    lang_hint: DetectedLanguage,
    cancel: &CancellationToken,
    sink: &PipelineEventSink,
) -> Result<HeadlessRunResult, AppError> {
    if cancel.is_cancelled() {
        sink.emit(PipelineEvent::Cancelled);
        return Err(AppError::Cancelled);
    }

    // Strictly offline: never construct DefaultImageExtractor or any external HTTP client.
    let images = load_local_images_from_paths(image_paths, cancel, sink).await?;
    let ocr: Arc<dyn OcrPipeline> = Arc::new(DefaultOcrPipeline::lazy(config.clone()));
    let translator = match build_translator_for_run(config, cancel) {
        Ok(t) => t,
        Err(err) => {
            sink.emit(PipelineEvent::Failed(err.to_string()));
            return Err(err);
        }
    };

    let result = process_images_pipeline(
        ocr,
        Arc::clone(&translator),
        "local-images".to_string(),
        "local".to_string(),
        None,
        Vec::new(),
        images,
        lang_hint,
        cancel,
        sink,
    )
    .await;

    shutdown_translator(translator).await;
    result
}

pub fn expand_local_image_paths(paths: &[PathBuf]) -> Result<Vec<PathBuf>, AppError> {
    if paths.is_empty() {
        return Err(AppError::Config(
            "No local image paths provided".to_string(),
        ));
    }

    let mut expanded = Vec::new();
    for path in paths {
        if path.is_dir() {
            let mut dir_images = Vec::new();
            let entries = std::fs::read_dir(path)?;
            for entry_res in entries {
                let entry = entry_res?;
                let child = entry.path();
                if child.is_file() && is_supported_image_extension(&child) {
                    dir_images.push(child);
                }
            }
            dir_images.sort();
            if dir_images.is_empty() {
                return Err(AppError::Config(format!(
                    "Directory '{}' contains no supported image files",
                    path.display()
                )));
            }
            expanded.extend(dir_images);
        } else if path.is_file() {
            expanded.push(path.clone());
        } else {
            return Err(AppError::Config(format!(
                "Local image path does not exist or is not a file/directory: '{}'",
                path.display()
            )));
        }
    }

    Ok(expanded)
}

fn is_supported_image_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|ext| {
            matches!(
                ext.to_ascii_lowercase().as_str(),
                "png" | "jpg" | "jpeg" | "webp" | "bmp" | "gif" | "tif" | "tiff"
            )
        })
        .unwrap_or(false)
}

fn infer_mime_type(bytes: &[u8], path: Option<&Path>) -> String {
    if let Ok(fmt) = image::guess_format(bytes) {
        return match fmt {
            ImageFormat::Png => "image/png",
            ImageFormat::Jpeg => "image/jpeg",
            ImageFormat::WebP => "image/webp",
            ImageFormat::Gif => "image/gif",
            ImageFormat::Bmp => "image/bmp",
            ImageFormat::Tiff => "image/tiff",
            _ => "application/octet-stream",
        }
        .to_string();
    }
    if let Some(ext) = path
        .and_then(|p| p.extension())
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
    {
        match ext.as_str() {
            "png" => return "image/png".to_string(),
            "jpg" | "jpeg" => return "image/jpeg".to_string(),
            "webp" => return "image/webp".to_string(),
            "gif" => return "image/gif".to_string(),
            "bmp" => return "image/bmp".to_string(),
            "tif" | "tiff" => return "image/tiff".to_string(),
            _ => {}
        }
    }
    "application/octet-stream".to_string()
}

fn inspect_image_dimensions(bytes: &[u8], path_hint: Option<&Path>) -> Result<(u32, u32), AppError> {
    let reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| {
            RenderError::Image(format!(
                "Failed to probe image format{}: {e}",
                path_hint
                    .map(|p| format!(" for '{}'", p.display()))
                    .unwrap_or_default()
            ))
        })?;
    let (w, h) = reader.into_dimensions().map_err(|e| {
        RenderError::Image(format!(
            "Failed to decode image dimensions{}: {e}",
            path_hint
                .map(|p| format!(" for '{}'", p.display()))
                .unwrap_or_default()
        ))
    })?;
    if w == 0 || h == 0 {
        return Err(RenderError::Image("Image has zero width or height".to_string()).into());
    }
    Ok((w, h))
}

async fn load_local_images_from_paths(
    image_paths: &[PathBuf],
    cancel: &CancellationToken,
    sink: &PipelineEventSink,
) -> Result<Vec<ExtractedImage>, AppError> {
    if cancel.is_cancelled() {
        sink.emit(PipelineEvent::Cancelled);
        return Err(AppError::Cancelled);
    }

    let resolved_paths = match expand_local_image_paths(image_paths) {
        Ok(p) => p,
        Err(err) => {
            sink.emit(PipelineEvent::Failed(err.to_string()));
            return Err(err);
        }
    };

    sink.emit(PipelineEvent::StageStarted(
        "Loading local images".to_string(),
    ));

    let mut images = Vec::with_capacity(resolved_paths.len());
    for (idx, path) in resolved_paths.iter().enumerate() {
        if cancel.is_cancelled() {
            sink.emit(PipelineEvent::Cancelled);
            return Err(AppError::Cancelled);
        }

        let bytes = match tokio::fs::read(path).await {
            Ok(b) => b,
            Err(err) => {
                let app_err: AppError = err.into();
                sink.emit(PipelineEvent::Failed(app_err.to_string()));
                return Err(app_err);
            }
        };

        let (width, height) = match inspect_image_dimensions(&bytes, Some(path)) {
            Ok(dims) => dims,
            Err(err) => {
                sink.emit(PipelineEvent::Failed(err.to_string()));
                return Err(err);
            }
        };
        let mime_type = infer_mime_type(&bytes, Some(path));

        images.push(ExtractedImage {
            index: idx,
            source_url: path.to_string_lossy().into_owned(),
            bytes,
            mime_type,
            width,
            height,
        });
    }

    Ok(images)
}

#[allow(clippy::too_many_arguments)]
async fn process_images_pipeline(
    ocr: Arc<dyn OcrPipeline>,
    translator: Arc<dyn RussianTranslator>,
    canonical_url: String,
    provider: String,
    title: Option<String>,
    warnings: Vec<String>,
    images: Vec<ExtractedImage>,
    lang_hint: DetectedLanguage,
    cancel: &CancellationToken,
    sink: &PipelineEventSink,
) -> Result<HeadlessRunResult, AppError> {
    let total = images.len();
    let mut ocr_pages = Vec::with_capacity(total);

    sink.emit(PipelineEvent::StageStarted(
        "Running OCR & translation".to_string(),
    ));

    // Phase 1: Run OCR across all pages while ORT models are resident, then release
    // OCR GPU/VRAM sessions before starting llama-server so both do not compete for VRAM.
    for (idx, mut img) in images.into_iter().enumerate() {
        if cancel.is_cancelled() {
            ocr.release_resources();
            sink.emit(PipelineEvent::Cancelled);
            return Err(AppError::Cancelled);
        }

        sink.emit(PipelineEvent::PageProgress {
            current: idx + 1,
            total,
            message: format!("Processing OCR page {}/{total}", idx + 1),
        });

        let ocr_clone = Arc::clone(&ocr);
        let bytes_for_ocr = img.bytes.clone();
        let hint_for_ocr = lang_hint.clone();
        let ocr_join = tokio::task::spawn_blocking(move || {
            ocr_clone.process_page(idx, &bytes_for_ocr, hint_for_ocr)
        })
        .await;

        let ocr_res = match ocr_join {
            Ok(Ok(res)) => res,
            Ok(Err(err)) => {
                ocr.release_resources();
                sink.emit(PipelineEvent::Failed(err.to_string()));
                return Err(err);
            }
            Err(join_err) => {
                ocr.release_resources();
                let err = AppError::Config(format!("OCR task panicked: {join_err}"));
                sink.emit(PipelineEvent::Failed(err.to_string()));
                return Err(err);
            }
        };

        if cancel.is_cancelled() {
            ocr.release_resources();
            sink.emit(PipelineEvent::Cancelled);
            return Err(AppError::Cancelled);
        }

        if img.width == 0 || img.height == 0 {
            if let Ok((w, h)) = inspect_image_dimensions(&img.bytes, None) {
                img.width = w;
                img.height = h;
            } else {
                img.width = ocr_res.mask_width;
                img.height = ocr_res.mask_height;
            }
        }
        if img.mime_type.is_empty() || img.mime_type == "image/unknown" {
            img.mime_type = infer_mime_type(&img.bytes, None);
        }

        ocr_pages.push((idx, img, ocr_res));
    }

    ocr.release_resources();
    drop(ocr);

    // Phase 2: Translate and render all pages now that OCR VRAM sessions have been released.
    let mut pages = Vec::with_capacity(total);
    for (idx, img, ocr_res) in ocr_pages {
        if cancel.is_cancelled() {
            sink.emit(PipelineEvent::Cancelled);
            return Err(AppError::Cancelled);
        }

        sink.emit(PipelineEvent::PageProgress {
            current: idx + 1,
            total,
            message: format!("Processing page {}/{total}", idx + 1),
        });

        let translations = if ocr_res.bubbles.is_empty() {
            Vec::new()
        } else {
            tokio::select! {
                biased;
                _ = cancel.cancelled() => {
                    sink.emit(PipelineEvent::Cancelled);
                    return Err(AppError::Cancelled);
                }
                res = translator.translate_page_bubbles(&ocr_res.bubbles, ocr_res.dominant_language.clone()) => {
                    match res {
                        Ok(tr) => tr,
                        Err(err) => {
                            if matches!(err, AppError::Cancelled) {
                                sink.emit(PipelineEvent::Cancelled);
                            } else {
                                sink.emit(PipelineEvent::Failed(err.to_string()));
                            }
                            return Err(err);
                        }
                    }
                }
            }
        };

        if translations.len() != ocr_res.bubbles.len() {
            let err = AppError::Translate(crate::core::error::TranslateError::MalformedOutput(
                format!(
                    "Expected {} bubble translations on page {}, got {}",
                    ocr_res.bubbles.len(),
                    idx,
                    translations.len()
                ),
            ));
            sink.emit(PipelineEvent::Failed(err.to_string()));
            return Err(err);
        }

        let bubbles: Vec<TranslatedBubble> = ocr_res
            .bubbles
            .iter()
            .zip(translations.into_iter())
            .map(|(b, translated_ru)| TranslatedBubble {
                id: b.id,
                bbox: b.bbox,
                source_text: b.raw_text.clone(),
                detected_language: b.detected_language.clone(),
                translated_ru,
            })
            .collect();

        if cancel.is_cancelled() {
            sink.emit(PipelineEvent::Cancelled);
            return Err(AppError::Cancelled);
        }

        let bytes_for_render = img.bytes.clone();
        let ocr_for_render = ocr_res.clone();
        let bubbles_for_render = bubbles.clone();
        let render_join = tokio::task::spawn_blocking(move || {
            crate::render::render_translated_page(
                &bytes_for_render,
                &ocr_for_render,
                &bubbles_for_render,
            )
        })
        .await;

        let rendered = match render_join {
            Ok(Ok(png)) => png,
            Ok(Err(err)) => {
                sink.emit(PipelineEvent::Failed(err.to_string()));
                return Err(err);
            }
            Err(join_err) => {
                let err = AppError::Config(format!("Render task panicked: {join_err}"));
                sink.emit(PipelineEvent::Failed(err.to_string()));
                return Err(err);
            }
        };

        if cancel.is_cancelled() {
            sink.emit(PipelineEvent::Cancelled);
            return Err(AppError::Cancelled);
        }

        let pipeline_page = PipelinePage {
            page: TranslatedPage {
                page_index: idx,
                original_image: img,
                dominant_language: ocr_res.dominant_language.clone(),
                bubbles,
                rendered_png: Some(rendered),
                rendered_png_path: None,
            },
            ocr: ocr_res,
        };
        sink.emit(PipelineEvent::PageReady(pipeline_page.clone()));
        pages.push(pipeline_page);
    }

    let result = HeadlessRunResult {
        canonical_url,
        provider,
        title,
        warnings,
        pages,
    };
    sink.emit(PipelineEvent::Completed(result.clone()));
    Ok(result)
}

pub fn rerender_page(page: &mut TranslatedPage, ocr: &OcrPageResult) -> Result<(), AppError> {
    rerender_page_with_scale(page, ocr, 1.0)
}

pub fn rerender_page_with_scale(
    page: &mut TranslatedPage,
    ocr: &OcrPageResult,
    font_scale: f32,
) -> Result<(), AppError> {
    let rendered = crate::render::render_translated_page_with_scale(
        &page.original_image.bytes,
        ocr,
        &page.bubbles,
        font_scale,
    )?;
    page.rendered_png = Some(rendered);
    Ok(())
}

pub async fn retranslate_bubble_and_rerender(
    translator: &dyn RussianTranslator,
    page: &mut PipelinePage,
    bubble_idx: usize,
) -> Result<(), AppError> {
    let bubble = page
        .page
        .bubbles
        .get(bubble_idx)
        .ok_or_else(|| AppError::Config(format!("Bubble index {bubble_idx} out of bounds")))?;
    let source_text = bubble.source_text.clone();
    let lang = bubble.detected_language.clone();

    let translated_ru = translator.translate_single(&source_text, lang).await?;
    page.page.bubbles[bubble_idx].translated_ru = translated_ru;

    let orig_bytes = page.page.original_image.bytes.clone();
    let ocr = page.ocr.clone();
    let bubbles = page.page.bubbles.clone();
    let rendered = tokio::task::spawn_blocking(move || {
        crate::render::render_translated_page(&orig_bytes, &ocr, &bubbles)
    })
    .await
    .map_err(|e| AppError::Config(format!("Render task panicked: {e}")))??;
    page.page.rendered_png = Some(rendered);
    Ok(())
}

#[derive(Debug, Serialize)]
struct ResultJson {
    canonical_url: String,
    provider: String,
    title: Option<String>,
    warnings: Vec<String>,
    pages: Vec<ResultJsonPage>,
}

#[derive(Debug, Serialize)]
struct ResultJsonPage {
    page_index: usize,
    source_url: String,
    width: u32,
    height: u32,
    dominant_language: DetectedLanguage,
    reading_direction: ReadingDirection,
    rendered_png_path: String,
    bubbles: Vec<ResultJsonBubble>,
}

#[derive(Debug, Serialize)]
struct ResultJsonBubble {
    id: usize,
    bbox: BoundingBox,
    is_vertical: bool,
    source_text: String,
    detected_language: DetectedLanguage,
    translated_ru: String,
}

pub fn write_headless_outputs(
    result: &mut HeadlessRunResult,
    out_dir: &Path,
) -> Result<(), AppError> {
    std::fs::create_dir_all(out_dir)?;

    let mut json_pages = Vec::with_capacity(result.pages.len());
    for (idx, p) in result.pages.iter_mut().enumerate() {
        let filename = format!("page_{idx:03}.png");
        let png_path = out_dir.join(&filename);
        let png_bytes = match p.page.rendered_png.as_ref() {
            Some(bytes) => bytes.clone(),
            None => crate::render::render_translated_page(
                &p.page.original_image.bytes,
                &p.ocr,
                &p.page.bubbles,
            )?,
        };
        std::fs::write(&png_path, &png_bytes)?;
        p.page.rendered_png_path = Some(filename.clone());

        let json_bubbles = p
            .page
            .bubbles
            .iter()
            .enumerate()
            .map(|(b_idx, tb)| {
                let is_vertical = p
                    .ocr
                    .bubbles
                    .iter()
                    .find(|ob| ob.id == tb.id)
                    .or_else(|| p.ocr.bubbles.get(b_idx))
                    .map(|ob| ob.is_vertical)
                    .unwrap_or(false);
                ResultJsonBubble {
                    id: tb.id,
                    bbox: tb.bbox,
                    is_vertical,
                    source_text: tb.source_text.clone(),
                    detected_language: tb.detected_language.clone(),
                    translated_ru: tb.translated_ru.clone(),
                }
            })
            .collect();

        json_pages.push(ResultJsonPage {
            page_index: p.page.page_index,
            source_url: p.page.original_image.source_url.clone(),
            width: p.page.original_image.width,
            height: p.page.original_image.height,
            dominant_language: p.page.dominant_language.clone(),
            reading_direction: p.ocr.reading_direction,
            rendered_png_path: filename,
            bubbles: json_bubbles,
        });
    }

    let doc = ResultJson {
        canonical_url: result.canonical_url.clone(),
        provider: result.provider.clone(),
        title: result.title.clone(),
        warnings: result.warnings.clone(),
        pages: json_pages,
    };

    let json_text = serde_json::to_string_pretty(&doc)
        .map_err(|e| AppError::Config(format!("Failed to serialize result.json: {e}")))?;
    std::fs::write(out_dir.join("result.json"), json_text)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::types::{ExtractionResult, OcrBubble, ReadingDirection};
    use image::{DynamicImage, Rgba, RgbaImage};
    use std::sync::Mutex;

    struct StubExtractor;
    #[async_trait]
    impl ImageExtractor for StubExtractor {
        async fn extract(
            &self,
            url: &str,
            _auth: &AuthConfig,
            _opts: &ExtractOptions,
        ) -> Result<ExtractionResult, AppError> {
            let png = make_png(64, 48);
            Ok(ExtractionResult {
                canonical_url: url.to_string(),
                provider: "stub".to_string(),
                title: Some("Test".to_string()),
                images: vec![ExtractedImage {
                    index: 0,
                    source_url: format!("{url}/0.png"),
                    bytes: png,
                    mime_type: "image/png".to_string(),
                    width: 64,
                    height: 48,
                }],
                warnings: vec![],
            })
        }
    }

    struct StubOcr;
    impl OcrPipeline for StubOcr {
        fn process_page(
            &self,
            page_index: usize,
            _image_bytes: &[u8],
            _lang_hint: DetectedLanguage,
        ) -> Result<OcrPageResult, AppError> {
            Ok(OcrPageResult {
                page_index,
                dominant_language: DetectedLanguage::Japanese,
                reading_direction: ReadingDirection::MangaRtl,
                bubbles: vec![OcrBubble {
                    id: 0,
                    bbox: BoundingBox {
                        x: 8.0,
                        y: 8.0,
                        width: 48.0,
                        height: 32.0,
                    },
                    is_vertical: true,
                    raw_text: "テスト".to_string(),
                    detected_language: DetectedLanguage::Japanese,
                    confidence: 0.99,
                    line_boxes: vec![],
                }],
                text_mask: None,
                mask_width: 64,
                mask_height: 48,
            })
        }
    }

    struct StubTranslator;
    #[async_trait]
    impl RussianTranslator for StubTranslator {
        async fn translate_page_bubbles(
            &self,
            bubbles: &[OcrBubble],
            _source_lang: DetectedLanguage,
        ) -> Result<Vec<String>, AppError> {
            Ok(bubbles.iter().map(|_| "Тест".to_string()).collect())
        }

        async fn translate_single(
            &self,
            _text: &str,
            _source_lang: DetectedLanguage,
        ) -> Result<String, AppError> {
            Ok("Один тест".to_string())
        }
    }

    fn make_png(w: u32, h: u32) -> Vec<u8> {
        let img = RgbaImage::from_pixel(w, h, Rgba([255, 255, 255, 255]));
        let mut out = Vec::new();
        DynamicImage::ImageRgba8(img)
            .write_to(&mut Cursor::new(&mut out), ImageFormat::Png)
            .unwrap();
        out
    }

    #[tokio::test]
    async fn pipeline_run_url_emits_events_and_writes_schema() {
        let pipeline = TranslationPipeline {
            extractor: Arc::new(StubExtractor),
            ocr: Arc::new(StubOcr),
            translator: Arc::new(StubTranslator),
        };
        let events = Arc::new(Mutex::new(Vec::new()));
        let events_c = Arc::clone(&events);
        let sink = PipelineEventSink::from_fn(move |ev| {
            events_c.lock().unwrap().push(ev);
        });
        let cancel = CancellationToken::new();

        let mut res = pipeline
            .run_url(
                "http://127.0.0.1:9999/manga",
                &AuthConfig::default(),
                &ExtractOptions::default(),
                DetectedLanguage::Auto,
                &cancel,
                &sink,
            )
            .await
            .unwrap();

        assert_eq!(res.pages.len(), 1);
        assert_eq!(res.pages[0].page.bubbles[0].translated_ru, "Тест");
        assert!(events.lock().unwrap().len() >= 4);

        let out_dir = std::env::temp_dir().join(format!("lmt_pipe_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&out_dir);
        write_headless_outputs(&mut res, &out_dir).unwrap();

        let json_raw = std::fs::read_to_string(out_dir.join("result.json")).unwrap();
        let val: serde_json::Value = serde_json::from_str(&json_raw).unwrap();
        assert_eq!(val["provider"], "stub");
        assert_eq!(val["pages"][0]["reading_direction"], "MangaRtl");
        assert_eq!(val["pages"][0]["bubbles"][0]["is_vertical"], true);
        assert_eq!(val["pages"][0]["rendered_png_path"], "page_000.png");
        assert!(out_dir.join("page_000.png").is_file());

        let _ = std::fs::remove_dir_all(&out_dir);
    }

    #[test]
    fn expand_local_image_paths_preserves_file_order_and_sorts_dirs() {
        let root = std::env::temp_dir().join(format!("lmt_expand_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("dir")).unwrap();
        let b = root.join("b.png");
        let a = root.join("a.png");
        let d2 = root.join("dir").join("02.png");
        let d1 = root.join("dir").join("01.png");
        std::fs::write(&b, make_png(16, 16)).unwrap();
        std::fs::write(&a, make_png(16, 16)).unwrap();
        std::fs::write(&d2, make_png(16, 16)).unwrap();
        std::fs::write(&d1, make_png(16, 16)).unwrap();
        std::fs::write(root.join("dir").join("notes.txt"), b"ignore").unwrap();

        let expanded = expand_local_image_paths(&[b.clone(), a.clone(), root.join("dir")]).unwrap();
        assert_eq!(expanded, vec![b, a, d1, d2]);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn resolve_llama_server_config_uses_custom_selected_gguf_when_translate_dir_empty() {
        let root = std::env::temp_dir().join(format!("lmt_gguf_override_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let translate_dir = root.join("models").join("translate");
        let llama_dir = root.join("runtime").join("llama");
        let external_dir = root.join("external");
        std::fs::create_dir_all(&translate_dir).unwrap();
        std::fs::create_dir_all(&llama_dir).unwrap();
        std::fs::create_dir_all(&external_dir).unwrap();

        let llama_exe = llama_dir.join("llama-server.exe");
        std::fs::write(&llama_exe, b"MZstub").unwrap();
        let custom_gguf = external_dir.join("manual-model.gguf");
        std::fs::write(&custom_gguf, b"GGUF").unwrap();

        let mut cfg = AppConfig::from_base_dir(root.clone());
        cfg.llama_server_path = Some(llama_exe.clone());
        cfg.selected_gguf_path = Some(custom_gguf.clone());

        let resolved = resolve_llama_server_config(&cfg).unwrap();
        assert_eq!(resolved.model_path, custom_gguf);
        assert_eq!(resolved.server_exe, llama_exe);
        assert_eq!(resolved.host, "127.0.0.1");

        // 0-byte dummy custom_gguf must be ignored and fall back to runtime discovery (MissingAsset here)
        let empty_gguf = external_dir.join("empty-dummy.gguf");
        std::fs::write(&empty_gguf, b"").unwrap();
        cfg.selected_gguf_path = Some(empty_gguf);
        let empty_err = resolve_llama_server_config(&cfg).unwrap_err();
        assert!(matches!(empty_err, AppError::Runtime(_)));

        // Without selected_gguf_path, empty models/translate must still return MissingAsset
        cfg.selected_gguf_path = None;
        let err = resolve_llama_server_config(&cfg).unwrap_err();
        assert!(matches!(err, AppError::Runtime(_)));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn process_images_pipeline_releases_ocr_before_translation_starts() {
        struct OrderedOcr(Arc<Mutex<Vec<String>>>);
        impl OcrPipeline for OrderedOcr {
            fn process_page(
                &self,
                page_index: usize,
                _image_bytes: &[u8],
                _lang_hint: DetectedLanguage,
            ) -> Result<OcrPageResult, AppError> {
                self.0.lock().unwrap().push(format!("ocr:{page_index}"));
                Ok(OcrPageResult {
                    page_index,
                    dominant_language: DetectedLanguage::Japanese,
                    reading_direction: ReadingDirection::MangaRtl,
                    bubbles: vec![OcrBubble {
                        id: 0,
                        bbox: BoundingBox {
                            x: 8.0,
                            y: 8.0,
                            width: 48.0,
                            height: 32.0,
                        },
                        is_vertical: true,
                        raw_text: "テスト".to_string(),
                        detected_language: DetectedLanguage::Japanese,
                        confidence: 0.99,
                        line_boxes: vec![],
                    }],
                    text_mask: None,
                    mask_width: 64,
                    mask_height: 48,
                })
            }

            fn release_resources(&self) {
                self.0.lock().unwrap().push("release_ocr".to_string());
            }
        }

        struct OrderedTranslator(Arc<Mutex<Vec<String>>>);
        #[async_trait]
        impl RussianTranslator for OrderedTranslator {
            async fn translate_page_bubbles(
                &self,
                bubbles: &[OcrBubble],
                _source_lang: DetectedLanguage,
            ) -> Result<Vec<String>, AppError> {
                self.0.lock().unwrap().push("translate".to_string());
                Ok(bubbles.iter().map(|_| "Тест".to_string()).collect())
            }

            async fn translate_single(
                &self,
                _text: &str,
                _source_lang: DetectedLanguage,
            ) -> Result<String, AppError> {
                Ok("Один".to_string())
            }
        }

        let trace = Arc::new(Mutex::new(Vec::new()));
        let ocr: Arc<dyn OcrPipeline> = Arc::new(OrderedOcr(Arc::clone(&trace)));
        let translator: Arc<dyn RussianTranslator> = Arc::new(OrderedTranslator(Arc::clone(&trace)));
        let png = make_png(64, 48);
        let images = vec![
            ExtractedImage {
                index: 0,
                source_url: "page0.png".to_string(),
                bytes: png.clone(),
                mime_type: "image/png".to_string(),
                width: 64,
                height: 48,
            },
            ExtractedImage {
                index: 1,
                source_url: "page1.png".to_string(),
                bytes: png,
                mime_type: "image/png".to_string(),
                width: 64,
                height: 48,
            },
        ];

        let res = process_images_pipeline(
            ocr,
            translator,
            "http://127.0.0.1/test".to_string(),
            "stub".to_string(),
            None,
            Vec::new(),
            images,
            DetectedLanguage::Auto,
            &CancellationToken::new(),
            &PipelineEventSink::noop(),
        )
        .await
        .unwrap();

        assert_eq!(res.pages.len(), 2);
        let recorded = trace.lock().unwrap().clone();
        assert_eq!(
            recorded,
            vec!["ocr:0", "ocr:1", "release_ocr", "translate", "translate"]
        );
    }
}
