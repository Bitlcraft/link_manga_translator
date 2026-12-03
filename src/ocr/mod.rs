pub mod detector;
pub mod grouping;
pub mod lang_detect;
pub mod ort_session;
pub mod recognizers;
pub mod win_ocr;

use std::sync::{Arc, Mutex};

use crate::core::{
    config::AppConfig,
    error::{AppError, OcrError},
    types::{DetectedLanguage, OcrPageResult},
};
use crate::ocr::detector::TextDetector;
use crate::ocr::grouping::{DetectedBlock, DetectedLine, group_lines_into_bubbles};
use crate::ocr::lang_detect::{LangDetector, resolve_page_ocr_and_languages};
use crate::ocr::ort_session::ensure_ort_environment;
use crate::ocr::recognizers::OcrRecognizers;
use crate::runtime::RuntimeManager;

pub trait OcrPipeline: Send + Sync {
    fn process_page(
        &self,
        page_index: usize,
        image_bytes: &[u8],
        lang_hint: DetectedLanguage,
    ) -> Result<OcrPageResult, AppError>;

    /// Release cached OCR inference sessions (e.g. CUDA VRAM) once a batch of pages
    /// has finished OCR, before downstream GPU-heavy translation starts.
    fn release_resources(&self) {}
}

struct LoadedOcrModels {
    detector: TextDetector,
    recognizers: OcrRecognizers,
}

pub struct DefaultOcrPipeline {
    config: AppConfig,
    intra_threads: usize,
    lang_detector: LangDetector,
    models: Mutex<Option<Arc<LoadedOcrModels>>>,
}

impl DefaultOcrPipeline {
    pub fn new(config: AppConfig) -> Result<Self, AppError> {
        let pipeline = Self::lazy(config);
        let _ = pipeline.ensure_loaded()?;
        Ok(pipeline)
    }

    pub fn lazy(config: AppConfig) -> Self {
        let intra_threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 8))
            .unwrap_or(4);
        Self {
            config,
            intra_threads,
            lang_detector: LangDetector::new(),
            models: Mutex::new(None),
        }
    }

    pub fn from_env() -> Result<Self, AppError> {
        let config = AppConfig::load_or_default()?;
        Self::new(config)
    }

    pub fn config(&self) -> &AppConfig {
        &self.config
    }

    fn ensure_loaded(&self) -> Result<Arc<LoadedOcrModels>, AppError> {
        let mut guard = self.models.lock().map_err(|_| {
            AppError::Ocr(OcrError::Ort(
                "OCR pipeline model lock was poisoned".to_string(),
            ))
        })?;
        if let Some(ref loaded) = *guard {
            return Ok(Arc::clone(loaded));
        }

        let inv = RuntimeManager::new(self.config.clone()).inspect();
        let detector_path = inv
            .artifacts
            .iter()
            .find(|a| a.id == "comic_text_detector")
            .and_then(|a| a.resolved_path.clone())
            .ok_or_else(|| {
                AppError::Ocr(OcrError::ModelMissing(format!(
                    "Required OCR model 'comic-text-detector.onnx' not found under {} (check LMT_MODELS_DIR or run --setup-models)",
                    self.config.base_dir.display()
                )))
            })?;

        let env = ensure_ort_environment(&self.config)?;
        let detector = TextDetector::load(
            &env,
            &detector_path,
            self.config.prefer_gpu,
            self.intra_threads,
        )?;
        let recognizers =
            OcrRecognizers::load_from_inventory(&env, &inv, &self.config, self.intra_threads)?;

        let loaded = Arc::new(LoadedOcrModels {
            detector,
            recognizers,
        });
        *guard = Some(Arc::clone(&loaded));
        Ok(loaded)
    }
}

impl OcrPipeline for DefaultOcrPipeline {
    fn process_page(
        &self,
        page_index: usize,
        image_bytes: &[u8],
        lang_hint: DetectedLanguage,
    ) -> Result<OcrPageResult, AppError> {
        let dyn_img = image::load_from_memory(image_bytes).map_err(|e| {
            AppError::Ocr(OcrError::ImageDecode(format!(
                "Failed to decode page {page_index} image: {e}"
            )))
        })?;
        let rgb = dyn_img.to_rgb8();
        if rgb.width() == 0 || rgb.height() == 0 {
            return Err(AppError::Ocr(OcrError::ImageDecode(format!(
                "Page {page_index} image has zero dimensions"
            ))));
        }

        let models = self.ensure_loaded()?;
        let det_out = models.detector.detect_image(&dyn_img)?;

        let blocks: Vec<DetectedBlock> = det_out
            .block_boxes
            .iter()
            .map(|b| DetectedBlock {
                bbox: b.bbox,
                score: b.confidence,
            })
            .collect();
        let lines: Vec<DetectedLine> = det_out
            .line_boxes
            .iter()
            .map(|l| DetectedLine {
                bbox: l.bbox,
                score: l.confidence,
            })
            .collect();

        let grouped = group_lines_into_bubbles(&blocks, &lines, det_out.width, det_out.height);
        let (dominant_language, reading_direction, bubbles) = resolve_page_ocr_and_languages(
            &self.lang_detector,
            &models.recognizers,
            &rgb,
            &grouped,
            &lang_hint,
        )?;

        Ok(OcrPageResult {
            page_index,
            dominant_language,
            reading_direction,
            bubbles,
            text_mask: Some(det_out.text_mask),
            mask_width: det_out.width,
            mask_height: det_out.height,
        })
    }

    fn release_resources(&self) {
        if let Ok(mut guard) = self.models.lock() {
            *guard = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn corrupt_image_returns_image_decode_error() {
        let cfg = AppConfig::from_base_dir(PathBuf::from("C:\\nonexistent_lmt_ocr_test"));
        let pipeline = DefaultOcrPipeline::lazy(cfg);
        let err = pipeline
            .process_page(0, b"NOT_A_PNG_12", DetectedLanguage::Auto)
            .unwrap_err();
        assert!(
            matches!(err, AppError::Ocr(OcrError::ImageDecode(_))),
            "expected ImageDecode, got {err:?}"
        );
    }

    #[test]
    fn missing_models_returns_model_missing_error() {
        let temp_dir = std::env::temp_dir().join(format!(
            "lmt_ocr_missing_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&temp_dir).unwrap();
        let cfg = AppConfig::from_base_dir(temp_dir.clone());
        let err = DefaultOcrPipeline::new(cfg)
            .err()
            .expect("empty models dir should return ModelMissing");
        assert!(
            matches!(err, AppError::Ocr(OcrError::ModelMissing(_))),
            "expected ModelMissing, got {err:?}"
        );
        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn release_resources_is_idempotent_when_models_unloaded() {
        let cfg = AppConfig::from_base_dir(PathBuf::from("C:\\nonexistent_lmt_ocr_test"));
        let pipeline = DefaultOcrPipeline::lazy(cfg);
        pipeline.release_resources();
        pipeline.release_resources();
        assert!(pipeline.models.lock().unwrap().is_none());
    }
}
