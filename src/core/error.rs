use thiserror::Error;

#[derive(Debug, Error)]
pub enum AppError {
    #[error("Configuration error: {0}")]
    Config(String),
    #[error("Runtime error: {0}")]
    Runtime(#[from] RuntimeError),
    #[error("Extraction error: {0}")]
    Extract(#[from] ExtractorError),
    #[error("OCR error: {0}")]
    Ocr(#[from] OcrError),
    #[error("Translation error: {0}")]
    Translate(#[from] TranslateError),
    #[error("Render error: {0}")]
    Render(#[from] RenderError),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Pipeline cancelled")]
    Cancelled,
}

#[derive(Debug, Error)]
pub enum RuntimeError {
    #[error("Missing required asset '{name}' at {expected_path}")]
    MissingAsset { name: String, expected_path: String },
    #[error("Checksum mismatch for {name}: expected {expected}, got {actual}")]
    ChecksumMismatch {
        name: String,
        expected: String,
        actual: String,
    },
    #[error("Size mismatch for {name}: expected {expected} bytes, got {actual} bytes")]
    SizeMismatch {
        name: String,
        expected: u64,
        actual: u64,
    },
    #[error("Download failed for {url}: {reason}")]
    DownloadFailed { url: String, reason: String },
    #[error("Archive extraction failed: {0}")]
    ArchiveFailed(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

#[derive(Debug, Error)]
pub enum ExtractorError {
    #[error("Invalid URL '{0}': {1}")]
    InvalidUrl(String, String),
    #[error("Unsupported URL scheme '{0}'")]
    UnsupportedScheme(String),
    #[error("Authentication required or access forbidden (HTTP {status}) for {url}")]
    AuthRequired { status: u16, url: String },
    #[error("HTTP error {status} for {url}: {message}")]
    HttpStatus {
        status: u16,
        url: String,
        message: String,
    },
    #[error("Request failed: {0}")]
    Network(String),
    #[error("No comic images found at {0}")]
    NoImagesFound(String),
    #[error("Invalid cookie data: {0}")]
    InvalidCookies(String),
}

#[derive(Debug, Error)]
pub enum OcrError {
    #[error("ONNX Runtime error: {0}")]
    Ort(String),
    #[error("Model not found: {0}")]
    ModelMissing(String),
    #[error("Image decode error: {0}")]
    ImageDecode(String),
    #[error("Inference error: {0}")]
    Inference(String),
}

#[derive(Debug, Error)]
pub enum TranslateError {
    #[error("Security policy violation: translation endpoint must be loopback-only (127.0.0.1/localhost), got '{0}'")]
    NonLoopbackEndpoint(String),
    #[error("llama-server unavailable: {0}")]
    ServerUnavailable(String),
    #[error("Translation request failed: {0}")]
    RequestFailed(String),
    #[error("Malformed translation output: {0}")]
    MalformedOutput(String),
}

#[derive(Debug, Error)]
pub enum RenderError {
    #[error("Image decode/encode error: {0}")]
    Image(String),
    #[error("Font load error: {0}")]
    Font(String),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_display_messages_are_clear_and_typed() {
        let rt: AppError = RuntimeError::ChecksumMismatch {
            name: "comic-text-detector.onnx".to_string(),
            expected: "aaa".to_string(),
            actual: "bbb".to_string(),
        }
        .into();
        assert!(rt.to_string().contains("Checksum mismatch"));
        assert!(rt.to_string().contains("comic-text-detector.onnx"));

        let tr: AppError =
            TranslateError::NonLoopbackEndpoint("https://example.com/v1".to_string()).into();
        assert!(tr.to_string().contains("loopback-only"));

        let ex: AppError = ExtractorError::AuthRequired {
            status: 403,
            url: "https://x.com/test/status/1".to_string(),
        }
        .into();
        assert!(ex.to_string().contains("403"));

        let ocr: AppError = OcrError::ModelMissing("vision_int4.onnx".to_string()).into();
        assert!(ocr.to_string().contains("vision_int4.onnx"));

        let rnd: AppError = RenderError::Font("invalid sfnt".to_string()).into();
        assert!(rnd.to_string().contains("Font load error"));

        assert_eq!(AppError::Cancelled.to_string(), "Pipeline cancelled");
    }
}
