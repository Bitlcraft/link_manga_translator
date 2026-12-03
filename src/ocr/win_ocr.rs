use image::DynamicImage;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WinOcrStatus {
    pub available: bool,
    pub supported_languages: Vec<&'static str>,
    pub reason: &'static str,
}

pub trait FastEnglishOcr: Send + Sync {
    fn try_recognize_en(&self, crop: &DynamicImage) -> Option<(String, f32)>;
}

#[derive(Debug, Default, Clone, Copy)]
pub struct NoopWinOcr;

impl FastEnglishOcr for NoopWinOcr {
    fn try_recognize_en(&self, _crop: &DynamicImage) -> Option<(String, f32)> {
        None
    }
}

pub fn probe_win_ocr_status() -> WinOcrStatus {
    WinOcrStatus {
        available: false,
        supported_languages: Vec::new(),
        reason: "WinRT OCR bindings are not enabled on x86_64-pc-windows-gnu; using offline PP-OCRv5 EN ONNX recognizer",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn win_ocr_probe_and_noop_are_clean() {
        let status = probe_win_ocr_status();
        assert!(!status.available);
        assert!(status.supported_languages.is_empty());
        assert!(!status.reason.is_empty());

        let noop = NoopWinOcr;
        let dummy = DynamicImage::new_rgb8(16, 16);
        assert!(noop.try_recognize_en(&dummy).is_none());
    }
}
