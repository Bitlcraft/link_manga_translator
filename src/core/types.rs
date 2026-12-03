use std::fmt;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct AuthConfig {
    pub raw_cookie_header: Option<String>,
    pub netscape_cookies_txt: Option<String>,
    pub x_auth_token: Option<String>,
    pub x_ct0: Option<String>,
    pub authorization_header: Option<String>,
    pub user_agent: Option<String>,
    pub referer_override: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub enum DetectedLanguage {
    #[default]
    Auto,
    Japanese,
    English,
    Korean,
    Chinese,
    Russian,
    Other(String),
}

impl DetectedLanguage {
    pub fn from_cli_str(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "ja" | "jp" | "jpn" | "japanese" => Ok(Self::Japanese),
            "en" | "eng" | "english" => Ok(Self::English),
            "ko" | "kor" | "korean" => Ok(Self::Korean),
            "zh" | "zh-hans" | "zh-hant" | "zh-cn" | "zh-tw" | "chi" | "zho" | "chinese" => {
                Ok(Self::Chinese)
            }
            "ru" | "rus" | "russian" => Ok(Self::Russian),
            other if !other.is_empty() => Err(format!("Unsupported language argument: '{other}'")),
            _ => Err("Empty language argument".to_string()),
        }
    }

    pub fn code(&self) -> &str {
        match self {
            Self::Auto => "auto",
            Self::Japanese => "ja",
            Self::English => "en",
            Self::Korean => "ko",
            Self::Chinese => "zh",
            Self::Russian => "ru",
            Self::Other(s) => s.as_str(),
        }
    }
}

impl fmt::Display for DetectedLanguage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.code())
    }
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
pub enum ReadingDirection {
    #[default]
    MangaRtl,
    ComicLtr,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq)]
pub struct BoundingBox {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExtractedImage {
    pub index: usize,
    pub source_url: String,
    #[serde(skip)]
    pub bytes: Vec<u8>,
    pub mime_type: String,
    pub width: u32,
    pub height: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExtractionResult {
    pub canonical_url: String,
    pub provider: String,
    pub title: Option<String>,
    pub images: Vec<ExtractedImage>,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OcrBubble {
    pub id: usize,
    pub bbox: BoundingBox,
    pub is_vertical: bool,
    pub raw_text: String,
    pub detected_language: DetectedLanguage,
    pub confidence: f32,
    pub line_boxes: Vec<BoundingBox>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OcrPageResult {
    pub page_index: usize,
    pub dominant_language: DetectedLanguage,
    pub reading_direction: ReadingDirection,
    pub bubbles: Vec<OcrBubble>,
    #[serde(skip)]
    pub text_mask: Option<Vec<u8>>,
    pub mask_width: u32,
    pub mask_height: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranslatedBubble {
    pub id: usize,
    pub bbox: BoundingBox,
    pub source_text: String,
    pub detected_language: DetectedLanguage,
    pub translated_ru: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranslatedPage {
    pub page_index: usize,
    pub original_image: ExtractedImage,
    pub dominant_language: DetectedLanguage,
    pub bubbles: Vec<TranslatedBubble>,
    #[serde(skip)]
    pub rendered_png: Option<Vec<u8>>,
    pub rendered_png_path: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detected_language_cli_parsing_and_codes() {
        assert_eq!(DetectedLanguage::from_cli_str("AUTO").unwrap(), DetectedLanguage::Auto);
        assert_eq!(DetectedLanguage::from_cli_str("ja").unwrap(), DetectedLanguage::Japanese);
        assert_eq!(DetectedLanguage::from_cli_str("jpn").unwrap(), DetectedLanguage::Japanese);
        assert_eq!(DetectedLanguage::from_cli_str("en").unwrap(), DetectedLanguage::English);
        assert_eq!(DetectedLanguage::from_cli_str("ko").unwrap(), DetectedLanguage::Korean);
        assert_eq!(DetectedLanguage::from_cli_str("zh-Hans").unwrap(), DetectedLanguage::Chinese);
        assert_eq!(DetectedLanguage::from_cli_str("ru").unwrap(), DetectedLanguage::Russian);
        assert!(DetectedLanguage::from_cli_str("").is_err());
        assert!(DetectedLanguage::from_cli_str("klingon").is_err());
        assert_eq!(DetectedLanguage::Japanese.code(), "ja");
        assert_eq!(DetectedLanguage::Other("fr".into()).code(), "fr");
    }

    #[test]
    fn translated_page_json_skips_binary_buffers_and_preserves_rendered_png_path() {
        let page = TranslatedPage {
            page_index: 0,
            original_image: ExtractedImage {
                index: 0,
                source_url: "https://example.invalid/page1.png".to_string(),
                bytes: vec![1, 2, 3, 4],
                mime_type: "image/png".to_string(),
                width: 800,
                height: 1200,
            },
            dominant_language: DetectedLanguage::Japanese,
            bubbles: vec![TranslatedBubble {
                id: 1,
                bbox: BoundingBox {
                    x: 10.0,
                    y: 20.0,
                    width: 100.0,
                    height: 50.0,
                },
                source_text: "こんにちは".to_string(),
                detected_language: DetectedLanguage::Japanese,
                translated_ru: "Привет".to_string(),
            }],
            rendered_png: Some(vec![9, 8, 7, 6]),
            rendered_png_path: Some("page_000.png".to_string()),
        };

        let json_val = serde_json::to_value(&page).unwrap();
        assert_eq!(json_val["rendered_png_path"], "page_000.png");
        assert!(json_val.get("rendered_png").is_none());
        assert!(json_val["original_image"].get("bytes").is_none());
        assert_eq!(json_val["bubbles"][0]["translated_ru"], "Привет");
    }
}
