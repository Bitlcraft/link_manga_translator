use std::io::Cursor;
use std::path::PathBuf;
use std::process::Command;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicUsize, Ordering},
};
use std::time::{SystemTime, UNIX_EPOCH};

use image::{DynamicImage, ImageFormat, Rgba, RgbaImage};
use serde_json::Value;
use wiremock::matchers::{header, header_exists, method, path, query_param};
use wiremock::{Mock, MockServer, Request, Respond, ResponseTemplate};

use link_manga_translator::core::{
    config::{AppConfig, XEndpointConfig},
    error::AppError,
    types::{
        AuthConfig, BoundingBox, DetectedLanguage, ExtractedImage, OcrBubble, OcrPageResult,
        ReadingDirection, TranslatedBubble, TranslatedPage,
    },
};
use link_manga_translator::extract::{DefaultImageExtractor, ExtractOptions};
use link_manga_translator::ocr::OcrPipeline;
use link_manga_translator::pipeline::{
    CancellationToken, HeadlessRunResult, PipelineEvent, PipelineEventSink, PipelinePage,
    TranslationPipeline, rerender_page, retranslate_bubble_and_rerender, write_headless_outputs,
};
use link_manga_translator::translate::LlamaCppClient;
use link_manga_translator::ui::{app::MangaTranslatorApp, build_egui_fonts};

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("{prefix}_{}_{}", std::process::id(), unique));
        std::fs::create_dir_all(&path).unwrap();
        Self { path }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn draw_comic_page(width: u32, height: u32, bubbles: &[(u32, u32, u32, u32)]) -> RgbaImage {
    let mut img = RgbaImage::from_fn(width, height, |x, y| {
        let r = ((x * 3 + y) % 180 + 40) as u8;
        let g = ((x + y * 5) % 160 + 50) as u8;
        let b = ((x * 7 + y * 2) % 170 + 45) as u8;
        Rgba([r, g, b, 255])
    });
    for &(bx, by, bw, bh) in bubbles {
        for y in by..(by + bh).min(height) {
            for x in bx..(bx + bw).min(width) {
                let border = x < bx + 3 || x >= bx + bw - 3 || y < by + 3 || y >= by + bh - 3;
                if border {
                    img.put_pixel(x, y, Rgba([15, 15, 15, 255]));
                } else {
                    let is_ink = x > bx + bw / 4
                        && x < bx + (bw * 3) / 4
                        && y > by + bh / 4
                        && y < by + (bh * 3) / 4
                        && (x + y) % 3 == 0;
                    img.put_pixel(
                        x,
                        y,
                        if is_ink {
                            Rgba([10, 10, 10, 255])
                        } else {
                            Rgba([250, 250, 250, 255])
                        },
                    );
                }
            }
        }
    }
    img
}

fn encode_png(img: &RgbaImage) -> Vec<u8> {
    let mut out = Vec::new();
    DynamicImage::ImageRgba8(img.clone())
        .write_to(&mut Cursor::new(&mut out), ImageFormat::Png)
        .unwrap();
    out
}

fn contains_cyrillic(s: &str) -> bool {
    s.chars().any(|c| ('\u{0400}'..='\u{04FF}').contains(&c))
}

struct FakeOcrPipeline {
    pages: Vec<OcrPageResult>,
    calls: AtomicUsize,
    cancel_on_page: Option<(usize, CancellationToken)>,
}

impl FakeOcrPipeline {
    fn new(pages: Vec<OcrPageResult>) -> Self {
        Self {
            pages,
            calls: AtomicUsize::new(0),
            cancel_on_page: None,
        }
    }

    fn with_cancel_on(mut self, page_index: usize, token: CancellationToken) -> Self {
        self.cancel_on_page = Some((page_index, token));
        self
    }

    fn call_count(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

impl OcrPipeline for FakeOcrPipeline {
    fn process_page(
        &self,
        page_index: usize,
        _image_bytes: &[u8],
        _lang_hint: DetectedLanguage,
    ) -> Result<OcrPageResult, AppError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        if let Some((target_idx, ref token)) = self.cancel_on_page {
            if page_index == target_idx {
                token.cancel();
            }
        }
        let mut res = self
            .pages
            .get(page_index)
            .cloned()
            .expect("missing FakeOcrPipeline page");
        res.page_index = page_index;
        Ok(res)
    }
}

struct MockLlamaResponder;

impl Respond for MockLlamaResponder {
    fn respond(&self, req: &Request) -> ResponseTemplate {
        let body: Value = serde_json::from_slice(&req.body).unwrap_or(Value::Null);
        let user_msg = body["messages"]
            .as_array()
            .and_then(|arr| arr.last())
            .and_then(|m| m["content"].as_str())
            .unwrap_or("");

        if user_msg.contains("\"text\"") && user_msg.contains("\"id\"") {
            if let Some(start) = user_msg.find('[') {
                if let Some(end) = user_msg.rfind(']') {
                    if let Ok(items) = serde_json::from_str::<Vec<Value>>(&user_msg[start..=end]) {
                        let translations: Vec<Value> = items
                            .iter()
                            .map(|it| {
                                let id = it["id"].as_u64().unwrap_or(0);
                                let text = it["text"].as_str().unwrap_or("");
                                let ru = if text.contains("待") || text.contains("テスト") {
                                    "Извини за ожидание!"
                                } else {
                                    "Привет из комикса!"
                                };
                                serde_json::json!({ "id": id, "ru": ru })
                            })
                            .collect();
                        let json_str = serde_json::json!({ "translations": translations }).to_string();
                        return ResponseTemplate::new(200).set_body_json(serde_json::json!({
                            "choices": [{ "message": { "content": json_str } }]
                        }));
                    }
                }
            }
        }

        ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "choices": [{ "message": { "content": "Повторный перевод!" } }]
        }))
    }
}

async fn mount_mock_llama_server(server: &MockServer) {
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(MockLlamaResponder)
        .mount(server)
        .await;
}

#[tokio::test]
async fn pipeline_url_extract_ocr_translate_render_with_wiremock_and_cookies() {
    let web_mock = MockServer::start().await;
    let llama_mock = MockServer::start().await;
    mount_mock_llama_server(&llama_mock).await;

    let base = web_mock.uri();
    let img0 = draw_comic_page(320, 400, &[(160, 40, 130, 170)]);
    let img1 = draw_comic_page(320, 400, &[(30, 50, 180, 90)]);
    let png0 = encode_png(&img0);
    let png1 = encode_png(&img1);

    Mock::given(method("GET"))
        .and(path("/manga/ch1"))
        .and(header("cookie", "session=secret_tok"))
        .respond_with(ResponseTemplate::new(200).set_body_string(format!(
            r#"<html><head><title>Chapter 1</title></head><body>
                <div class="reader">
                    <img src="{base}/img/hotlink/p0.png"/>
                    <img src="{base}/img/hotlink/p1.png"/>
                </div>
            </body></html>"#
        )))
        .expect(1)
        .mount(&web_mock)
        .await;

    Mock::given(method("GET"))
        .and(path("/img/hotlink/p0.png"))
        .and(header("referer", &format!("{base}/manga/ch1")))
        .respond_with(ResponseTemplate::new(200).set_body_raw(png0, "image/png"))
        .expect(1)
        .mount(&web_mock)
        .await;

    Mock::given(method("GET"))
        .and(path("/img/hotlink/p1.png"))
        .and(header("referer", &format!("{base}/manga/ch1")))
        .respond_with(ResponseTemplate::new(200).set_body_raw(png1, "image/png"))
        .expect(1)
        .mount(&web_mock)
        .await;

    let fake_ocr = Arc::new(FakeOcrPipeline::new(vec![
        OcrPageResult {
            page_index: 0,
            dominant_language: DetectedLanguage::Japanese,
            reading_direction: ReadingDirection::MangaRtl,
            bubbles: vec![OcrBubble {
                id: 0,
                bbox: BoundingBox {
                    x: 160.0,
                    y: 40.0,
                    width: 130.0,
                    height: 170.0,
                },
                is_vertical: true,
                raw_text: "お待たせ！".to_string(),
                detected_language: DetectedLanguage::Japanese,
                confidence: 0.98,
                line_boxes: vec![],
            }],
            text_mask: None,
            mask_width: 320,
            mask_height: 400,
        },
        OcrPageResult {
            page_index: 1,
            dominant_language: DetectedLanguage::English,
            reading_direction: ReadingDirection::ComicLtr,
            bubbles: vec![OcrBubble {
                id: 0,
                bbox: BoundingBox {
                    x: 30.0,
                    y: 50.0,
                    width: 180.0,
                    height: 90.0,
                },
                is_vertical: false,
                raw_text: "Hello!".to_string(),
                detected_language: DetectedLanguage::English,
                confidence: 0.97,
                line_boxes: vec![],
            }],
            text_mask: None,
            mask_width: 320,
            mask_height: 400,
        },
    ]));

    let pipeline = TranslationPipeline {
        extractor: Arc::new(DefaultImageExtractor),
        ocr: fake_ocr,
        translator: Arc::new(LlamaCppClient::new(llama_mock.uri(), 30).unwrap()),
    };

    let auth = AuthConfig {
        netscape_cookies_txt: Some(
            "#HttpOnly_127.0.0.1\tFALSE\t/manga\tFALSE\t1924905600\tsession\tsecret_tok\n"
                .to_string(),
        ),
        ..Default::default()
    };

    let events = Arc::new(Mutex::new(Vec::new()));
    let events_c = Arc::clone(&events);
    let sink = PipelineEventSink::from_fn(move |ev| {
        events_c.lock().unwrap().push(ev);
    });
    let cancel = CancellationToken::new();

    let res = pipeline
        .run_url(
            &format!("{base}/manga/ch1"),
            &auth,
            &ExtractOptions::default(),
            DetectedLanguage::Auto,
            &cancel,
            &sink,
        )
        .await
        .unwrap();

    assert_eq!(res.pages.len(), 2);
    assert_eq!(res.pages[0].page.dominant_language, DetectedLanguage::Japanese);
    assert_eq!(res.pages[1].page.dominant_language, DetectedLanguage::English);
    assert!(contains_cyrillic(&res.pages[0].page.bubbles[0].translated_ru));
    assert!(contains_cyrillic(&res.pages[1].page.bubbles[0].translated_ru));

    let rendered0 = res.pages[0].page.rendered_png.as_ref().unwrap();
    assert!(rendered0.starts_with(b"\x89PNG\r\n\x1a\n"));
    let dec0 = image::load_from_memory(rendered0).unwrap().to_rgba8();
    assert_eq!((dec0.width(), dec0.height()), (320, 400));
    // Verify outside-bubble corner pixels remain byte-identical to original
    assert_eq!(dec0.get_pixel(5, 5), img0.get_pixel(5, 5));
    assert_eq!(dec0.get_pixel(315, 395), img0.get_pixel(315, 395));

    let ev_guard = events.lock().unwrap();
    assert!(matches!(ev_guard.first(), Some(PipelineEvent::StageStarted(_))));
    assert!(ev_guard.iter().any(|e| matches!(e, PipelineEvent::PageReady(_))));
    assert!(matches!(ev_guard.last(), Some(PipelineEvent::Completed(_))));
}

#[tokio::test]
async fn pipeline_x_url_with_netscape_x_cookies_and_env_endpoints() {
    let x_mock = MockServer::start().await;
    let llama_mock = MockServer::start().await;
    mount_mock_llama_server(&llama_mock).await;

    let base = x_mock.uri();
    let img = draw_comic_page(300, 360, &[(60, 60, 180, 120)]);
    let png = encode_png(&img);

    Mock::given(method("GET"))
        .and(path("/x/api/graphql/0hWvDhmW8YQ-S_ib3azIrw/TweetResultByRestId"))
        .and(header("x-csrf-token", "csrf_x_999"))
        .and(header("x-twitter-auth-type", "OAuth2Session"))
        .and(header_exists("authorization"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "data": {
                "tweetResult": {
                    "result": {
                        "__typename": "TweetWithVisibilityResults",
                        "tweet": {
                            "legacy": {
                                "full_text": "Auth manga post",
                                "extended_entities": {
                                    "media": [
                                        {"type": "photo", "media_url_https": format!("{base}/img/x_page.png")}
                                    ]
                                }
                            }
                        }
                    }
                }
            }
        })))
        .expect(1)
        .mount(&x_mock)
        .await;

    Mock::given(method("GET"))
        .and(path("/img/x_page.png"))
        .and(query_param("name", "orig"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(png, "image/png"))
        .expect(1)
        .mount(&x_mock)
        .await;

    let fake_ocr = Arc::new(FakeOcrPipeline::new(vec![OcrPageResult {
        page_index: 0,
        dominant_language: DetectedLanguage::Japanese,
        reading_direction: ReadingDirection::MangaRtl,
        bubbles: vec![OcrBubble {
            id: 0,
            bbox: BoundingBox {
                x: 60.0,
                y: 60.0,
                width: 180.0,
                height: 120.0,
            },
            is_vertical: true,
            raw_text: "テスト".to_string(),
            detected_language: DetectedLanguage::Japanese,
            confidence: 0.95,
            line_boxes: vec![],
        }],
        text_mask: None,
        mask_width: 300,
        mask_height: 360,
    }]));

    let opts = ExtractOptions {
        x_endpoints: XEndpointConfig {
            syndication_base: format!("{base}/x/syndication"),
            api_base: format!("{base}/x/api"),
            fxtwitter_base: format!("{base}/x/fxtwitter"),
            vxtwitter_base: format!("{base}/x/vxtwitter"),
            web_base: format!("{base}/x/web"),
        },
        ..ExtractOptions::default()
    };

    let auth = AuthConfig {
        netscape_cookies_txt: Some(
            ".x.com\tTRUE\t/\tTRUE\t1924905600\tauth_token\txtok_123\n\
             .x.com\tTRUE\t/\tTRUE\t1924905600\tct0\tcsrf_x_999\n"
                .to_string(),
        ),
        ..Default::default()
    };

    let pipeline = TranslationPipeline {
        extractor: Arc::new(DefaultImageExtractor),
        ocr: fake_ocr,
        translator: Arc::new(LlamaCppClient::new(llama_mock.uri(), 30).unwrap()),
    };

    let res = pipeline
        .run_url(
            "https://x.com/artist/status/987654321?s=20",
            &auth,
            &opts,
            DetectedLanguage::Auto,
            &CancellationToken::new(),
            &PipelineEventSink::noop(),
        )
        .await
        .unwrap();

    assert_eq!(res.provider, "twitter_auth_graphql");
    assert_eq!(res.pages.len(), 1);
    assert!(contains_cyrillic(&res.pages[0].page.bubbles[0].translated_ru));
    assert!(res.pages[0].page.rendered_png.is_some());
}

#[tokio::test]
async fn pipeline_local_images_preserves_dimensions_and_handles_textless_page() {
    let dir = TempDirGuard::new("lmt_e2e_local");
    let llama_mock = MockServer::start().await;
    mount_mock_llama_server(&llama_mock).await;

    let img0 = draw_comic_page(280, 340, &[(40, 40, 180, 120)]);
    let img1 = draw_comic_page(240, 300, &[]); // textless artwork
    let p0 = dir.path.join("page_b.png");
    let p1 = dir.path.join("page_a.png");
    std::fs::write(&p0, encode_png(&img0)).unwrap();
    std::fs::write(&p1, encode_png(&img1)).unwrap();

    let fake_ocr = Arc::new(FakeOcrPipeline::new(vec![
        OcrPageResult {
            page_index: 0,
            dominant_language: DetectedLanguage::English,
            reading_direction: ReadingDirection::ComicLtr,
            bubbles: vec![OcrBubble {
                id: 0,
                bbox: BoundingBox {
                    x: 40.0,
                    y: 40.0,
                    width: 180.0,
                    height: 120.0,
                },
                is_vertical: false,
                raw_text: "Hello comic!".to_string(),
                detected_language: DetectedLanguage::English,
                confidence: 0.96,
                line_boxes: vec![],
            }],
            text_mask: None,
            mask_width: 280,
            mask_height: 340,
        },
        OcrPageResult {
            page_index: 1,
            dominant_language: DetectedLanguage::Auto,
            reading_direction: ReadingDirection::ComicLtr,
            bubbles: vec![],
            text_mask: None,
            mask_width: 240,
            mask_height: 300,
        },
    ]));

    let pipeline = TranslationPipeline {
        extractor: Arc::new(DefaultImageExtractor),
        ocr: fake_ocr,
        translator: Arc::new(LlamaCppClient::new(llama_mock.uri(), 30).unwrap()),
    };

    // Pass page_b before page_a and verify caller order is strictly preserved.
    let res = pipeline
        .run_local_images(
            &[p0, p1],
            DetectedLanguage::Auto,
            &CancellationToken::new(),
            &PipelineEventSink::noop(),
        )
        .await
        .unwrap();

    assert_eq!(res.provider, "local");
    assert_eq!(res.pages.len(), 2);
    assert_eq!(res.pages[0].page.original_image.width, 280);
    assert_eq!(res.pages[0].page.original_image.height, 340);
    assert_eq!(res.pages[0].page.original_image.mime_type, "image/png");
    assert!(res.pages[0].page.original_image.source_url.ends_with("page_b.png"));
    assert_eq!(res.pages[1].page.original_image.width, 240);
    assert_eq!(res.pages[1].page.original_image.height, 300);
    assert!(res.pages[1].page.bubbles.is_empty());

    let decoded_textless = image::load_from_memory(res.pages[1].page.rendered_png.as_ref().unwrap())
        .unwrap()
        .to_rgba8();
    assert_eq!(decoded_textless.as_raw(), img1.as_raw());
}

#[tokio::test]
async fn pipeline_cancellation_stops_mid_run_and_returns_cancelled() {
    let dir = TempDirGuard::new("lmt_e2e_cancel");
    let llama_mock = MockServer::start().await;
    mount_mock_llama_server(&llama_mock).await;

    let img = encode_png(&draw_comic_page(200, 200, &[(20, 20, 120, 80)]));
    let p0 = dir.path.join("0.png");
    let p1 = dir.path.join("1.png");
    std::fs::write(&p0, &img).unwrap();
    std::fs::write(&p1, &img).unwrap();

    let cancel = CancellationToken::new();
    let fake_ocr = Arc::new(
        FakeOcrPipeline::new(vec![
            OcrPageResult {
                page_index: 0,
                dominant_language: DetectedLanguage::Japanese,
                reading_direction: ReadingDirection::MangaRtl,
                bubbles: vec![],
                text_mask: None,
                mask_width: 200,
                mask_height: 200,
            },
            OcrPageResult {
                page_index: 1,
                dominant_language: DetectedLanguage::Japanese,
                reading_direction: ReadingDirection::MangaRtl,
                bubbles: vec![],
                text_mask: None,
                mask_width: 200,
                mask_height: 200,
            },
        ])
        .with_cancel_on(0, cancel.clone()),
    );

    let events = Arc::new(Mutex::new(Vec::new()));
    let events_c = Arc::clone(&events);
    let sink = PipelineEventSink::from_fn(move |ev| {
        events_c.lock().unwrap().push(ev);
    });

    let pipeline = TranslationPipeline {
        extractor: Arc::new(DefaultImageExtractor),
        ocr: Arc::clone(&fake_ocr) as Arc<dyn OcrPipeline>,
        translator: Arc::new(LlamaCppClient::new(llama_mock.uri(), 30).unwrap()),
    };

    let err = pipeline
        .run_local_images(&[p0, p1], DetectedLanguage::Auto, &cancel, &sink)
        .await
        .unwrap_err();
    assert!(matches!(err, AppError::Cancelled));
    assert_eq!(fake_ocr.call_count(), 1);
    assert!(
        events
            .lock()
            .unwrap()
            .iter()
            .any(|e| matches!(e, PipelineEvent::Cancelled))
    );
}

#[test]
fn headless_output_writer_emits_result_json_and_sanitized_pngs() {
    let dir = TempDirGuard::new("lmt_e2e_writer");
    let out_dir = dir.path.join("nested").join("sub").join("out");
    let png0 = encode_png(&draw_comic_page(200, 260, &[(30, 30, 120, 90)]));
    let png1 = encode_png(&draw_comic_page(200, 260, &[]));

    let make_page = |idx: usize, source_url: &str, png: Vec<u8>, with_bubble: bool| PipelinePage {
        page: TranslatedPage {
            page_index: idx,
            original_image: ExtractedImage {
                index: idx,
                source_url: source_url.to_string(),
                bytes: png.clone(),
                mime_type: "image/png".to_string(),
                width: 200,
                height: 260,
            },
            dominant_language: DetectedLanguage::Japanese,
            bubbles: if with_bubble {
                vec![TranslatedBubble {
                    id: 0,
                    bbox: BoundingBox {
                        x: 30.0,
                        y: 30.0,
                        width: 120.0,
                        height: 90.0,
                    },
                    source_text: "テスト".to_string(),
                    detected_language: DetectedLanguage::Japanese,
                    translated_ru: "Тест".to_string(),
                }]
            } else {
                vec![]
            },
            rendered_png: Some(png),
            rendered_png_path: None,
        },
        ocr: OcrPageResult {
            page_index: idx,
            dominant_language: DetectedLanguage::Japanese,
            reading_direction: ReadingDirection::MangaRtl,
            bubbles: if with_bubble {
                vec![OcrBubble {
                    id: 0,
                    bbox: BoundingBox {
                        x: 30.0,
                        y: 30.0,
                        width: 120.0,
                        height: 90.0,
                    },
                    is_vertical: true,
                    raw_text: "テスト".to_string(),
                    detected_language: DetectedLanguage::Japanese,
                    confidence: 0.99,
                    line_boxes: vec![],
                }]
            } else {
                vec![]
            },
            text_mask: None,
            mask_width: 200,
            mask_height: 260,
        },
    };

    let mut run2 = HeadlessRunResult {
        canonical_url: "https://example.invalid/chapter".to_string(),
        provider: "generic_html".to_string(),
        title: Some("Demo".to_string()),
        warnings: vec!["w1".to_string()],
        pages: vec![
            make_page(0, "https://example.invalid/../../escape.png", png0.clone(), true),
            make_page(1, "https://example.invalid/p1.png", png1, false),
        ],
    };

    write_headless_outputs(&mut run2, &out_dir).unwrap();
    assert!(!dir.path.join("escape.png").exists());
    assert!(out_dir.join("page_000.png").is_file());
    assert!(out_dir.join("page_001.png").is_file());
    assert_eq!(
        run2.pages[0].page.rendered_png_path.as_deref(),
        Some("page_000.png")
    );

    let val: Value =
        serde_json::from_str(&std::fs::read_to_string(out_dir.join("result.json")).unwrap())
            .unwrap();
    assert_eq!(val["canonical_url"], "https://example.invalid/chapter");
    assert_eq!(val["provider"], "generic_html");
    assert_eq!(val["title"], "Demo");
    assert_eq!(val["warnings"][0], "w1");
    assert_eq!(val["pages"].as_array().unwrap().len(), 2);
    assert_eq!(val["pages"][0]["reading_direction"], "MangaRtl");
    assert_eq!(val["pages"][0]["rendered_png_path"], "page_000.png");
    assert_eq!(val["pages"][0]["bubbles"][0]["is_vertical"], true);
    assert_eq!(val["pages"][0]["bubbles"][0]["translated_ru"], "Тест");

    // Re-running with fewer pages overwrites result.json cleanly (T2-E04)
    let mut run1 = HeadlessRunResult {
        canonical_url: "local-images".to_string(),
        provider: "local".to_string(),
        title: None,
        warnings: vec![],
        pages: vec![make_page(0, "local.png", png0, true)],
    };
    write_headless_outputs(&mut run1, &out_dir).unwrap();
    let val2: Value =
        serde_json::from_str(&std::fs::read_to_string(out_dir.join("result.json")).unwrap())
            .unwrap();
    assert_eq!(val2["pages"].as_array().unwrap().len(), 1);
    assert_eq!(val2["provider"], "local");
}

#[test]
fn cli_subprocess_help_check_models_and_invalid_args() {
    let bin = env!("CARGO_BIN_EXE_link_manga_translator");

    let help = Command::new(bin).arg("--help").output().unwrap();
    assert!(help.status.success());
    let help_text = format!(
        "{}\n{}",
        String::from_utf8_lossy(&help.stdout),
        String::from_utf8_lossy(&help.stderr)
    );
    for flag in [
        "--headless",
        "--headless-images",
        "--url",
        "--cookies-file",
        "--cookie-header",
        "--lang",
        "--out-dir",
        "--check-models",
    ] {
        assert!(help_text.contains(flag), "missing {flag} in --help output");
    }

    // --check-models with empty LMT_MODELS_DIR + LOCALAPPDATA exits 0 cleanly
    let empty_dir = TempDirGuard::new("lmt_cli_empty");
    let chk = Command::new(bin)
        .arg("--check-models")
        .env("LMT_MODELS_DIR", &empty_dir.path)
        .env("LOCALAPPDATA", &empty_dir.path)
        .output()
        .unwrap();
    assert!(chk.status.success());
    let chk_json: Value = serde_json::from_slice(&chk.stdout).unwrap();
    assert_eq!(chk_json["all_required_ready"], false);

    // Empty env values must also exit 0 cleanly for --check-models
    let chk_blank = Command::new(bin)
        .arg("--check-models")
        .env("LMT_MODELS_DIR", "")
        .env("LMT_CACHE_DIR", "")
        .env("LOCALAPPDATA", "")
        .output()
        .unwrap();
    assert!(chk_blank.status.success());

    // Invalid CLI flags & missing inputs fail non-zero with zero panic
    let out_dir = empty_dir.path.join("out");
    let bad_cases: Vec<Vec<String>> = vec![
        vec!["--headless".into(), "--url".into(), "http://127.0.0.1:1/a.png".into()],
        vec!["--unknown-flag-xyz".into()],
        vec!["--check-models".into(), "--unknown-flag-xyz".into()],
        vec![
            "--headless-images".into(),
            empty_dir.path.join("does_not_exist.png").display().to_string(),
            "--out-dir".into(),
            out_dir.display().to_string(),
        ],
        vec![
            "--headless".into(),
            "--url".into(),
            "ftp://example.invalid/1.png".into(),
            "--out-dir".into(),
            out_dir.display().to_string(),
        ],
        vec![
            "--headless".into(),
            "--url".into(),
            "http://127.0.0.1:1/a".into(),
            "--cookies-file".into(),
            empty_dir.path.join("missing_cookies.txt").display().to_string(),
            "--out-dir".into(),
            out_dir.display().to_string(),
        ],
    ];

    for args in bad_cases {
        let out = Command::new(bin)
            .args(&args)
            .env("LMT_MODELS_DIR", &empty_dir.path)
            .env("LOCALAPPDATA", &empty_dir.path)
            .output()
            .unwrap();
        assert!(!out.status.success(), "expected failure for args {args:?}");
        let combined = format!(
            "{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(!combined.trim().is_empty(), "empty stderr for {args:?}");
        assert!(!combined.contains("panicked at"), "panic on {args:?}: {combined}");
    }

    // Verify --headless fails fast on HTTP 404 extraction error before initializing OCR/LLM models
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server_handle = std::thread::spawn(move || {
        use std::io::{Read, Write};
        if let Ok((mut stream, _)) = listener.accept() {
            let mut buf = [0u8; 1024];
            let _ = stream.read(&mut buf);
            let _ = stream.write_all(
                b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            );
        }
    });
    let fail_fast = Command::new(bin)
        .args([
            "--headless",
            "--url",
            &format!("http://127.0.0.1:{port}/not-found"),
            "--out-dir",
            &out_dir.display().to_string(),
        ])
        .env("LMT_MODELS_DIR", &empty_dir.path)
        .env("LOCALAPPDATA", &empty_dir.path)
        .output()
        .unwrap();
    let _ = server_handle.join();
    assert!(!fail_fast.status.success());
    let fail_stderr = String::from_utf8_lossy(&fail_fast.stderr);
    assert!(
        fail_stderr.contains("404"),
        "expected HTTP 404 error before OCR init, got: {fail_stderr}"
    );
}

#[test]
fn ui_fonts_app_state_and_inspector_rerender_work_without_window() {
    let fonts = build_egui_fonts();
    assert!(fonts.font_data.contains_key("noto_sans_regular"));
    assert_eq!(
        fonts.families[&egui::FontFamily::Proportional]
            .first()
            .map(String::as_str),
        Some("noto_sans_regular")
    );
    assert!(
        fonts.families[&egui::FontFamily::Monospace]
            .iter()
            .any(|name| name == "noto_sans_regular")
    );

    let dir = TempDirGuard::new("lmt_ui_state");
    {
        let cfg = AppConfig::from_base_dir(dir.path.clone());
        let mut app = MangaTranslatorApp::new(egui::Context::default(), cfg);
        assert!(!app.models_state.inventory.all_required_ready);
        assert!(app.error_banner.is_none());

        app.auth_state.x_auth_token = "ui_tok".to_string();
        assert_eq!(
            app.current_auth_config().x_auth_token.as_deref(),
            Some("ui_tok")
        );
    }

    // Verify single-bubble retranslation + rerender helper updates translated_ru and PNG bytes
    let rt = tokio::runtime::Runtime::new().unwrap();
    rt.block_on(async {
        let llama_mock = MockServer::start().await;
        mount_mock_llama_server(&llama_mock).await;
        let client = LlamaCppClient::new(llama_mock.uri(), 30).unwrap();

        let img = draw_comic_page(220, 220, &[(30, 30, 140, 90)]);
        let png = encode_png(&img);
        let mut page = PipelinePage {
            page: TranslatedPage {
                page_index: 0,
                original_image: ExtractedImage {
                    index: 0,
                    source_url: "local.png".to_string(),
                    bytes: png,
                    mime_type: "image/png".to_string(),
                    width: 220,
                    height: 220,
                },
                dominant_language: DetectedLanguage::Japanese,
                bubbles: vec![TranslatedBubble {
                    id: 0,
                    bbox: BoundingBox {
                        x: 30.0,
                        y: 30.0,
                        width: 140.0,
                        height: 90.0,
                    },
                    source_text: "テスト".to_string(),
                    detected_language: DetectedLanguage::Japanese,
                    translated_ru: "Старый".to_string(),
                }],
                rendered_png: None,
                rendered_png_path: None,
            },
            ocr: OcrPageResult {
                page_index: 0,
                dominant_language: DetectedLanguage::Japanese,
                reading_direction: ReadingDirection::MangaRtl,
                bubbles: vec![OcrBubble {
                    id: 0,
                    bbox: BoundingBox {
                        x: 30.0,
                        y: 30.0,
                        width: 140.0,
                        height: 90.0,
                    },
                    is_vertical: true,
                    raw_text: "テスト".to_string(),
                    detected_language: DetectedLanguage::Japanese,
                    confidence: 0.99,
                    line_boxes: vec![],
                }],
                text_mask: None,
                mask_width: 220,
                mask_height: 220,
            },
        };

        retranslate_bubble_and_rerender(&client, &mut page, 0)
            .await
            .unwrap();
        assert_eq!(page.page.bubbles[0].translated_ru, "Повторный перевод!");
        assert!(page.page.rendered_png.is_some());

        page.page.bubbles[0].translated_ru = "Ручная правка".to_string();
        rerender_page(&mut page.page, &page.ocr).unwrap();
        assert!(page.page.rendered_png.is_some());
    });
}
