use std::io::Cursor;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use image::{DynamicImage, GrayImage, ImageFormat, Luma, Rgba, RgbaImage};
use serde_json::Value;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, Request, Respond, ResponseTemplate};

use link_manga_translator::core::{
    config::AppConfig,
    error::{AppError, RenderError, RuntimeError, TranslateError},
    types::{
        BoundingBox, DetectedLanguage, OcrBubble, OcrPageResult, ReadingDirection, TranslatedBubble,
    },
};
use link_manga_translator::render::render_translated_page;
use link_manga_translator::runtime::RuntimeManager;
use link_manga_translator::translate::{
    LlamaCppClient, LlamaServerConfig, RussianTranslator, validate_loopback_endpoint,
};

fn make_bubble(
    id: usize,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    raw_text: &str,
    lang: DetectedLanguage,
) -> OcrBubble {
    OcrBubble {
        id,
        bbox: BoundingBox {
            x,
            y,
            width: w,
            height: h,
        },
        is_vertical: h > w,
        raw_text: raw_text.to_string(),
        detected_language: lang,
        confidence: 0.95,
        line_boxes: Vec::new(),
    }
}

fn contains_cyrillic(s: &str) -> bool {
    s.chars().any(|c| ('\u{0400}'..='\u{04FF}').contains(&c))
}

fn encode_rgba(img: &RgbaImage, fmt: ImageFormat) -> Vec<u8> {
    let mut out = Vec::new();
    let dyn_img = match fmt {
        ImageFormat::Jpeg => DynamicImage::ImageRgb8(DynamicImage::ImageRgba8(img.clone()).to_rgb8()),
        _ => DynamicImage::ImageRgba8(img.clone()),
    };
    dyn_img
        .write_to(&mut Cursor::new(&mut out), fmt)
        .expect("image should encode");
    out
}

fn draw_synthetic_bubble(
    img: &mut RgbaImage,
    bx: u32,
    by: u32,
    bw: u32,
    bh: u32,
    bg: [u8; 4],
    border: [u8; 4],
    old_ink: [u8; 4],
) {
    for y in by..(by + bh) {
        for x in bx..(bx + bw) {
            let on_border =
                x < bx + 3 || x >= bx + bw - 3 || y < by + 3 || y >= by + bh - 3;
            img.put_pixel(x, y, Rgba(if on_border { border } else { bg }));
        }
    }

    // Paint dense synthetic glyph blocks inside the central core
    let cx0 = bx + (bw as f32 * 0.25) as u32;
    let cx1 = bx + (bw as f32 * 0.75) as u32;
    let cy0 = by + (bh as f32 * 0.28) as u32;
    let cy1 = by + (bh as f32 * 0.72) as u32;
    for y in cy0..cy1 {
        for x in cx0..cx1 {
            if (x * 3 + y * 5) % 4 == 0 {
                img.put_pixel(x, y, Rgba(old_ink));
            }
        }
    }
}

static PROXY_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn integration_rejects_external_endpoints_and_allows_loopback() {
    for ok in [
        "http://127.0.0.1:8080/v1/chat/completions",
        "http://localhost:18080/v1",
        "http://[::1]:8080/health",
    ] {
        assert!(validate_loopback_endpoint(ok).is_ok(), "expected ok for {ok}");
        assert!(LlamaCppClient::new(ok, 30).is_ok());
    }

    for bad in [
        "https://api.openai.com/v1/chat/completions",
        "https://api.anthropic.com/v1/messages",
        "http://0.0.0.0:8080/v1",
        "http://127.0.0.1@evil.com/v1",
        "http://192.168.1.42:8080/v1",
    ] {
        assert!(matches!(
            validate_loopback_endpoint(bad),
            Err(TranslateError::NonLoopbackEndpoint(_))
        ));
        assert!(matches!(
            LlamaCppClient::new(bad, 30),
            Err(TranslateError::NonLoopbackEndpoint(_))
        ));
    }
}

#[tokio::test]
async fn integration_multilang_batch_and_quotes_newlines_with_wiremock() {
    let server = MockServer::start().await;

    struct MultiLangResponder;
    impl Respond for MultiLangResponder {
        fn respond(&self, req: &Request) -> ResponseTemplate {
            let body: Value = serde_json::from_slice(&req.body).unwrap();
            let user_msg = body["messages"][1]["content"].as_str().unwrap_or("");
            assert!(
                user_msg.contains(r#"\"friend\""#) && user_msg.contains(r#"\nLine 2."#),
                "expected escaped quotes and newline in batch prompt: {user_msg}"
            );
            ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "choices": [{
                    "message": {
                        "content": serde_json::json!({
                            "translations": [
                                {"id": 0, "ru": "Извини за ожидание!"},
                                {"id": 1, "ru": "Привет, \"друг\"!\nСтрока 2."},
                                {"id": 2, "ru": "Подожди немного!"},
                                {"id": 3, "ru": "Пойдём вместе!"}
                            ]
                        }).to_string()
                    }
                }]
            }))
        }
    }

    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(MultiLangResponder)
        .expect(1)
        .mount(&server)
        .await;

    let client = LlamaCppClient::new(server.uri(), 30).unwrap();
    let bubbles = vec![
        make_bubble(0, 10.0, 10.0, 100.0, 100.0, "お待たせ！", DetectedLanguage::Japanese),
        make_bubble(1, 120.0, 10.0, 100.0, 100.0, "！？", DetectedLanguage::Japanese),
        make_bubble(
            2,
            230.0,
            10.0,
            140.0,
            100.0,
            "Hello \"friend\"!\nLine 2.",
            DetectedLanguage::English,
        ),
        make_bubble(3, 10.0, 130.0, 100.0, 100.0, "잠깐만!", DetectedLanguage::Korean),
        make_bubble(4, 120.0, 130.0, 100.0, 100.0, "一起走吧！", DetectedLanguage::Chinese),
    ];

    let out = client
        .translate_page_bubbles(&bubbles, DetectedLanguage::Auto)
        .await
        .unwrap();
    assert_eq!(out.len(), 5);
    assert_eq!(out[0], "Извини за ожидание!");
    assert_eq!(out[1], "!?");
    assert_eq!(out[2], "Привет, \"друг\"!\nСтрока 2.");
    assert_eq!(out[3], "Подожди немного!");
    assert_eq!(out[4], "Пойдём вместе!");
    assert!(contains_cyrillic(&out[0]));
    assert!(contains_cyrillic(&out[2]));
    assert!(contains_cyrillic(&out[3]));
    assert!(contains_cyrillic(&out[4]));
}

#[tokio::test]
async fn integration_24_bubble_multichunk_preserves_exact_order() {
    let server = MockServer::start().await;

    struct ChunkEchoResponder;
    impl Respond for ChunkEchoResponder {
        fn respond(&self, req: &Request) -> ResponseTemplate {
            let body: Value = serde_json::from_slice(&req.body).unwrap();
            let user_msg = body["messages"][1]["content"].as_str().unwrap_or("");
            let json_start = user_msg.find(":\n[").map(|i| i + 2).expect("input JSON array");
            let items: Vec<Value> = serde_json::from_str(&user_msg[json_start..]).unwrap();
            let translations: Vec<Value> = items
                .iter()
                .map(|item| {
                    let id = item["id"].as_u64().unwrap();
                    let text = item["text"].as_str().unwrap();
                    serde_json::json!({
                        "id": id,
                        "ru": format!("Перевод [{text}]")
                    })
                })
                .collect();
            ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "choices": [{
                    "message": {
                        "content": serde_json::json!({ "translations": translations }).to_string()
                    }
                }]
            }))
        }
    }

    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ChunkEchoResponder)
        .expect(3) // 24 bubbles with max 10/chunk => 10 + 10 + 4 = 3 chunks
        .mount(&server)
        .await;

    let client = LlamaCppClient::new(server.uri(), 30).unwrap();
    let bubbles: Vec<OcrBubble> = (0..24)
        .map(|i| {
            make_bubble(
                i,
                0.0,
                0.0,
                100.0,
                60.0,
                &format!("Line {i}"),
                DetectedLanguage::English,
            )
        })
        .collect();

    let out = client
        .translate_page_bubbles(&bubbles, DetectedLanguage::English)
        .await
        .unwrap();
    assert_eq!(out.len(), 24);
    for (i, tr) in out.iter().enumerate() {
        assert_eq!(tr, &format!("Перевод [Line {i}]"));
    }
}

#[tokio::test]
async fn integration_malformed_batch_and_partial_failure_fall_back_to_single() {
    let server = MockServer::start().await;

    struct FallbackResponder;
    impl Respond for FallbackResponder {
        fn respond(&self, req: &Request) -> ResponseTemplate {
            let body: Value = serde_json::from_slice(&req.body).unwrap();
            let user_msg = body["messages"][1]["content"].as_str().unwrap_or("");
            if user_msg.contains("respond ONLY with JSON") {
                // Return completely unparseable batch output to force full single fallback
                ResponseTemplate::new(200).set_body_json(serde_json::json!({
                    "choices": [{"message": {"content": "sorry I cannot format json right now"}}]
                }))
            } else if user_msg.contains("First") {
                ResponseTemplate::new(200).set_body_json(serde_json::json!({
                    "choices": [{"message": {"content": "Первый"}}]
                }))
            } else {
                ResponseTemplate::new(200).set_body_json(serde_json::json!({
                    "choices": [{"message": {"content": "Второй"}}]
                }))
            }
        }
    }

    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(FallbackResponder)
        .expect(3) // 1 failed batch + 2 single calls
        .mount(&server)
        .await;

    let client = LlamaCppClient::new(server.uri(), 30).unwrap();
    let bubbles = vec![
        make_bubble(0, 0.0, 0.0, 80.0, 80.0, "First", DetectedLanguage::English),
        make_bubble(1, 90.0, 0.0, 80.0, 80.0, "...", DetectedLanguage::English),
        make_bubble(2, 180.0, 0.0, 80.0, 80.0, "Second", DetectedLanguage::English),
    ];
    let out = client
        .translate_page_bubbles(&bubbles, DetectedLanguage::English)
        .await
        .unwrap();
    assert_eq!(out, vec!["Первый", "...", "Второй"]);
}

#[tokio::test]
async fn integration_full_translate_and_render_pipeline_invariants() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "choices": [{
                "message": {
                    "content": serde_json::json!({
                        "translations": [
                            {"id": 0, "ru": "Яркий белый текст готов!"},
                            {"id": 1, "ru": "Тёмное облако тоже читается!"},
                            {"id": 2, "ru": "Очень длинная фраза для узкого вертикального облака с переносом слов Ёжик и Щука."}
                        ]
                    }).to_string()
                }
            }]
        })))
        .mount(&server)
        .await;

    let (w, h) = (520u32, 520u32);
    let mut orig = RgbaImage::from_pixel(w, h, Rgba([95, 115, 135, 255]));
    // Light screentone bubble (20, 20, 220, 160)
    draw_synthetic_bubble(
        &mut orig,
        20,
        20,
        220,
        160,
        [235, 235, 238, 255],
        [10, 10, 10, 255],
        [15, 15, 15, 255],
    );
    // Dark bubble (20, 220, 220, 160)
    draw_synthetic_bubble(
        &mut orig,
        20,
        220,
        220,
        160,
        [22, 22, 26, 255],
        [240, 240, 240, 255],
        [245, 245, 245, 255],
    );
    // Narrow vertical manga bubble (340, 60, 90, 350)
    draw_synthetic_bubble(
        &mut orig,
        340,
        60,
        90,
        350,
        [255, 255, 255, 255],
        [12, 12, 12, 255],
        [18, 18, 18, 255],
    );

    // Mismatched-resolution text_mask (260x260 = half of 520x520) covering old text interiors
    let mut half_mask = vec![0u8; 260 * 260];
    for (bx, by, bw, bh) in [(20, 20, 220, 160), (20, 220, 220, 160), (340, 60, 90, 350)] {
        let mx0 = (bx + (bw as f32 * 0.25) as u32) / 2;
        let mx1 = (bx + (bw as f32 * 0.75) as u32) / 2;
        let my0 = (by + (bh as f32 * 0.28) as u32) / 2;
        let my1 = (by + (bh as f32 * 0.72) as u32) / 2;
        for my in my0..my1 {
            for mx in mx0..mx1 {
                half_mask[(my * 260 + mx) as usize] = 255;
            }
        }
    }

    let ocr_bubbles = vec![
        make_bubble(0, 20.0, 20.0, 220.0, 160.0, "Bright text!", DetectedLanguage::English),
        make_bubble(1, 20.0, 220.0, 220.0, 160.0, "Dark bubble!", DetectedLanguage::English),
        make_bubble(2, 340.0, 60.0, 90.0, 350.0, "お待たせ！", DetectedLanguage::Japanese),
    ];
    let ocr_page = OcrPageResult {
        page_index: 0,
        dominant_language: DetectedLanguage::Auto,
        reading_direction: ReadingDirection::MangaRtl,
        bubbles: ocr_bubbles.clone(),
        text_mask: Some(half_mask),
        mask_width: 260,
        mask_height: 260,
    };

    let client = LlamaCppClient::new(server.uri(), 30).unwrap();
    let translated = client
        .translate_page_bubbles(&ocr_bubbles, DetectedLanguage::Auto)
        .await
        .unwrap();
    let t_bubbles: Vec<TranslatedBubble> = ocr_bubbles
        .iter()
        .zip(translated.into_iter())
        .map(|(b, ru)| TranslatedBubble {
            id: b.id,
            bbox: b.bbox,
            source_text: b.raw_text.clone(),
            detected_language: b.detected_language.clone(),
            translated_ru: ru,
        })
        .collect();

    // Test PNG, JPEG, WebP decoding -> valid PNG output
    for fmt in [ImageFormat::Png, ImageFormat::Jpeg, ImageFormat::WebP] {
        let encoded = encode_rgba(&orig, fmt);
        let out_png = render_translated_page(&encoded, &ocr_page, &t_bubbles).unwrap();
        assert!(out_png.starts_with(b"\x89PNG\r\n\x1a\n"));
        let decoded = image::load_from_memory(&out_png).unwrap().to_rgba8();
        assert_eq!(decoded.dimensions(), (w, h));
    }

    // Strict pixel assertions on lossless PNG input
    let png_in = encode_rgba(&orig, ImageFormat::Png);
    let out_png = render_translated_page(&png_in, &ocr_page, &t_bubbles).unwrap();
    let out_img = image::load_from_memory(&out_png).unwrap().to_rgba8();

    // Outside all 3 bboxes must be 100% unchanged
    for y in 0..h {
        for x in 0..w {
            let in_b0 = x >= 20 && x < 240 && y >= 20 && y < 180;
            let in_b1 = x >= 20 && x < 240 && y >= 220 && y < 380;
            let in_b2 = x >= 340 && x < 430 && y >= 60 && y < 410;
            if !in_b0 && !in_b1 && !in_b2 {
                assert_eq!(
                    out_img.get_pixel(x, y),
                    orig.get_pixel(x, y),
                    "outside pixel ({x},{y}) was mutated"
                );
            }
        }
    }

    // Dark ink present inside light bubble 0 and narrow bubble 2; light ink inside dark bubble 1
    let count_dark_ink = |bx: u32, by: u32, bw: u32, bh: u32| -> usize {
        let mut c = 0;
        for y in (by + 6)..(by + bh - 6) {
            for x in (bx + 6)..(bx + bw - 6) {
                let p = out_img.get_pixel(x, y);
                if p[0] < 120 && p[1] < 120 && p[2] < 120 {
                    c += 1;
                }
            }
        }
        c
    };
    let count_light_ink = |bx: u32, by: u32, bw: u32, bh: u32| -> usize {
        let mut c = 0;
        for y in (by + 6)..(by + bh - 6) {
            for x in (bx + 6)..(bx + bw - 6) {
                let p = out_img.get_pixel(x, y);
                if p[0] > 200 && p[1] > 200 && p[2] > 200 {
                    c += 1;
                }
            }
        }
        c
    };

    assert!(count_dark_ink(20, 20, 220, 160) >= 25);
    assert!(count_light_ink(20, 220, 220, 160) >= 25);
    assert!(count_dark_ink(340, 60, 90, 350) >= 25);

    // Grayscale L8 + zero-bubbles smoke check
    let gray = GrayImage::from_pixel(100, 100, Luma([200]));
    let mut gray_bytes = Vec::new();
    DynamicImage::ImageLuma8(gray)
        .write_to(&mut Cursor::new(&mut gray_bytes), ImageFormat::Png)
        .unwrap();
    let empty_ocr = OcrPageResult {
        page_index: 0,
        dominant_language: DetectedLanguage::Auto,
        reading_direction: ReadingDirection::ComicLtr,
        bubbles: Vec::new(),
        text_mask: None,
        mask_width: 100,
        mask_height: 100,
    };
    let gray_out = render_translated_page(&gray_bytes, &empty_ocr, &[]).unwrap();
    assert!(gray_out.starts_with(b"\x89PNG\r\n\x1a\n"));
    assert!(matches!(
        render_translated_page(&[], &empty_ocr, &[]),
        Err(AppError::Render(RenderError::Image(_)))
    ));
}

#[test]
fn integration_llama_server_missing_asset_and_cli_flag_smoke_probe() {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let temp_root = std::env::temp_dir().join(format!("lmt_it_llama_{}_{}", std::process::id(), nanos));
    std::fs::create_dir_all(&temp_root).unwrap();

    let mut cfg = AppConfig::from_base_dir(temp_root.clone());
    cfg.llama_server_path = Some(temp_root.join("missing-llama-server.exe"));
    let res = LlamaServerConfig::from_runtime(&cfg);
    assert!(matches!(
        res,
        Err(AppError::Runtime(RuntimeError::MissingAsset { .. }))
    ));

    let rm = RuntimeManager::new(cfg);
    if let Some(llama_exe) = rm.discover_llama_server() {
        let output = Command::new(&llama_exe)
            .arg("--help")
            .output()
            .expect("discovered llama-server.exe should execute --help");
        assert!(output.status.success());
        let combined = format!(
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        for flag in ["--host", "--port", "--model", "--ctx-size", "--no-webui"] {
            assert!(
                combined.contains(flag),
                "expected llama-server --help to expose {flag}"
            );
        }
    }

    let _ = std::fs::remove_dir_all(&temp_root);
}

#[tokio::test]
async fn integration_poisoned_proxy_env_is_bypassed_via_no_proxy() {
    struct ProxyEnvGuard {
        _lock: std::sync::MutexGuard<'static, ()>,
        saved: Vec<(&'static str, Option<std::ffi::OsString>)>,
    }

    impl Drop for ProxyEnvGuard {
        fn drop(&mut self) {
            for (key, val) in self.saved.drain(..) {
                unsafe {
                    match val {
                        Some(v) => std::env::set_var(key, v),
                        None => std::env::remove_var(key),
                    }
                }
            }
        }
    }

    const PROXY_KEYS: [&str; 8] = [
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "NO_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
        "no_proxy",
    ];

    let lock = PROXY_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let saved = PROXY_KEYS
        .iter()
        .map(|&k| (k, std::env::var_os(k)))
        .collect();
    let _guard = ProxyEnvGuard { _lock: lock, saved };

    unsafe {
        std::env::set_var("HTTP_PROXY", "http://127.0.0.1:9");
        std::env::set_var("HTTPS_PROXY", "http://127.0.0.1:9");
        std::env::set_var("ALL_PROXY", "http://127.0.0.1:9");
        std::env::set_var("http_proxy", "http://127.0.0.1:9");
        std::env::set_var("https_proxy", "http://127.0.0.1:9");
        std::env::set_var("all_proxy", "http://127.0.0.1:9");
        std::env::remove_var("NO_PROXY");
        std::env::remove_var("no_proxy");
    }

    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "choices": [{
                "message": {
                    "content": r#"{"translations":[{"id":0,"ru":"Привет!"}]}"#
                }
            }]
        })))
        .mount(&server)
        .await;

    let client = LlamaCppClient::new(server.uri(), 30).unwrap();
    let res = client
        .translate_page_bubbles(
            &[make_bubble(
                0,
                0.0,
                0.0,
                120.0,
                80.0,
                "こんにちは！",
                DetectedLanguage::Japanese,
            )],
            DetectedLanguage::Japanese,
        )
        .await;

    assert_eq!(res.unwrap(), vec!["Привет!".to_string()]);
}
