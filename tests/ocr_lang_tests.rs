use std::path::{Path, PathBuf};
use std::sync::{Arc, Barrier};

use link_manga_translator::core::config::AppConfig;
use link_manga_translator::core::error::{AppError, OcrError};
use link_manga_translator::core::types::{
    BoundingBox, DetectedLanguage, OcrBubble, OcrPageResult, ReadingDirection,
};
use link_manga_translator::ocr::grouping::{
    DetectedBlock, DetectedLine, GroupedBubble, classify_is_vertical,
    determine_reading_direction, group_lines_into_bubbles, sort_bubbles_in_reading_order,
};
use link_manga_translator::ocr::lang_detect::{
    LangDetector, aggregate_dominant_language, analyze_script, classify_text,
    is_spurious_dot_noise,
};
use link_manga_translator::ocr::win_ocr::{FastEnglishOcr, NoopWinOcr, probe_win_ocr_status};
use link_manga_translator::ocr::{DefaultOcrPipeline, OcrPipeline};

fn bb(x: f32, y: f32, width: f32, height: f32) -> BoundingBox {
    BoundingBox {
        x,
        y,
        width,
        height,
    }
}

#[test]
fn grouping_assigns_multiline_columns_into_single_bubbles_ja_manga_02() {
    let blocks = vec![
        DetectedBlock {
            bbox: bb(600.0, 110.0, 240.0, 300.0),
            score: 0.96,
        },
        DetectedBlock {
            bbox: bb(90.0, 190.0, 240.0, 300.0),
            score: 0.94,
        },
    ];
    let lines = vec![
        DetectedLine {
            bbox: bb(630.0, 140.0, 36.0, 230.0),
            score: 0.90,
        },
        DetectedLine {
            bbox: bb(695.0, 140.0, 36.0, 230.0),
            score: 0.91,
        },
        DetectedLine {
            bbox: bb(760.0, 140.0, 36.0, 230.0),
            score: 0.92,
        },
        DetectedLine {
            bbox: bb(120.0, 220.0, 36.0, 230.0),
            score: 0.89,
        },
        DetectedLine {
            bbox: bb(185.0, 220.0, 36.0, 230.0),
            score: 0.90,
        },
        DetectedLine {
            bbox: bb(250.0, 220.0, 36.0, 230.0),
            score: 0.91,
        },
    ];

    let mut grouped = group_lines_into_bubbles(&blocks, &lines, 1000, 1400);
    assert_eq!(grouped.len(), 2);
    sort_bubbles_in_reading_order(&mut grouped, ReadingDirection::MangaRtl);

    assert!(grouped[0].bbox.x > grouped[1].bbox.x);
    assert!(grouped[0].is_vertical);
    assert!(grouped[1].is_vertical);
    assert_eq!(grouped[0].line_boxes.len(), 3);
    assert_eq!(grouped[1].line_boxes.len(), 3);
    assert!(grouped[0].line_boxes[0].x > grouped[0].line_boxes[1].x);
    assert!(grouped[0].line_boxes[1].x > grouped[0].line_boxes[2].x);
}

#[test]
fn grouping_mixed_en_tall_horizontal_bubble_is_not_vertical() {
    let bubble_bbox = bb(670.0, 95.0, 210.0, 410.0);
    let line_boxes = vec![
        bb(685.0, 120.0, 180.0, 32.0),
        bb(685.0, 172.0, 110.0, 32.0),
        bb(685.0, 224.0, 175.0, 32.0),
        bb(685.0, 276.0, 130.0, 32.0),
    ];
    assert!(!classify_is_vertical(&bubble_bbox, &line_boxes));

    let blocks = vec![DetectedBlock {
        bbox: bubble_bbox,
        score: 0.92,
    }];
    let lines: Vec<DetectedLine> = line_boxes
        .iter()
        .map(|&bbox| DetectedLine { bbox, score: 0.90 })
        .collect();
    let grouped = group_lines_into_bubbles(&blocks, &lines, 1000, 1400);
    assert_eq!(grouped.len(), 1);
    assert!(!grouped[0].is_vertical);
}

#[test]
fn grouping_drops_empty_blk_boxes_for_textless_art() {
    let blocks = vec![
        DetectedBlock {
            bbox: bb(100.0, 100.0, 240.0, 200.0),
            score: 0.85,
        },
        DetectedBlock {
            bbox: bb(550.0, 400.0, 220.0, 260.0),
            score: 0.78,
        },
    ];
    let grouped = group_lines_into_bubbles(&blocks, &[], 1000, 1400);
    assert!(grouped.is_empty());
}

#[test]
fn grouping_clusters_orphan_det_lines_without_overmerging_dense10() {
    // 2 cols x 5 rows = 10 bubbles separated by >= 70px horizontal and >= 90px vertical gaps
    let mut lines = Vec::new();
    for row in 0..5 {
        for col in 0..2 {
            let x = 80.0 + (col as f32) * 470.0;
            let y = 70.0 + (row as f32) * 260.0;
            lines.push(DetectedLine {
                bbox: bb(x, y, 240.0, 26.0),
                score: 0.92,
            });
            lines.push(DetectedLine {
                bbox: bb(x + 10.0, y + 36.0, 210.0, 26.0),
                score: 0.91,
            });
        }
    }

    let mut grouped = group_lines_into_bubbles(&[], &lines, 1000, 1500);
    assert_eq!(grouped.len(), 10);
    sort_bubbles_in_reading_order(&mut grouped, ReadingDirection::ComicLtr);
    for (idx, b) in grouped.iter().enumerate() {
        assert_eq!(b.id, idx);
        assert_eq!(b.line_boxes.len(), 2);
        assert!(!b.is_vertical);
    }
    assert!(grouped[0].bbox.x < grouped[1].bbox.x);
    assert!(grouped[0].bbox.y < grouped[2].bbox.y);
}

#[test]
fn grouping_band_clustering_handles_rtl_y_jitter_and_tall_webtoon() {
    // Side-by-side manga bubbles where left bubble starts 10px higher than right bubble
    let mut manga_bubbles = vec![
        GroupedBubble {
            id: 0,
            bbox: bb(110.0, 135.0, 200.0, 220.0),
            is_vertical: true,
            line_boxes: vec![],
            confidence: 0.95,
        },
        GroupedBubble {
            id: 1,
            bbox: bb(640.0, 145.0, 200.0, 220.0),
            is_vertical: true,
            line_boxes: vec![],
            confidence: 0.96,
        },
    ];
    sort_bubbles_in_reading_order(&mut manga_bubbles, ReadingDirection::MangaRtl);
    assert!(manga_bubbles[0].bbox.x > manga_bubbles[1].bbox.x);
    assert_eq!(manga_bubbles[0].id, 0);
    assert_eq!(manga_bubbles[1].id, 1);

    // Tall 800x4200 webtoon -> strict top-to-bottom order
    let mut webtoon = vec![
        GroupedBubble {
            id: 0,
            bbox: bb(200.0, 3200.0, 360.0, 160.0),
            is_vertical: false,
            line_boxes: vec![],
            confidence: 0.9,
        },
        GroupedBubble {
            id: 1,
            bbox: bb(150.0, 300.0, 380.0, 160.0),
            is_vertical: false,
            line_boxes: vec![],
            confidence: 0.9,
        },
        GroupedBubble {
            id: 2,
            bbox: bb(250.0, 1750.0, 350.0, 160.0),
            is_vertical: false,
            line_boxes: vec![],
            confidence: 0.9,
        },
    ];
    sort_bubbles_in_reading_order(&mut webtoon, ReadingDirection::ComicLtr);
    let ys: Vec<f32> = webtoon.iter().map(|b| b.bbox.y).collect();
    assert_eq!(ys, vec![300.0, 1750.0, 3200.0]);
}

#[test]
fn lang_detect_script_rules_and_lingua_disambiguation() {
    let detector = LangDetector::new();

    assert_eq!(
        classify_text(&detector, "お待たせ！準備はいい？", false).0,
        DetectedLanguage::Japanese
    );
    assert_eq!(
        classify_text(&detector, "First, check the roof!", false).0,
        DetectedLanguage::English
    );
    assert_eq!(
        classify_text(&detector, "EXIT\nSECTOR 7", false).0,
        DetectedLanguage::English
    );
    assert_eq!(
        classify_text(&detector, "잠깐만요! 아직 준비가 안 됐어요!", false).0,
        DetectedLanguage::Korean
    );
    assert_eq!(
        classify_text(&detector, "等一下！前面有危险！", false).0,
        DetectedLanguage::Chinese
    );
    assert_eq!(
        classify_text(&detector, "Привет! Всё готово!", false).0,
        DetectedLanguage::Russian
    );
}

#[test]
fn lang_detect_kanji_only_kana_consensus_resolves_japanese() {
    let detector = LangDetector::new();
    let texts = ["ちょっと待て！", "嘘！", "後ろを確認してみよう！"];
    let page_has_kana = texts.iter().any(|t| {
        let c = analyze_script(t);
        c.hiragana + c.katakana > 0
    });
    assert!(page_has_kana);
    assert_eq!(
        classify_text(&detector, texts[1], page_has_kana).0,
        DetectedLanguage::Japanese
    );

    // Without Kana on the page, pure-Han resolves to Chinese
    assert_eq!(
        classify_text(&detector, "我们必须马上离开这里。", false).0,
        DetectedLanguage::Chinese
    );
}

#[test]
fn lang_detect_mixed_ja_en_preserves_per_bubble_languages() {
    let detector = LangDetector::new();
    let b0 = "ちょっと待て！";
    let b1 = "EXIT\nSECTOR 7";
    let b2 = "急いで逃げろ！";

    let page_has_kana = true;
    let l0 = classify_text(&detector, b0, page_has_kana);
    let l1 = classify_text(&detector, b1, page_has_kana);
    let l2 = classify_text(&detector, b2, page_has_kana);
    assert_eq!(l0.0, DetectedLanguage::Japanese);
    assert_eq!(l1.0, DetectedLanguage::English);
    assert_eq!(l2.0, DetectedLanguage::Japanese);

    let dom = aggregate_dominant_language(&[
        (l0.0.clone(), analyze_script(b0).total_letters, 0.98),
        (l1.0.clone(), analyze_script(b1).total_letters, 0.97),
        (l2.0.clone(), analyze_script(b2).total_letters, 0.96),
    ]);
    assert_eq!(dom, DetectedLanguage::Japanese);

    let dummy_bubbles = vec![
        OcrBubble {
            id: 0,
            bbox: bb(660.0, 90.0, 120.0, 200.0),
            is_vertical: true,
            raw_text: b0.into(),
            detected_language: l0.0,
            confidence: 0.98,
            line_boxes: vec![],
        },
        OcrBubble {
            id: 1,
            bbox: bb(90.0, 140.0, 180.0, 90.0),
            is_vertical: false,
            raw_text: b1.into(),
            detected_language: l1.0,
            confidence: 0.97,
            line_boxes: vec![],
        },
    ];
    assert_eq!(
        determine_reading_direction(&dom, &dummy_bubbles),
        ReadingDirection::MangaRtl
    );
}

#[test]
fn lang_detect_punct_only_and_empty_page_fallbacks() {
    let detector = LangDetector::new();
    assert_eq!(
        classify_text(&detector, "！？", true).0,
        DetectedLanguage::Auto
    );
    assert_eq!(
        aggregate_dominant_language(&[(DetectedLanguage::Auto, 0, 0.9)]),
        DetectedLanguage::Auto
    );
}

#[test]
fn ocr_pipeline_missing_models_returns_clean_error_with_empty_lmt_models_dir() {
    let temp_dir = std::env::temp_dir().join(format!(
        "lmt_ocr_lang_test_empty_{}_{}",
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
        .expect("empty LMT_MODELS_DIR must fail cleanly");
    assert!(
        matches!(err, AppError::Ocr(OcrError::ModelMissing(_))),
        "expected ModelMissing, got {err:?}"
    );
    let _ = std::fs::remove_dir_all(&temp_dir);
}

#[test]
fn ocr_pipeline_corrupt_image_bytes_returns_image_decode_error() {
    let cfg = AppConfig::from_base_dir(std::env::temp_dir().join("lmt_unused_ocr_dir"));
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
fn win_ocr_status_and_noop_are_clean() {
    let status = probe_win_ocr_status();
    assert!(!status.available);
    let noop = NoopWinOcr;
    let img = image::DynamicImage::new_rgb8(8, 8);
    assert!(noop.try_recognize_en(&img).is_none());
}

#[test]
fn grouping_and_noise_filters_match_remediation_contracts() {
    // Chinese 1 vertical + 1 horizontal tie -> ComicLtr
    let vert = OcrBubble {
        id: 0,
        bbox: bb(660.0, 100.0, 230.0, 370.0),
        is_vertical: true,
        raw_text: "小心机关".into(),
        detected_language: DetectedLanguage::Chinese,
        confidence: 0.95,
        line_boxes: vec![],
    };
    let horiz = OcrBubble {
        id: 1,
        bbox: bb(100.0, 820.0, 420.0, 200.0),
        is_vertical: false,
        raw_text: "请保持安静".into(),
        detected_language: DetectedLanguage::Chinese,
        confidence: 0.92,
        line_boxes: vec![],
    };
    assert_eq!(
        determine_reading_direction(&DetectedLanguage::Chinese, &[vert, horiz]),
        ReadingDirection::ComicLtr
    );

    // Low-confidence orphan det line (0.539) dropped, high-confidence (0.85) retained
    let grouped = group_lines_into_bubbles(
        &[],
        &[
            DetectedLine {
                bbox: bb(478.0, 921.0, 77.0, 123.0),
                score: 0.539,
            },
            DetectedLine {
                bbox: bb(100.0, 120.0, 200.0, 30.0),
                score: 0.85,
            },
        ],
        900,
        1200,
    );
    assert_eq!(grouped.len(), 1);

    // Dot-noise vs meaningful punctuation
    assert!(is_spurious_dot_noise("．．．"));
    assert!(!is_spurious_dot_noise("！？"));
}

#[test]
fn lazy_pipeline_is_thread_safe_under_barrier_on_missing_models() {
    let temp_dir = std::env::temp_dir().join(format!(
        "lmt_ocr_conc_missing_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&temp_dir).unwrap();
    let pipeline = Arc::new(DefaultOcrPipeline::lazy(AppConfig::from_base_dir(
        temp_dir.clone(),
    )));

    // Minimal valid 2x2 PNG
    let img = image::DynamicImage::new_rgb8(2, 2);
    let mut png_bytes = Vec::new();
    img.write_to(&mut std::io::Cursor::new(&mut png_bytes), image::ImageFormat::Png)
        .unwrap();

    let barrier = Arc::new(Barrier::new(4));
    let mut handles = Vec::new();
    for tid in 0..4 {
        let p = Arc::clone(&pipeline);
        let b = Arc::clone(&barrier);
        let bytes = png_bytes.clone();
        handles.push(std::thread::spawn(move || {
            b.wait();
            let err = p
                .process_page(tid, &bytes, DetectedLanguage::Auto)
                .unwrap_err();
            assert!(matches!(err, AppError::Ocr(OcrError::ModelMissing(_))));
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    let _ = std::fs::remove_dir_all(&temp_dir);
}

fn char_levenshtein(a: &str, b: &str) -> usize {
    let va: Vec<char> = a.chars().collect();
    let vb: Vec<char> = b.chars().collect();
    let mut dp: Vec<usize> = (0..=vb.len()).collect();
    for (i, &ca) in va.iter().enumerate() {
        let mut ndp = Vec::with_capacity(vb.len() + 1);
        ndp.push(i + 1);
        for (j, &cb) in vb.iter().enumerate() {
            let cost = if ca == cb { 0 } else { 1 };
            let best = (ndp[j] + 1).min(dp[j + 1] + 1).min(dp[j] + cost);
            ndp.push(best);
        }
        dp = ndp;
    }
    dp[vb.len()]
}

fn assert_mask_valid_and_active(res: &OcrPageResult, exp_w: u32, exp_h: u32) {
    assert_eq!(res.mask_width, exp_w);
    assert_eq!(res.mask_height, exp_h);
    let mask = res
        .text_mask
        .as_ref()
        .expect("OcrPageResult must contain text_mask");
    assert_eq!(mask.len(), (exp_w as usize) * (exp_h as usize));
    if !res.bubbles.is_empty() {
        let has_active_inside = res.bubbles.iter().any(|b| {
            let x1 = (b.bbox.x.floor() as i32).clamp(0, exp_w as i32) as u32;
            let y1 = (b.bbox.y.floor() as i32).clamp(0, exp_h as i32) as u32;
            let x2 = ((b.bbox.x + b.bbox.width).ceil() as i32).clamp(0, exp_w as i32) as u32;
            let y2 = ((b.bbox.y + b.bbox.height).ceil() as i32).clamp(0, exp_h as i32) as u32;
            let mut active = 0usize;
            for y in y1..y2 {
                let row = (y as usize) * (exp_w as usize);
                for x in x1..x2 {
                    if mask[row + x as usize] > 0 {
                        active += 1;
                    }
                }
            }
            active > 0
        });
        assert!(
            has_active_inside,
            "expected active text_mask pixels inside detected bubbles"
        );
    }
}

#[test]
#[ignore = "Requires cached local ONNX models in %LOCALAPPDATA%\\link_manga_translator"]
fn real_onnx_auto_detect_and_grouping_fixtures() {
    let pipeline = DefaultOcrPipeline::from_env().expect("cached ONNX OCR models should load");
    let fixtures_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("e2e_tests/fixtures");

    let run = |name: &str, hint: DetectedLanguage| {
        let path = fixtures_dir.join(name);
        let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("read {name}: {e}"));
        let res = pipeline
            .process_page(0, &bytes, hint)
            .unwrap_or_else(|e| panic!("OCR failed on {name}: {e}"));
        eprintln!(
            "[OCR] {name}: dom={} dir={:?} bubbles={}",
            res.dominant_language,
            res.reading_direction,
            res.bubbles.len()
        );
        for b in &res.bubbles {
            eprintln!(
                "   #{} ({:.0},{:.0},{:.0}x{:.0}) vert={} lang={} conf={:.3} text={:?}",
                b.id,
                b.bbox.x,
                b.bbox.y,
                b.bbox.width,
                b.bbox.height,
                b.is_vertical,
                b.detected_language,
                b.confidence,
                b.raw_text
            );
        }
        res
    };

    // Japanese vertical & horizontal
    let ja1 = run("ja_manga_01.png", DetectedLanguage::Auto);
    assert_eq!(ja1.dominant_language, DetectedLanguage::Japanese);
    assert_eq!(ja1.reading_direction, ReadingDirection::MangaRtl);
    assert_eq!(ja1.bubbles.len(), 2);
    assert_mask_valid_and_active(&ja1, 1000, 1400);
    assert!(ja1.bubbles[0].raw_text.contains("初めまして"));
    assert!(ja1.bubbles[1].raw_text.contains("出発"));

    let ja2 = run("ja_manga_02.png", DetectedLanguage::Auto);
    assert_eq!(ja2.dominant_language, DetectedLanguage::Japanese);
    assert_eq!(ja2.reading_direction, ReadingDirection::MangaRtl);
    assert!((1..=4).contains(&ja2.bubbles.len()));
    assert!(ja2.bubbles[0].bbox.x > ja2.bubbles[1].bbox.x);
    assert_mask_valid_and_active(&ja2, 1000, 1400);

    let ja_h = run("ja_horiz_01.png", DetectedLanguage::Auto);
    assert_eq!(ja_h.dominant_language, DetectedLanguage::Japanese);
    assert_eq!(ja_h.reading_direction, ReadingDirection::MangaRtl);
    assert_eq!(ja_h.bubbles.len(), 2);
    assert_mask_valid_and_active(&ja_h, 1000, 1400);
    assert!(ja_h.bubbles[0].raw_text.contains("早く逃げて"));

    // English comic + tall horizontal bubble in mixed_en_01
    let en1 = run("en_comic_01.png", DetectedLanguage::Auto);
    assert_eq!(en1.dominant_language, DetectedLanguage::English);
    assert_eq!(en1.reading_direction, ReadingDirection::ComicLtr);
    assert!(en1.bubbles.len() >= 2);
    assert_mask_valid_and_active(&en1, 1000, 1400);
    assert!(en1.bubbles.iter().any(|b| b.raw_text.contains("roof")));

    let mix_en = run("mixed_en_01.png", DetectedLanguage::Auto);
    assert_eq!(mix_en.dominant_language, DetectedLanguage::English);
    assert_eq!(mix_en.reading_direction, ReadingDirection::ComicLtr);
    assert!(mix_en.bubbles.iter().all(|b| !b.is_vertical));
    assert_mask_valid_and_active(&mix_en, 1000, 1400);
    assert!(mix_en.bubbles.iter().any(|b| b.raw_text.contains("SECTOR")));

    // Korean webtoon + horiz + tall 800x4200
    let ko1 = run("ko_webtoon_01.png", DetectedLanguage::Auto);
    assert_eq!(ko1.dominant_language, DetectedLanguage::Korean);
    assert_eq!(ko1.reading_direction, ReadingDirection::ComicLtr);
    assert_eq!(ko1.bubbles.len(), 2);
    assert_mask_valid_and_active(&ko1, 800, 2000);
    assert!(ko1.bubbles[0].raw_text.contains("잠깐만요"));

    let ko_h = run("ko_horiz_01.png", DetectedLanguage::Auto);
    assert_eq!(ko_h.dominant_language, DetectedLanguage::Korean);
    assert_eq!(ko_h.bubbles.len(), 2);
    assert_mask_valid_and_active(&ko_h, 1000, 1400);
    assert!(ko_h.bubbles[0].raw_text.contains("도서관"));

    let tall = run("edge_tall_800x4200.png", DetectedLanguage::Auto);
    assert_eq!(tall.dominant_language, DetectedLanguage::Korean);
    assert!(tall.bubbles.len() >= 2);
    let ys: Vec<f32> = tall.bubbles.iter().map(|b| b.bbox.y).collect();
    let mut sorted_ys = ys.clone();
    sorted_ys.sort_by(|a, b| a.partial_cmp(b).unwrap());
    assert_eq!(ys, sorted_ys);
    assert_mask_valid_and_active(&tall, 800, 4200);

    // Chinese manhua + vertical
    let zh1 = run("zh_manhua_01.png", DetectedLanguage::Auto);
    assert_eq!(zh1.dominant_language, DetectedLanguage::Chinese);
    assert_eq!(zh1.reading_direction, ReadingDirection::ComicLtr);
    assert_eq!(zh1.bubbles.len(), 2);
    assert_mask_valid_and_active(&zh1, 1000, 1400);
    assert!(zh1.bubbles[0].raw_text.contains("危险"));

    let zh_v = run("zh_vert_01.png", DetectedLanguage::Auto);
    assert_eq!(zh_v.dominant_language, DetectedLanguage::Chinese);
    assert_eq!(zh_v.reading_direction, ReadingDirection::MangaRtl);
    assert_eq!(zh_v.bubbles.len(), 2);
    assert_mask_valid_and_active(&zh_v, 1000, 1400);
    assert!(zh_v.bubbles[0].raw_text.contains("暴风雨"));

    // Mixed JA/EN & Kanji-only Kana consensus
    let mix_je = run("mixed_ja_en_01.png", DetectedLanguage::Auto);
    assert_eq!(mix_je.dominant_language, DetectedLanguage::Japanese);
    assert_eq!(mix_je.reading_direction, ReadingDirection::MangaRtl);
    assert!(mix_je.bubbles.len() >= 2);
    assert!(
        mix_je
            .bubbles
            .iter()
            .any(|b| b.detected_language == DetectedLanguage::English && b.raw_text.contains("EXIT")),
        "expected per-bubble English override in mixed_ja_en_01.png"
    );
    assert_mask_valid_and_active(&mix_je, 1000, 1400);

    let kanji = run("kanji_only_cons_ja.png", DetectedLanguage::Auto);
    assert_eq!(kanji.dominant_language, DetectedLanguage::Japanese);
    assert_eq!(kanji.bubbles.len(), 3);
    assert!(
        kanji
            .bubbles
            .iter()
            .all(|b| b.detected_language == DetectedLanguage::Japanese),
        "pure-Kanji bubble must resolve to Japanese via Kana consensus"
    );
    assert!(kanji.bubbles.iter().any(|b| b.raw_text.contains("嘘")));
    assert_mask_valid_and_active(&kanji, 1000, 1400);

    // Edge cases: textless, tiny, small, dense10, punct_only, special_utf8, screentone, webp, jpg
    let art = run("art_only_notext.png", DetectedLanguage::Auto);
    assert_eq!(art.bubbles.len(), 0);
    assert_mask_valid_and_active(&art, 1000, 1400);

    let tiny = run("edge_tiny_64x64.png", DetectedLanguage::Auto);
    assert_eq!(tiny.bubbles.len(), 0);
    assert_mask_valid_and_active(&tiny, 64, 64);

    let small = run("edge_small_240x320.png", DetectedLanguage::Auto);
    assert_eq!(small.dominant_language, DetectedLanguage::English);
    assert_eq!(
        small.bubbles.len(),
        1,
        "edge_small_240x320.png must not emit silhouette dot-noise false positives"
    );
    assert!(small.bubbles[0].raw_text.contains("Stop"));
    assert_mask_valid_and_active(&small, 240, 320);

    let dense = run("edge_dense10.png", DetectedLanguage::Auto);
    assert!(dense.bubbles.len() >= 8);
    assert_mask_valid_and_active(&dense, 1000, 1500);

    let punct = run("edge_punct_only.png", DetectedLanguage::Auto);
    assert_eq!(punct.dominant_language, DetectedLanguage::Japanese);
    assert_eq!(punct.bubbles.len(), 2);
    assert!(
        punct
            .bubbles
            .iter()
            .all(|b| b.detected_language == DetectedLanguage::Japanese)
    );
    assert!(punct.bubbles.iter().any(|b| b.raw_text.contains("！？")));
    assert_mask_valid_and_active(&punct, 900, 1200);

    let utf8 = run("edge_special_utf8.png", DetectedLanguage::Auto);
    assert_eq!(utf8.dominant_language, DetectedLanguage::Japanese);
    assert_eq!(utf8.bubbles.len(), 1);
    assert!(utf8.bubbles.iter().all(|b| !b.raw_text.contains('\u{FFFD}')));
    assert!(utf8.bubbles[0].raw_text.contains("２０２６"));
    assert_mask_valid_and_active(&utf8, 900, 1200);

    let en_vert = run("en_vertical_01.png", DetectedLanguage::Auto);
    assert_eq!(en_vert.dominant_language, DetectedLanguage::English);
    assert_eq!(en_vert.reading_direction, ReadingDirection::ComicLtr);
    assert!(en_vert.bubbles.len() >= 2);
    assert!(en_vert.bubbles.iter().all(|b| !b.is_vertical));
    assert_mask_valid_and_active(&en_vert, 800, 1600);

    let mix_ko = run("mixed_ko_en_01.png", DetectedLanguage::Auto);
    assert_eq!(mix_ko.dominant_language, DetectedLanguage::Korean);
    assert_eq!(mix_ko.reading_direction, ReadingDirection::ComicLtr);
    assert_eq!(mix_ko.bubbles.len(), 2);
    assert_mask_valid_and_active(&mix_ko, 1000, 1400);

    let mix_zh = run("mixed_zh_en_01.png", DetectedLanguage::Auto);
    assert_eq!(mix_zh.dominant_language, DetectedLanguage::Chinese);
    assert_eq!(mix_zh.reading_direction, ReadingDirection::ComicLtr);
    assert_eq!(mix_zh.bubbles.len(), 2);
    assert!(mix_zh.bubbles.iter().any(|b| b.raw_text.contains("小心")));
    assert_mask_valid_and_active(&mix_zh, 1000, 1400);

    let narrow = run("edge_narrow_long.png", DetectedLanguage::Auto);
    assert_eq!(narrow.dominant_language, DetectedLanguage::English);
    assert_eq!(narrow.bubbles.len(), 1);
    assert!(narrow.bubbles[0].raw_text.contains("Wait here"));
    assert_mask_valid_and_active(&narrow, 800, 1100);

    let screentone = run("edge_screentone.png", DetectedLanguage::Auto);
    assert_eq!(screentone.dominant_language, DetectedLanguage::Japanese);
    assert_eq!(
        screentone.bubbles.len(),
        1,
        "edge_screentone.png must not emit low-conf orphan silhouette false positives"
    );
    assert!(screentone.bubbles[0].raw_text.contains("静かに"));
    assert_mask_valid_and_active(&screentone, 900, 1200);

    let quotes = run("edge_quotes_nl.png", DetectedLanguage::Auto);
    assert_eq!(quotes.dominant_language, DetectedLanguage::English);
    assert_eq!(quotes.bubbles.len(), 1);
    assert!(quotes.bubbles[0].raw_text.contains("friend"));
    assert_mask_valid_and_active(&quotes, 900, 1200);

    let webp = run("edge_webp_ko.webp", DetectedLanguage::Auto);
    assert_eq!(webp.dominant_language, DetectedLanguage::Korean);
    assert_eq!(webp.bubbles.len(), 1);
    assert_mask_valid_and_active(&webp, 800, 1200);

    let jpg = run("edge_spread_2200x1100.jpg", DetectedLanguage::Auto);
    assert_eq!(jpg.bubbles.len(), 2);
    assert_mask_valid_and_active(&jpg, 2200, 1100);

    // Tier 4 realistic fixtures (assert CER / key substrings)
    let t4_ja = run("t4_ja_manga.png", DetectedLanguage::Auto);
    assert_eq!(t4_ja.dominant_language, DetectedLanguage::Japanese);
    assert_eq!(t4_ja.reading_direction, ReadingDirection::MangaRtl);
    assert_eq!(t4_ja.bubbles.len(), 2);
    assert!(char_levenshtein(&t4_ja.bubbles[0].raw_text, "お待たせ！もう準備できた？") <= 2);
    assert!(char_levenshtein(&t4_ja.bubbles[1].raw_text, "うん、今すぐ出発しよう！") <= 2);
    assert_mask_valid_and_active(&t4_ja, 1000, 1400);

    let t4_en = run("t4_en_comic.png", DetectedLanguage::Auto);
    assert_eq!(t4_en.dominant_language, DetectedLanguage::English);
    assert_eq!(t4_en.reading_direction, ReadingDirection::ComicLtr);
    assert_eq!(t4_en.bubbles.len(), 2);
    assert!(t4_en.bubbles[0].raw_text.contains("Watch out"));
    assert!(t4_en.bubbles[1].raw_text.contains("Grab my hand"));
    assert_mask_valid_and_active(&t4_en, 1000, 1400);

    let t4_ko = run("t4_ko_webtoon.png", DetectedLanguage::Auto);
    assert_eq!(t4_ko.dominant_language, DetectedLanguage::Korean);
    assert_eq!(t4_ko.reading_direction, ReadingDirection::ComicLtr);
    assert_eq!(t4_ko.bubbles.len(), 2);
    assert!(t4_ko.bubbles[0].raw_text.contains("던전"));
    assert!(t4_ko.bubbles[1].raw_text.contains("몬스터"));
    assert_mask_valid_and_active(&t4_ko, 800, 2000);

    let t4_zh = run("t4_zh_manhua.png", DetectedLanguage::Auto);
    assert_eq!(t4_zh.dominant_language, DetectedLanguage::Chinese);
    assert_eq!(t4_zh.reading_direction, ReadingDirection::ComicLtr);
    assert_eq!(t4_zh.bubbles.len(), 2);
    assert!(char_levenshtein(&t4_zh.bubbles[0].raw_text, "我们必须马上离开这里！") <= 2);
    assert!(char_levenshtein(&t4_zh.bubbles[1].raw_text, "太晚了，他们已经包围过来了。") <= 3);
    assert_mask_valid_and_active(&t4_zh, 1000, 1400);
}

#[test]
#[ignore = "Requires cached local ONNX models in %LOCALAPPDATA%\\link_manga_translator"]
fn real_onnx_concurrent_lazy_pipeline_across_threads() {
    let cfg = AppConfig::load_or_default().expect("load default AppConfig");
    let fixtures_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("e2e_tests/fixtures");
    let files = [
        ("t4_ja_manga.png", DetectedLanguage::Japanese),
        ("t4_en_comic.png", DetectedLanguage::English),
        ("t4_ko_webtoon.png", DetectedLanguage::Korean),
        ("t4_zh_manhua.png", DetectedLanguage::Chinese),
        ("mixed_ja_en_01.png", DetectedLanguage::Japanese),
        ("edge_tall_800x4200.png", DetectedLanguage::Korean),
    ];

    // Sequential baseline
    let baseline_pipe = DefaultOcrPipeline::new(cfg.clone()).expect("load baseline pipeline");
    let mut expected: Vec<(String, DetectedLanguage, ReadingDirection, Vec<String>)> = Vec::new();
    for (fname, exp_lang) in &files {
        let bytes = std::fs::read(fixtures_dir.join(fname)).unwrap();
        let res = baseline_pipe
            .process_page(0, &bytes, DetectedLanguage::Auto)
            .unwrap();
        assert_eq!(&res.dominant_language, exp_lang);
        let texts: Vec<String> = res.bubbles.iter().map(|b| b.raw_text.clone()).collect();
        expected.push((
            (*fname).to_string(),
            res.dominant_language,
            res.reading_direction,
            texts,
        ));
    }
    drop(baseline_pipe);

    // Concurrent Barrier-synchronized Arc<DefaultOcrPipeline::lazy>
    let lazy_pipe = Arc::new(DefaultOcrPipeline::lazy(cfg));
    let barrier = Arc::new(Barrier::new(files.len()));
    let mut handles = Vec::new();

    for (idx, (fname, _)) in files.iter().enumerate() {
        let pipe = Arc::clone(&lazy_pipe);
        let bar = Arc::clone(&barrier);
        let bytes = std::fs::read(fixtures_dir.join(fname)).unwrap();
        let exp = expected[idx].clone();
        handles.push(std::thread::spawn(move || {
            bar.wait();
            for round in 0..2 {
                let res = pipe
                    .process_page(round, &bytes, DetectedLanguage::Auto)
                    .unwrap_or_else(|e| panic!("concurrent OCR failed on {}: {e}", exp.0));
                assert_eq!(res.dominant_language, exp.1, "file {} round {round}", exp.0);
                assert_eq!(res.reading_direction, exp.2, "file {} round {round}", exp.0);
                let got_texts: Vec<String> =
                    res.bubbles.iter().map(|b| b.raw_text.clone()).collect();
                assert_eq!(got_texts, exp.3, "file {} round {round}", exp.0);
            }
        }));
    }

    for h in handles {
        h.join().expect("worker thread must not panic");
    }
}

fn copy_dir_recursive_excluding(src: &Path, dst: &Path, skip_subdir: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(dst)?;
    for entry in std::fs::read_dir(src)? {
        let entry = entry?;
        let path = entry.path();
        if path == skip_subdir {
            continue;
        }
        let target = dst.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            copy_dir_recursive_excluding(&path, &target, skip_subdir)?;
        } else {
            std::fs::copy(&path, &target)?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "Requires cached local ONNX models in %LOCALAPPDATA%\\link_manga_translator"]
fn real_onnx_chinese_fallback_without_ppocr_v5_zh() {
    let base_cfg = AppConfig::load_or_default().expect("load default AppConfig");
    let src_ocr_models = base_cfg.models_dir.join("ocr");
    let temp_base: PathBuf = std::env::temp_dir().join(format!(
        "lmt_no_zh_test_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let dst_ocr_models = temp_base.join("models").join("ocr");
    let skip_zh = src_ocr_models.join("ppocr_v5").join("zh");
    copy_dir_recursive_excluding(&src_ocr_models, &dst_ocr_models, &skip_zh)
        .expect("copy cached OCR models without ppocr_v5/zh");

    let cfg = AppConfig::from_base_dir(temp_base.clone());
    let pipeline = DefaultOcrPipeline::new(cfg).expect("pipeline should load without ppocr_v5/zh");
    let fixtures_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("e2e_tests/fixtures");

    let cases: [(&str, ReadingDirection, [&str; 2]); 7] = [
        (
            "zh_manhua_01.png",
            ReadingDirection::ComicLtr,
            ["等一下！前面有危险！", "我们必须马上离开这里。"],
        ),
        (
            "zh_vert_01.png",
            ReadingDirection::MangaRtl,
            ["大家注意暴风雨就要来临了！", "快点进屋关好窗户！"],
        ),
        (
            "mixed_zh_en_01.png",
            ReadingDirection::ComicLtr,
            ["小心机关别踩到了！", "请保持安静并迅速前进。"],
        ),
        (
            "t4_zh_manhua.png",
            ReadingDirection::ComicLtr,
            ["我们必须马上离开这里！", "太晚了，他们已经包围过来了。"],
        ),
        (
            "seq_zh_p01.png",
            ReadingDirection::ComicLtr,
            ["天黑之前必须赶到山顶。", "没问题，我们加快脚步！"],
        ),
        (
            "seq_zh_p02.png",
            ReadingDirection::ComicLtr,
            ["你看那边的信号火光！", "队友已经在那里等我们了。"],
        ),
        (
            "seq_zh_p03.png",
            ReadingDirection::ComicLtr,
            ["太好了，终于成功汇合！", "大家先休息一下再出发。"],
        ),
    ];

    let mut total_edits = 0usize;
    let mut total_chars = 0usize;

    for (fname, exp_dir, gt_bubbles) in &cases {
        let bytes = std::fs::read(fixtures_dir.join(fname)).unwrap();
        let res = pipeline
            .process_page(0, &bytes, DetectedLanguage::Auto)
            .unwrap_or_else(|e| panic!("no-zh fallback OCR failed on {fname}: {e}"));
        eprintln!(
            "[NO-ZH] {fname}: dom={} dir={:?} bubbles={}",
            res.dominant_language,
            res.reading_direction,
            res.bubbles.len()
        );
        for b in &res.bubbles {
            eprintln!(
                "   #{} lang={} conf={:.3} text={:?}",
                b.id, b.detected_language, b.confidence, b.raw_text
            );
        }
        assert_eq!(
            res.dominant_language,
            DetectedLanguage::Chinese,
            "{fname} must classify as Chinese even without ppocr_v5_zh"
        );
        assert_eq!(
            res.reading_direction, *exp_dir,
            "{fname} reading_direction mismatch"
        );
        assert_eq!(res.bubbles.len(), gt_bubbles.len(), "{fname} bubble count");

        for (b, gt) in res.bubbles.iter().zip(gt_bubbles.iter()) {
            assert_eq!(
                b.detected_language,
                DetectedLanguage::Chinese,
                "{fname} #{} bubble lang must be Chinese",
                b.id
            );
            let edits = char_levenshtein(&b.raw_text, gt);
            let chars = gt.chars().count();
            total_edits += edits;
            total_chars += chars;
        }
    }

    let cer = total_edits as f64 / total_chars.max(1) as f64;
    eprintln!("[NO-ZH] Overall Chinese CER without ppocr_v5_zh: {total_edits}/{total_chars} = {cer:.4}");
    assert!(
        cer <= 0.12,
        "Chinese fallback CER without ppocr_v5_zh too high: {cer:.4} ({total_edits}/{total_chars})"
    );

    let _ = std::fs::remove_dir_all(&temp_base);
}
