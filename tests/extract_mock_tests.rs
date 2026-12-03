use std::io::Cursor;
use std::time::{Duration, Instant};

use image::{ImageBuffer, ImageFormat, Rgb};
use wiremock::matchers::{header, header_exists, method, path, query_param};
use wiremock::{Mock, MockServer, Request, Respond, ResponseTemplate};

use link_manga_translator::core::{
    config::XEndpointConfig,
    error::{AppError, ExtractorError},
    types::AuthConfig,
};
use link_manga_translator::extract::{DefaultImageExtractor, ExtractOptions, ImageExtractor};

fn make_png(w: u32, h: u32, color: [u8; 3]) -> Vec<u8> {
    let img: ImageBuffer<Rgb<u8>, Vec<u8>> = ImageBuffer::from_pixel(w, h, Rgb(color));
    let mut cursor = Cursor::new(Vec::new());
    img.write_to(&mut cursor, ImageFormat::Png).unwrap();
    cursor.into_inner()
}

fn make_jpeg(w: u32, h: u32, color: [u8; 3]) -> Vec<u8> {
    let img: ImageBuffer<Rgb<u8>, Vec<u8>> = ImageBuffer::from_pixel(w, h, Rgb(color));
    let mut cursor = Cursor::new(Vec::new());
    img.write_to(&mut cursor, ImageFormat::Jpeg).unwrap();
    cursor.into_inner()
}

fn make_webp(w: u32, h: u32, color: [u8; 3]) -> Vec<u8> {
    let img: ImageBuffer<Rgb<u8>, Vec<u8>> = ImageBuffer::from_pixel(w, h, Rgb(color));
    let mut cursor = Cursor::new(Vec::new());
    img.write_to(&mut cursor, ImageFormat::WebP).unwrap();
    cursor.into_inner()
}

fn mock_x_opts(base: &str) -> ExtractOptions {
    ExtractOptions {
        x_endpoints: XEndpointConfig {
            syndication_base: format!("{base}/x/syndication"),
            api_base: format!("{base}/x/api"),
            fxtwitter_base: format!("{base}/x/fxtwitter"),
            vxtwitter_base: format!("{base}/x/vxtwitter"),
            web_base: format!("{base}/x/web"),
        },
        ..ExtractOptions::default()
    }
}

#[tokio::test]
async fn direct_image_single_get_no_duplicate_request_and_magic_sniff() {
    let server = MockServer::start().await;
    let png = make_png(220, 320, [10, 20, 30]);
    let jpg = make_jpeg(240, 360, [40, 50, 60]);

    Mock::given(method("GET"))
        .and(path("/direct/page.png"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(png, "image/png"))
        .expect(1)
        .mount(&server)
        .await;

    Mock::given(method("GET"))
        .and(path("/direct/sniff.bin"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(jpg, "application/octet-stream"))
        .expect(1)
        .mount(&server)
        .await;

    Mock::given(method("GET"))
        .and(path("/direct/bad.svg"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_raw(b"<svg xmlns='http://www.w3.org/2000/svg'/>".to_vec(), "image/svg+xml"),
        )
        .expect(1)
        .mount(&server)
        .await;

    let extractor = DefaultImageExtractor;
    let opts = ExtractOptions::default();
    let auth = AuthConfig::default();

    let res1 = extractor
        .extract(&format!("{}/direct/page.png", server.uri()), &auth, &opts)
        .await
        .unwrap();
    assert_eq!(res1.provider, "direct_image");
    assert_eq!(res1.images.len(), 1);
    assert_eq!(res1.images[0].mime_type, "image/png");
    assert_eq!((res1.images[0].width, res1.images[0].height), (220, 320));

    let res2 = extractor
        .extract(&format!("{}/direct/sniff.bin", server.uri()), &auth, &opts)
        .await
        .unwrap();
    assert_eq!(res2.provider, "direct_image");
    assert_eq!(res2.images[0].mime_type, "image/jpeg");
    assert_eq!((res2.images[0].width, res2.images[0].height), (240, 360));

    let err_svg = extractor
        .extract(&format!("{}/direct/bad.svg", server.uri()), &auth, &opts)
        .await;
    assert!(matches!(
        err_svg,
        Err(AppError::Extract(ExtractorError::NoImagesFound(_)))
    ));
}

#[tokio::test]
async fn generic_lazy_src_and_picture_srcset_prefers_highest_res_without_fetching_lowres() {
    let server = MockServer::start().await;
    let base = server.uri();
    let p1 = make_png(400, 600, [1, 1, 1]);
    let p2 = make_png(400, 600, [2, 2, 2]);
    let p3 = make_png(400, 600, [3, 3, 3]);

    let html = format!(
        r#"<html><body><div class="reader">
        <img src="{base}/img/fixture/seq_ja_p01.png" alt="page 1"/>
        <img src="{base}/img/chrome/pixel.gif" data-src="{base}/img/fixture/seq_ja_p02.png" alt="page 2"/>
        <picture>
          <source srcset="{base}/img/chrome/lowres_400.png 400w, {base}/img/fixture/seq_ja_p03.png 900w"/>
          <img src="{base}/img/chrome/lowres_400.png" srcset="{base}/img/chrome/lowres_400.png 400w, {base}/img/fixture/seq_ja_p03.png 900w" alt="page 3"/>
        </picture>
        </div></body></html>"#
    );

    Mock::given(method("GET"))
        .and(path("/comic/lazy_srcset"))
        .respond_with(ResponseTemplate::new(200).set_body_string(html))
        .mount(&server)
        .await;

    Mock::given(method("GET"))
        .and(path("/img/chrome/pixel.gif"))
        .respond_with(ResponseTemplate::new(200))
        .expect(0)
        .mount(&server)
        .await;

    Mock::given(method("GET"))
        .and(path("/img/chrome/lowres_400.png"))
        .respond_with(ResponseTemplate::new(200))
        .expect(0)
        .mount(&server)
        .await;

    for (name, bytes) in [
        ("seq_ja_p01.png", p1),
        ("seq_ja_p02.png", p2),
        ("seq_ja_p03.png", p3),
    ] {
        Mock::given(method("GET"))
            .and(path(format!("/img/fixture/{name}")))
            .respond_with(ResponseTemplate::new(200).set_body_raw(bytes, "image/png"))
            .expect(1)
            .mount(&server)
            .await;
    }

    let extractor = DefaultImageExtractor;
    let res = extractor
        .extract(
            &format!("{base}/comic/lazy_srcset"),
            &AuthConfig::default(),
            &ExtractOptions::default(),
        )
        .await
        .unwrap();

    assert_eq!(res.images.len(), 3);
    assert!(res.images[0].source_url.ends_with("seq_ja_p01.png"));
    assert!(res.images[1].source_url.ends_with("seq_ja_p02.png"));
    assert!(res.images[2].source_url.ends_with("seq_ja_p03.png"));
}

#[tokio::test]
async fn generic_base_href_background_image_and_dangerous_schemes() {
    let server = MockServer::start().await;
    let base = server.uri();
    let img_a = make_png(300, 400, [10, 10, 10]);
    let img_b = make_png(300, 400, [20, 20, 20]);

    let html = format!(
        r#"<html>
        <head><base href="{base}/cdn/ch1/"/></head>
        <body><div class="reader">
          <img src="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg'/>"/>
          <img src="javascript:alert(1)"/>
          <img src="blob:https://example.com/1234"/>
          <img src="01.png"/>
          <div style="background-image: url('02.png')"></div>
        </div></body></html>"#
    );

    Mock::given(method("GET"))
        .and(path("/read"))
        .respond_with(ResponseTemplate::new(200).set_body_string(html))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/cdn/ch1/01.png"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(img_a, "image/png"))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/cdn/ch1/02.png"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(img_b, "image/png"))
        .mount(&server)
        .await;

    let res = DefaultImageExtractor
        .extract(
            &format!("{base}/read"),
            &AuthConfig::default(),
            &ExtractOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(res.images.len(), 2);
    assert!(res.images[0].source_url.ends_with("/cdn/ch1/01.png"));
    assert!(res.images[1].source_url.ends_with("/cdn/ch1/02.png"));
}

#[tokio::test]
async fn generic_hydration_next_data_json_ld_script_array_and_og_fallback() {
    let server = MockServer::start().await;
    let base = server.uri();
    let p1 = make_png(300, 400, [11, 22, 33]);
    let p2 = make_png(300, 400, [44, 55, 66]);

    Mock::given(method("GET"))
        .and(path("/img/p1.png"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(p1, "image/png"))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/img/p2.png"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(p2, "image/png"))
        .mount(&server)
        .await;

    let next_html = format!(
        r#"<html><body><div id="__next"></div><script id="__NEXT_DATA__" type="application/json">{{"props":{{"pageProps":{{"chapter":{{"images":["{base}/img/p1.png","{base}/img/p2.png"]}}}}}}}}</script></body></html>"#
    );
    let ld_html = format!(
        r#"<html><head><script type="application/ld+json">{{"@type":"ComicIssue","image":["{base}/img/p1.png","{base}/img/p2.png"]}}</script></head><body></body></html>"#
    );
    let script_html = format!(
        r#"<html><body><script>window.__CHAPTER_PAGES__ = ["{base}/img/p1.png", "{base}/img/p2.png"];</script></body></html>"#
    );
    let og_html = format!(
        r#"<html><head><meta property="og:image" content="{base}/img/p1.png"/></head><body><p>Minimal</p></body></html>"#
    );

    Mock::given(method("GET"))
        .and(path("/next"))
        .respond_with(ResponseTemplate::new(200).set_body_string(next_html))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/ld"))
        .respond_with(ResponseTemplate::new(200).set_body_string(ld_html))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/script"))
        .respond_with(ResponseTemplate::new(200).set_body_string(script_html))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/og"))
        .respond_with(ResponseTemplate::new(200).set_body_string(og_html))
        .mount(&server)
        .await;

    let extractor = DefaultImageExtractor;
    let auth = AuthConfig::default();
    let opts = ExtractOptions::default();

    for route in ["/next", "/ld", "/script"] {
        let res = extractor
            .extract(&format!("{base}{route}"), &auth, &opts)
            .await
            .unwrap();
        assert_eq!(res.images.len(), 2, "route {route} failed");
        assert!(res.images[0].source_url.ends_with("/img/p1.png"));
        assert!(res.images[1].source_url.ends_with("/img/p2.png"));
    }

    let og_res = extractor
        .extract(&format!("{base}/og"), &auth, &opts)
        .await
        .unwrap();
    assert_eq!(og_res.images.len(), 1);
    assert!(og_res.images[0].source_url.ends_with("/img/p1.png"));
}

#[tokio::test]
async fn generic_chrome_filter_and_multi15_identical_bytes_order() {
    let server = MockServer::start().await;
    let base = server.uri();
    let page_bytes = make_png(400, 600, [100, 120, 140]);

    let chrome_html = format!(
        r#"<html><head><meta property="og:image" content="{base}/img/chrome/banner.png"/></head><body>
        <header><nav><img src="{base}/img/chrome/logo.png" class="site-logo" width="48" height="48"/></nav></header>
        <aside><img src="{base}/img/chrome/banner.png" class="ad-banner" width="728" height="90"/></aside>
        <div class="author"><img src="{base}/img/chrome/avatar.jpg" class="avatar" width="64" height="64"/></div>
        <main><div class="reader">
          <img src="{base}/img/fixture/p01.png"/>
          <img src="{base}/img/fixture/p02.png"/>
          <img src="{base}/img/fixture/p03.png"/>
        </div></main>
        <footer><img src="{base}/img/chrome/footer_icon.png" class="icon" width="32" height="32"/></footer>
        </body></html>"#
    );

    Mock::given(method("GET"))
        .and(path("/comic/chrome_filter"))
        .respond_with(ResponseTemplate::new(200).set_body_string(chrome_html))
        .mount(&server)
        .await;

    for chrome_path in [
        "/img/chrome/logo.png",
        "/img/chrome/banner.png",
        "/img/chrome/avatar.jpg",
        "/img/chrome/footer_icon.png",
    ] {
        Mock::given(method("GET"))
            .and(path(chrome_path))
            .respond_with(ResponseTemplate::new(200))
            .expect(0)
            .mount(&server)
            .await;
    }

    for i in 1..=3 {
        Mock::given(method("GET"))
            .and(path(format!("/img/fixture/p0{i}.png")))
            .respond_with(ResponseTemplate::new(200).set_body_raw(page_bytes.clone(), "image/png"))
            .expect(1)
            .mount(&server)
            .await;
    }

    let extractor = DefaultImageExtractor;
    let res = extractor
        .extract(
            &format!("{base}/comic/chrome_filter"),
            &AuthConfig::default(),
            &ExtractOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(res.images.len(), 3);
    assert!(res.images[0].source_url.ends_with("p01.png"));
    assert!(res.images[1].source_url.ends_with("p02.png"));
    assert!(res.images[2].source_url.ends_with("p03.png"));

    // Multi-15 identical payload order preservation
    let tags: String = (0..15)
        .map(|i| format!(r#"<img src="{base}/img/multi15/p_{i:02}.png"/>"#))
        .collect::<Vec<_>>()
        .join("\n");
    Mock::given(method("GET"))
        .and(path("/comic/multi15"))
        .respond_with(ResponseTemplate::new(200).set_body_string(format!(
            "<html><body><div class=\"reader\">{tags}</div></body></html>"
        )))
        .mount(&server)
        .await;
    for i in 0..15 {
        Mock::given(method("GET"))
            .and(path(format!("/img/multi15/p_{i:02}.png")))
            .respond_with(ResponseTemplate::new(200).set_body_raw(page_bytes.clone(), "image/png"))
            .expect(1)
            .mount(&server)
            .await;
    }

    let multi_res = extractor
        .extract(
            &format!("{base}/comic/multi15"),
            &AuthConfig::default(),
            &ExtractOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(multi_res.images.len(), 15);
    for (i, img) in multi_res.images.iter().enumerate() {
        assert_eq!(img.index, i);
        assert!(img.source_url.ends_with(&format!("p_{i:02}.png")));
    }
}

#[tokio::test]
async fn generic_empty_chrome_only_http_errors_and_timeout() {
    let server = MockServer::start().await;
    let base = server.uri();

    Mock::given(method("GET"))
        .and(path("/edge/empty"))
        .respond_with(ResponseTemplate::new(200).set_body_string("<html><body><p>Text only</p></body></html>"))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/edge/logo_only"))
        .respond_with(ResponseTemplate::new(200).set_body_string(format!(
            r#"<html><body><img src="{base}/img/chrome/logo.png" width="48" height="48"/></body></html>"#
        )))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/err/401"))
        .respond_with(ResponseTemplate::new(401))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/err/403"))
        .respond_with(ResponseTemplate::new(403).insert_header("Cf-Mitigated", "challenge"))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/err/404"))
        .respond_with(ResponseTemplate::new(404))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/err/429"))
        .respond_with(ResponseTemplate::new(429).insert_header("Retry-After", "1"))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/err/500"))
        .respond_with(ResponseTemplate::new(500))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/err/slow"))
        .respond_with(ResponseTemplate::new(200).set_delay(Duration::from_secs(3)))
        .expect(1)
        .mount(&server)
        .await;

    let extractor = DefaultImageExtractor;
    let auth = AuthConfig::default();
    let opts = ExtractOptions::default();

    for p in ["/edge/empty", "/edge/logo_only"] {
        let err = extractor.extract(&format!("{base}{p}"), &auth, &opts).await;
        assert!(matches!(err, Err(AppError::Extract(ExtractorError::NoImagesFound(_)))));
    }

    assert!(matches!(
        extractor.extract(&format!("{base}/err/401"), &auth, &opts).await,
        Err(AppError::Extract(ExtractorError::AuthRequired { status: 401, .. }))
    ));
    assert!(matches!(
        extractor.extract(&format!("{base}/err/403"), &auth, &opts).await,
        Err(AppError::Extract(ExtractorError::AuthRequired { status: 403, .. }))
    ));
    assert!(matches!(
        extractor.extract(&format!("{base}/err/404"), &auth, &opts).await,
        Err(AppError::Extract(ExtractorError::HttpStatus { status: 404, .. }))
    ));
    assert!(matches!(
        extractor.extract(&format!("{base}/err/429"), &auth, &opts).await,
        Err(AppError::Extract(ExtractorError::HttpStatus { status: 429, .. }))
    ));
    assert!(matches!(
        extractor.extract(&format!("{base}/err/500"), &auth, &opts).await,
        Err(AppError::Extract(ExtractorError::HttpStatus { status: 500, .. }))
    ));

    let fast_opts = ExtractOptions {
        timeout_secs: 1,
        ..ExtractOptions::default()
    };
    let start = Instant::now();
    let timeout_err = extractor
        .extract(&format!("{base}/err/slow"), &auth, &fast_opts)
        .await;
    let elapsed = start.elapsed();
    assert!(matches!(
        timeout_err,
        Err(AppError::Extract(ExtractorError::Network(_)))
    ));
    assert!(elapsed < Duration::from_secs(2), "Took {elapsed:?}, expected single-attempt timeout < 2s");
}

#[tokio::test]
async fn auth_netscape_httponly_cookie_prefix_and_referer_forwarding() {
    let server = MockServer::start().await;
    let base = server.uri();
    let page = make_png(300, 500, [50, 60, 70]);

    Mock::given(method("GET"))
        .and(path("/manga/ch12"))
        .and(header("cookie", "httponly_tok=secret_123"))
        .respond_with(ResponseTemplate::new(200).set_body_string(format!(
            r#"<html><body><div class="reader"><img src="{base}/img/chrome/pixel.gif" data-src="{base}/img/hotlink/p1.png"/></div></body></html>"#
        )))
        .mount(&server)
        .await;

    Mock::given(method("GET"))
        .and(path("/img/hotlink/p1.png"))
        .and(header("referer", &format!("{base}/manga/ch12")))
        .respond_with(ResponseTemplate::new(200).set_body_raw(page.clone(), "image/png"))
        .expect(1)
        .mount(&server)
        .await;

    let netscape = "\
        #HttpOnly_127.0.0.1\tFALSE\t/manga\tFALSE\t1924905600\thttponly_tok\tsecret_123\n\
        127.0.0.1\tFALSE\t/\tFALSE\t1000\texpired_tok\tbad\n\
        bad_line\t123\n";

    let auth = AuthConfig {
        netscape_cookies_txt: Some(netscape.to_string()),
        ..Default::default()
    };
    let res = DefaultImageExtractor
        .extract(&format!("{base}/manga/ch12"), &auth, &ExtractOptions::default())
        .await
        .unwrap();
    assert_eq!(res.images.len(), 1);

    // Raw Cookie header with "Cookie:" prefix + `c=3=4` + CSRF forwarding
    Mock::given(method("GET"))
        .and(path("/auth/x_csrf"))
        .and(header("x-csrf-token", "csrf=val=1"))
        .respond_with(ResponseTemplate::new(200).set_body_string(format!(
            r#"<html><body><div class="reader"><img src="{base}/img/hotlink/p2.png"/></div></body></html>"#
        )))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/img/hotlink/p2.png"))
        .and(header("referer", &format!("{base}/auth/x_csrf")))
        .respond_with(ResponseTemplate::new(200).set_body_raw(page, "image/png"))
        .mount(&server)
        .await;

    let raw_auth = AuthConfig {
        raw_cookie_header: Some("Cookie: auth_token=tok123; ct0=csrf=val=1".to_string()),
        ..Default::default()
    };
    let csrf_res = DefaultImageExtractor
        .extract(
            &format!("{base}/auth/x_csrf"),
            &raw_auth,
            &ExtractOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(csrf_res.images.len(), 1);
}

#[tokio::test]
async fn twitter_auth_graphql_with_netscape_secure_x_cookies_over_http_mock() {
    let server = MockServer::start().await;
    let base = server.uri();
    let img = make_png(600, 900, [10, 80, 150]);

    Mock::given(method("GET"))
        .and(path("/x/api/graphql/0hWvDhmW8YQ-S_ib3azIrw/TweetResultByRestId"))
        .and(header("x-csrf-token", "csrf456"))
        .and(header("x-twitter-auth-type", "OAuth2Session"))
        .and(header_exists("authorization"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "data": {
                "tweetResult": {
                    "result": {
                        "__typename": "TweetWithVisibilityResults",
                        "tweet": {
                            "legacy": {
                                "full_text": "Auth comic",
                                "extended_entities": {
                                    "media": [
                                        {"type": "photo", "media_url_https": format!("{base}/img/x_auth_1.png")}
                                    ]
                                }
                            }
                        }
                    }
                }
            }
        })))
        .expect(1)
        .mount(&server)
        .await;

    Mock::given(method("GET"))
        .and(path("/img/x_auth_1.png"))
        .and(query_param("name", "orig"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(img, "image/png"))
        .expect(1)
        .mount(&server)
        .await;

    let netscape = "\
        .x.com\tTRUE\t/\tTRUE\t1924905600\tauth_token\ttok123\n\
        .x.com\tTRUE\t/\tTRUE\t1924905600\tct0\tcsrf456\n";
    let auth = AuthConfig {
        netscape_cookies_txt: Some(netscape.to_string()),
        ..Default::default()
    };

    let res = DefaultImageExtractor
        .extract(
            "https://x.com/artist/status/123456789/photo/1?s=20",
            &auth,
            &mock_x_opts(&base),
        )
        .await
        .unwrap();

    assert_eq!(res.provider, "twitter_auth_graphql");
    assert_eq!(res.canonical_url, "https://x.com/artist/status/123456789");
    assert_eq!(res.images.len(), 1);
}

#[tokio::test]
async fn twitter_tombstone_falls_back_through_guest_graphql_to_fxtwitter_20_pages() {
    let server = MockServer::start().await;
    let base = server.uri();
    let img = make_png(500, 700, [20, 40, 60]);

    Mock::given(method("GET"))
        .and(path("/x/syndication/tweet-result"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "__typename": "TweetTombstone",
            "tombstone": {}
        })))
        .expect(1)
        .mount(&server)
        .await;

    Mock::given(method("POST"))
        .and(path("/x/api/1.1/guest/activate.json"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "guest_token": "guest_999"
        })))
        .expect(1)
        .mount(&server)
        .await;

    Mock::given(method("GET"))
        .and(path("/x/api/graphql/0hWvDhmW8YQ-S_ib3azIrw/TweetResultByRestId"))
        .and(header("x-guest-token", "guest_999"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "data": {"tweetResult": {"result": {"__typename": "TweetTombstone"}}}
        })))
        .expect(1)
        .mount(&server)
        .await;

    let photos: Vec<serde_json::Value> = (0..20)
        .map(|i| {
            serde_json::json!({
                "type": "photo",
                "url": format!("{base}/img/fx/p_{i:02}.png?name=orig")
            })
        })
        .collect();

    Mock::given(method("GET"))
        .and(path("/x/fxtwitter/MaMailmail90200/status/2122903489047408940"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "code": 200,
            "message": "OK",
            "tweet": {
                "id": "2122903489047408940",
                "text": "20-page comic",
                "media": { "photos": photos }
            }
        })))
        .expect(1)
        .mount(&server)
        .await;

    for i in 0..20 {
        Mock::given(method("GET"))
            .and(path(format!("/img/fx/p_{i:02}.png")))
            .and(query_param("name", "orig"))
            .respond_with(ResponseTemplate::new(200).set_body_raw(img.clone(), "image/png"))
            .expect(1)
            .mount(&server)
            .await;
    }

    let res = DefaultImageExtractor
        .extract(
            "https://x.com/MaMailmail90200/status/2122903489047408940?a=VZHwOFeiMx8wWvzwblk&s=20",
            &AuthConfig::default(),
            &mock_x_opts(&base),
        )
        .await
        .unwrap();

    assert_eq!(res.provider, "twitter_fxtwitter");
    assert_eq!(res.images.len(), 20);
    for (i, item) in res.images.iter().enumerate() {
        assert_eq!(item.index, i);
        assert!(item.source_url.contains(&format!("p_{i:02}.png?name=orig")));
    }
}

#[tokio::test]
async fn twitter_vxtwitter_cloudflare_403_skips_to_html_meta_and_rejects_video_only() {
    let server = MockServer::start().await;
    let base = server.uri();
    let img = make_png(450, 650, [90, 90, 90]);

    Mock::given(method("GET"))
        .and(path("/x/syndication/tweet-result"))
        .respond_with(ResponseTemplate::new(403))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/x/api/1.1/guest/activate.json"))
        .respond_with(ResponseTemplate::new(403))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/x/fxtwitter/u/status/555"))
        .respond_with(ResponseTemplate::new(404))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/x/vxtwitter/u/status/555"))
        .respond_with(
            ResponseTemplate::new(403)
                .insert_header("cf-mitigated", "challenge")
                .insert_header("server", "cloudflare")
                .set_body_string("<html><title>Just a moment...</title></html>"),
        )
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/x/web/u/status/555"))
        .respond_with(ResponseTemplate::new(200).set_body_string(format!(
            r#"<html><head>
            <meta property="og:image" content="{base}/profile_images/1/avatar.jpg"/>
            <meta property="og:image" content="{base}/card_img/card.png"/>
            <meta property="og:image" content="{base}/media/real_comic.png"/>
            </head></html>"#
        )))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/media/real_comic.png"))
        .and(query_param("name", "orig"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(img, "image/png"))
        .expect(1)
        .mount(&server)
        .await;

    let res = DefaultImageExtractor
        .extract(
            "https://fxtwitter.com/u/status/555",
            &AuthConfig::default(),
            &mock_x_opts(&base),
        )
        .await
        .unwrap();
    assert_eq!(res.provider, "twitter_html_meta");
    assert_eq!(res.images.len(), 1);
    assert!(res.warnings.iter().any(|w| w.contains("Cloudflare")));

    // Video-only tweet must reject with NoImagesFound
    let server2 = MockServer::start().await;
    let base2 = server2.uri();
    Mock::given(method("GET"))
        .and(path("/x/syndication/tweet-result"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "__typename": "Tweet",
            "mediaDetails": [{"type": "video", "media_url_https": format!("{base2}/ext_tw_video_thumb/v.jpg")}]
        })))
        .mount(&server2)
        .await;
    Mock::given(method("GET"))
        .and(path("/x/fxtwitter/u/status/666"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "code": 200,
            "tweet": {"media": {"videos": [{"type": "video", "url": "https://video.twimg.com/v.mp4"}]}}
        })))
        .mount(&server2)
        .await;
    Mock::given(method("GET"))
        .and(path("/x/vxtwitter/u/status/666"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "media_extended": [{"type": "video", "url": "https://video.twimg.com/v.mp4"}]
        })))
        .mount(&server2)
        .await;
    Mock::given(method("GET"))
        .and(path("/x/web/u/status/666"))
        .respond_with(ResponseTemplate::new(200).set_body_string(format!(
            r#"<html><head><meta property="og:image" content="{base2}/card_img/card.png"/></head></html>"#
        )))
        .mount(&server2)
        .await;

    let vid_err = DefaultImageExtractor
        .extract(
            "https://x.com/u/status/666",
            &AuthConfig::default(),
            &mock_x_opts(&base2),
        )
        .await;
    assert!(matches!(
        vid_err,
        Err(AppError::Extract(ExtractorError::NoImagesFound(_)))
    ));
}

struct OrigDedupAndFallbackResponder {
    png: Vec<u8>,
}

impl Respond for OrigDedupAndFallbackResponder {
    fn respond(&self, request: &Request) -> ResponseTemplate {
        let p = request.url.path();
        let query = request.url.query().unwrap_or("");
        if p == "/img/orig_test/ja_manga_01.png" {
            let name_count = query.matches("name=").count();
            if name_count != 1 || !query.contains("name=orig") {
                return ResponseTemplate::new(404);
            }
            return ResponseTemplate::new(200).set_body_raw(self.png.clone(), "image/png");
        }
        if p == "/img/orig_fallback/en_comic_01.png" {
            if query.contains("name=orig") || query.contains("name=4096x4096") {
                return ResponseTemplate::new(404);
            }
            if query.contains("name=large") {
                return ResponseTemplate::new(200).set_body_raw(self.png.clone(), "image/png");
            }
        }
        ResponseTemplate::new(404)
    }
}

#[tokio::test]
async fn twitter_orig_dedup_and_404_size_fallback() {
    let server = MockServer::start().await;
    let base = server.uri();
    let png = make_png(400, 600, [77, 88, 99]);

    Mock::given(method("GET"))
        .and(path("/x/syndication/tweet-result"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "__typename": "Tweet",
            "id_str": "777",
            "mediaDetails": [
                {"type": "photo", "media_url_https": format!("{base}/img/orig_test/ja_manga_01.png?name=orig")},
                {"type": "photo", "media_url_https": format!("{base}/img/orig_fallback/en_comic_01.png")}
            ]
        })))
        .mount(&server)
        .await;

    Mock::given(method("GET"))
        .and(path("/img/orig_test/ja_manga_01.png"))
        .respond_with(OrigDedupAndFallbackResponder { png: png.clone() })
        .expect(1)
        .mount(&server)
        .await;

    Mock::given(method("GET"))
        .and(path("/img/orig_fallback/en_comic_01.png"))
        .respond_with(OrigDedupAndFallbackResponder { png })
        .expect(3)
        .mount(&server)
        .await;

    let res = DefaultImageExtractor
        .extract(
            "https://x.com/u/status/777",
            &AuthConfig::default(),
            &mock_x_opts(&base),
        )
        .await
        .unwrap();

    assert_eq!(res.images.len(), 2);
    assert!(res.images[0].source_url.ends_with("ja_manga_01.png?name=orig"));
    assert!(res.images[1].source_url.ends_with("en_comic_01.png?name=large"));
}

#[tokio::test]
async fn generic_immediate_parent_chrome_picture_fallback_and_reader_direct_child() {
    let server = MockServer::start().await;
    let base = server.uri();
    let webp = make_webp(500, 700, [15, 25, 35]);
    let png = make_png(500, 700, [45, 55, 65]);

    let html = format!(
        r#"<html><body>
        <header><img src="{base}/chrome/direct_header.png"/></header>
        <nav><img src="{base}/chrome/direct_nav.png"/></nav>
        <aside><img src="{base}/chrome/direct_aside.png"/></aside>
        <picture>
          <source srcset="{base}/img/hi.webp 1200w"/>
          <img src="{base}/img/fallback.jpg"/>
        </picture>
        <div class="reader"><img src="{base}/img/logo_p01.png"/></div>
        <footer><img src="{base}/chrome/direct_footer.png"/></footer>
        </body></html>"#
    );

    Mock::given(method("GET"))
        .and(path("/comic/immediate_parent"))
        .respond_with(ResponseTemplate::new(200).set_body_string(html))
        .expect(1)
        .mount(&server)
        .await;

    for zero_hit in [
        "/chrome/direct_header.png",
        "/chrome/direct_nav.png",
        "/chrome/direct_aside.png",
        "/chrome/direct_footer.png",
        "/img/fallback.jpg",
    ] {
        Mock::given(method("GET"))
            .and(path(zero_hit))
            .respond_with(ResponseTemplate::new(200))
            .expect(0)
            .mount(&server)
            .await;
    }

    Mock::given(method("GET"))
        .and(path("/img/hi.webp"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(webp, "image/webp"))
        .expect(1)
        .mount(&server)
        .await;

    Mock::given(method("GET"))
        .and(path("/img/logo_p01.png"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(png, "image/png"))
        .expect(1)
        .mount(&server)
        .await;

    let res = DefaultImageExtractor
        .extract(
            &format!("{base}/comic/immediate_parent"),
            &AuthConfig::default(),
            &ExtractOptions::default(),
        )
        .await
        .unwrap();

    assert_eq!(res.images.len(), 2);
    assert!(res.images[0].source_url.ends_with("/img/hi.webp"));
    assert_eq!(res.images[0].mime_type, "image/webp");
    assert!(res.images[1].source_url.ends_with("/img/logo_p01.png"));
    assert_eq!(res.images[1].mime_type, "image/png");
}

#[tokio::test]
async fn auth_config_authorization_user_agent_and_referer_override_are_sent() {
    let server = MockServer::start().await;
    let base = server.uri();
    let page = make_png(360, 540, [80, 90, 100]);

    Mock::given(method("GET"))
        .and(path("/gated/chapter"))
        .and(header("authorization", "Bearer custom-token-999"))
        .and(header("user-agent", "CustomMangaAgent/2.0"))
        .and(header("referer", "https://custom-ref.example/series/1"))
        .respond_with(ResponseTemplate::new(200).set_body_string(format!(
            r#"<html><body><div class="reader"><img src="{base}/gated/page_01.png"/></div></body></html>"#
        )))
        .expect(1)
        .mount(&server)
        .await;

    Mock::given(method("GET"))
        .and(path("/gated/page_01.png"))
        .and(header("authorization", "Bearer custom-token-999"))
        .and(header("user-agent", "CustomMangaAgent/2.0"))
        .and(header("referer", "https://custom-ref.example/series/1"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(page, "image/png"))
        .expect(1)
        .mount(&server)
        .await;

    let auth = AuthConfig {
        authorization_header: Some("Bearer custom-token-999".to_string()),
        user_agent: Some("CustomMangaAgent/2.0".to_string()),
        referer_override: Some("https://custom-ref.example/series/1".to_string()),
        ..Default::default()
    };

    let res = DefaultImageExtractor
        .extract(
            &format!("{base}/gated/chapter"),
            &auth,
            &ExtractOptions::default(),
        )
        .await
        .unwrap();

    assert_eq!(res.images.len(), 1);
    assert!(res.images[0].source_url.ends_with("/gated/page_01.png"));
}

#[tokio::test]
async fn twitter_vxtwitter_body_only_cf_403_skips_to_meta_and_all_tiers_timeout_returns_network() {
    let server = MockServer::start().await;
    let base = server.uri();
    let img = make_png(400, 600, [12, 34, 56]);

    Mock::given(method("GET"))
        .and(path("/x/syndication/tweet-result"))
        .respond_with(ResponseTemplate::new(404))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/x/api/1.1/guest/activate.json"))
        .respond_with(ResponseTemplate::new(404))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/x/fxtwitter/u/status/888"))
        .respond_with(ResponseTemplate::new(404))
        .mount(&server)
        .await;
    // Body-only Cloudflare 403 (no cf-mitigated or server: cloudflare header)
    Mock::given(method("GET"))
        .and(path("/x/vxtwitter/u/status/888"))
        .respond_with(
            ResponseTemplate::new(403)
                .set_body_string("<html><title>Attention Required! | Cloudflare</title><body>cf-chl</body></html>"),
        )
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/x/web/u/status/888"))
        .respond_with(ResponseTemplate::new(200).set_body_string(format!(
            r#"<html><head><meta property="og:image" content="{base}/media/cf_bypass.png"/></head></html>"#
        )))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/media/cf_bypass.png"))
        .and(query_param("name", "orig"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(img, "image/png"))
        .expect(1)
        .mount(&server)
        .await;

    let res = DefaultImageExtractor
        .extract(
            "https://x.com/u/status/888",
            &AuthConfig::default(),
            &mock_x_opts(&base),
        )
        .await
        .unwrap();
    assert_eq!(res.provider, "twitter_html_meta");
    assert_eq!(res.images.len(), 1);
    assert!(res.warnings.iter().any(|w| w.contains("Cloudflare")));

    // All attempted X tiers timing out must return ExtractorError::Network
    let timeout_server = MockServer::start().await;
    let t_base = timeout_server.uri();
    for p in [
        "/x/syndication/tweet-result",
        "/x/fxtwitter/u/status/999",
        "/x/vxtwitter/u/status/999",
        "/x/web/u/status/999",
    ] {
        Mock::given(method("GET"))
            .and(path(p))
            .respond_with(ResponseTemplate::new(200).set_delay(Duration::from_secs(3)))
            .mount(&timeout_server)
            .await;
    }
    Mock::given(method("POST"))
        .and(path("/x/api/1.1/guest/activate.json"))
        .respond_with(ResponseTemplate::new(200).set_delay(Duration::from_secs(3)))
        .mount(&timeout_server)
        .await;

    let mut fast_opts = mock_x_opts(&t_base);
    fast_opts.timeout_secs = 1;
    let err = DefaultImageExtractor
        .extract(
            "https://x.com/u/status/999",
            &AuthConfig::default(),
            &fast_opts,
        )
        .await;
    assert!(
        matches!(err, Err(AppError::Extract(ExtractorError::Network(_)))),
        "Expected ExtractorError::Network on all-tiers timeout, got {err:?}"
    );
}

#[tokio::test]
#[ignore = "Requires live outbound internet access to X/FxTwitter"]
async fn live_x_reference_url_extracts_20_pages() {
    let res = DefaultImageExtractor
        .extract(
            "https://x.com/MaMailmail90200/status/2122903489047408940?a=VZHwOFeiMx8wWvzwblk&s=20",
            &AuthConfig::default(),
            &ExtractOptions::default(),
        )
        .await
        .expect("live X extraction should succeed via FxTwitter");

    assert_eq!(res.images.len(), 20);
    assert_eq!(res.canonical_url, "https://x.com/MaMailmail90200/status/2122903489047408940");
    for (idx, img) in res.images.iter().enumerate() {
        assert_eq!(img.index, idx);
        assert!(img.width > 500 && img.height > 500);
    }
}
