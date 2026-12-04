<p align="center">
  <img src="docs/images/banner.jpg" alt="Link Manga Translator Banner" width="100%" />
</p>

<h1 align="center">Link Manga Translator</h1>

<p align="center">
  <strong>100% Local, Offline AI Manga & Comic Translator built in Rust</strong><br/>
  Paste a link from <strong>X / Twitter</strong>, <strong>Pixiv</strong>, or almost any website — or drag-and-drop local pages — and read translated manga in seconds with zero paid API keys.
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="MIT License" /></a>
  <img src="https://img.shields.io/badge/Rust-2024%20Edition-orange.svg" alt="Rust" />
  <img src="https://img.shields.io/badge/100%25%20Offline-ONNX%20%2B%20llama.cpp-brightgreen.svg" alt="100% Offline" />
  <img src="https://img.shields.io/badge/GPU-CUDA%20%7C%20Vulkan%20%7C%20DirectML%20%7C%20Metal-blueviolet.svg" alt="GPU Backends" />
</p>

<p align="center">
  <strong>Language:</strong>
  English &nbsp;|&nbsp;
  <a href="docs/README.ru.md">Русский</a> &nbsp;|&nbsp;
  <a href="docs/README.ua.md">Українська</a>
</p>

---

## 📸 In Action

<p align="center">
  <img src="docs/images/screenshot_side_by_side.png" alt="Link Manga Translator — Side-by-Side Translation Preview" width="100%" />
</p>
<p align="center">
  <em>Side-by-Side mode translating an X / Twitter comic thread locally with automatic bubble detection, OCR, inpainting, typesetting, and the live Text Inspector.</em>
</p>

---

## ✨ Features

- **Link-First Extraction (X / Twitter, Pixiv & Arbitrary Websites)**
  - Priority multi-tier extractor for **X / Twitter** posts (multi-page manga threads & galleries).
  - Native **Pixiv** artwork/manga extractor with automatic HD fallback & retry.
  - Universal DOM/HTML comic image extractor for arbitrary websites.
  - Optional **Cookies / Auth** support (`Cookie` header, Netscape `cookies.txt`, X `auth_token` + `ct0`, Pixiv `PHPSESSID`) for login-gated or R-18 works.
  - **Drag-and-Drop** local images or entire manga folders straight into the app window.
- **100% Local & Offline AI Pipeline (Zero Paid API Keys)**
  - **Bubble & Text Detection**: `comic-text-detector` ONNX model (`CUDA` / `DirectML` / `CPU`).
  - **Multi-Language OCR & Auto Language Detection**: `Baberu-OCR` (vertical & horizontal Japanese/Chinese/English manga) + `PP-OCRv5` (English/Korean/Chinese) + `lingua-rs` script consensus.
  - **Offline LLM Translation**: Managed local `llama-server` strictly bound to `127.0.0.1` (loopback-only invariant).
  - **Selectable Target Language**: Translate into **Русский (RU)**, **English (EN)**, **Українська (UA)**, **Deutsch (DE)**, **Français (FR)**, **Español (ES)**, **Polski (PL)**, **Português (PT)**, **Italiano (IT)**, or **Türkçe (TR)**.
- **Beginner-Friendly Model Manager & Hardware Auto-Detection**
  - **Beginner Auto-Setup**: Automatically detects your GPU (**NVIDIA CUDA**, **AMD/Intel Vulkan + DirectML**, **Apple Silicon Metal**, or **CPU**), VRAM, and RAM, recommends the best model for your PC, and installs everything in 1 click.
  - **Built-in Hugging Face Browser**: Search GGUF repositories on Hugging Face, inspect quantizations, and download directly inside the app.
  - **Bring Your Own Model**: Pick any local `.gguf` file from disk.
  - **Portable Storage**: Config (`config.json`), downloaded models (`models/`), local runtimes (`runtime/`), and cache (`cache/`) live right next to the executable by default (or any custom folder you choose), with a built-in **Uninstall & Reset** tab.
- **Comfortable Manga Reader UI**
  - **3 View Modes**: `Overlay` (inpainted + typeset bubbles), `Side-by-Side`, and `Original + Callouts`.
  - **Cursor-Anchored or Center Zoom** (toggleable) + live **Font Scale** slider (`0.7x–2.2x`).
  - **Hold `Space`** in Overlay mode to instantly peek at the original artwork.
  - **Collapsible Text Inspector** (`I`), **Recent URLs History**, **Single-Page / Full PNG Export**, and **Open Export Folder**.

---

## 🏗 Architecture

```text
URL (X / Pixiv / Web) or Drag-and-Drop Local Files
   │
   ▼
[src/extract/] ── X/Twitter 5-tier chain · Pixiv AJAX · Universal HTML scraper · Cookies/Auth
   │
   ▼
[src/ocr/] ────── ONNX Runtime (CUDA -> DirectML -> CPU)
   │              comic-text-detector -> Line/Bubble Grouping -> Auto Lang Detect -> Baberu / PP-OCRv5
   ▼
[src/translate/]─ Local llama-server strictly on 127.0.0.1 (Hy-MT3 / Qwen3 / Any GGUF)
   │
   ▼
[src/render/] ─── Bubble Mask Inpainting + Adaptive Word-Wrap Typesetting (NotoSans)
   │
   ▼
[src/ui/] ─────── Native Rust eframe/egui Desktop App
```

---

## 🚀 Quick Start

### 1. Download a Prebuilt Release
Grab the latest binary from **[GitHub Releases](https://github.com/Bitlcraft/link_manga_translator/releases/latest)**:
- **Windows (x64)**: `link_manga_translator-windows-x64.exe`
- **Linux (x64)**: `link_manga_translator-linux-x64.tar.gz`
- **macOS (Apple Silicon / ARM64)**: `link_manga_translator-macos-arm64.tar.gz`

Or build from source with Rust (2024 edition):
```bash
git clone https://github.com/Bitlcraft/link_manga_translator.git
cd link_manga_translator
cargo build --release
```

### 2. First Launch (Beginner Auto-Setup)
1. Launch `link_manga_translator` (creates `config.json` right next to the executable on first run).
2. Open **⚙ Settings → ★ Beginner Auto-Setup** (opens automatically on first run).
3. Review your detected GPU/VRAM, choose your preferred storage folder (defaults to the app's own folder: `models/`, `runtime/`, `cache/`), and click **Install & Select** on the recommended model (`Hy-MT3` / `Qwen3`).
4. Paste any X/Twitter, Pixiv, or comic URL — or drag-and-drop local images — choose your target language, and press **Translate**!

---

## ⌨️ Keyboard Shortcuts

| Shortcut | Action |
| :--- | :--- |
| `←` / `→` | Previous / Next page |
| `Home` / `End` | First / Last page |
| Hold `Space` | Peek at original image (in Overlay mode) |
| `1` / `2` / `3` | Switch view mode (`Overlay` / `Side-by-Side` / `Original + Callouts`) |
| Mouse Wheel / `Ctrl` + `+` / `-` | Zoom in / out (anchored to cursor or center) |
| `Ctrl + 0` / Double-Click | Fit page to window |
| `I` | Toggle Text Inspector panel |
| `F1` | Show shortcuts help |

---

## 📄 License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details. You are free to use, modify, distribute, and use it commercially.
