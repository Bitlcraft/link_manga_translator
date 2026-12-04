<p align="center">
  <img src="images/banner.jpg" alt="Link Manga Translator Banner" width="100%" />
</p>

<h1 align="center">Link Manga Translator</h1>

<p align="center">
  <strong>100% локальний та офлайн ШІ-перекладач манґи й коміксів на Rust</strong><br/>
  Вставте посилання з <strong>X / Twitter</strong>, <strong>Pixiv</strong> або майже будь-якого сайту — чи перетягніть локальні файли — і читайте переклад без платних API-ключів.
</p>

<p align="center">
  <a href="../LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="MIT License" /></a>
  <img src="https://img.shields.io/badge/Rust-2024%20Edition-orange.svg" alt="Rust" />
  <img src="https://img.shields.io/badge/100%25%20Offline-ONNX%20%2B%20llama.cpp-brightgreen.svg" alt="100% Offline" />
  <img src="https://img.shields.io/badge/GPU-CUDA%20%7C%20Vulkan%20%7C%20DirectML%20%7C%20Metal-blueviolet.svg" alt="GPU Backends" />
</p>

<p align="center">
  <strong>Мова:</strong>
  <a href="../README.md">English</a> &nbsp;|&nbsp;
  <a href="README.ru.md">Русский</a> &nbsp;|&nbsp;
  Українська
</p>

---

## 📸 Як виглядає програма

<p align="center">
  <img src="images/screenshot_side_by_side.png" alt="Link Manga Translator — режим Side-by-Side" width="100%" />
</p>
<p align="center">
  <em>Режим Side-by-Side: локальний переклад коміксу за посиланням з X / Twitter — автоматична детекція баблів, OCR, очищення, верстка та інспектор тексту праворуч.</em>
</p>

---

## ✨ Можливості

- **Завантаження за посиланням (X / Twitter, Pixiv та інші сайти)**
  - Пріоритетний багаторівневий екстрактор для **X / Twitter** (включно з багатосторінковою манґою).
  - Нативний екстрактор **Pixiv** зі швидким HD-завантаженням та автоматичними повторами.
  - Універсальний HTML/DOM-парсер зображень для довільних сайтів.
  - Підтримка користувацьких **Cookies / Авторизації** (`Cookie`, Netscape `cookies.txt`, X `auth_token` + `ct0`, Pixiv `PHPSESSID`).
  - **Drag-and-Drop**: перетягуйте локальні зображення або цілі теки з манґою прямо у вікно програми.
- **100% локальний офлайн ШІ-конвеєр (без платних API)**
  - **Детекція баблів і тексту**: `comic-text-detector` ONNX (`CUDA` / `DirectML` / `CPU`).
  - **Багатомовний OCR та автовизначення мови**: `Baberu-OCR` + `PP-OCRv5` + `lingua-rs`.
  - **Локальний LLM-переклад**: керований `llama-server` виключно на `127.0.0.1`.
  - **Вибір мови перекладу**: **Українська (UA)**, **Русский (RU)**, **English (EN)**, **Deutsch (DE)**, **Français (FR)**, **Español (ES)**, **Polski (PL)**, **Português (PT)**, **Italiano (IT)**, **Türkçe (TR)**.
- **Розумний менеджер моделей та автовизначення заліза**
  - **Автоустановка для початківців**: визначає вашу відеокарту (**NVIDIA CUDA**, **AMD/Intel Vulkan + DirectML**, **Apple Silicon Metal** або **CPU**), VRAM та ОЗП і підказує найкращу модель для вашого ПК.
  - **Пошук на Hugging Face**: знаходьте та завантажуйте будь-які `.gguf`-моделі прямо у програмі.
  - **Власні моделі** та **портативне зберігання** (`config.json`, `models/`, `runtime/`, `cache/`) прямо поруч із програмою (або в обраній вами теці), плюс вкладка очищення та скидання.
- **Зручний переглядач**
  - Режими `Overlay`, `Side-by-Side` та `Оригінал + бабли`, зум до курсора або центру, повзунок розміру шрифту, утримання `Space` для миттєвого перегляду оригіналу, згортання інспектора (`I`), історія посилань та експорт у PNG.

---

## 🚀 Швидкий старт

Завантажте готову збірку з **[GitHub Releases](https://github.com/Bitlcraft/link_manga_translator/releases/latest)**:
- **Windows (x64)**: `link_manga_translator-windows-x64.exe`
- **Linux (x64)**: `link_manga_translator-linux-x64.tar.gz`
- **macOS (Apple Silicon / ARM64)**: `link_manga_translator-macos-arm64.tar.gz`

Або зберіть із вихідного коду (Rust, edition 2024):
```bash
cargo build --release
```

---

## 📄 Ліцензія

Ліцензія **MIT** — див. [LICENSE](../LICENSE). Вільне використання, модифікація, поширення та комерційне застосування.
