# 🤖 Multimodal AI Document Classifier & Mailroom

An intelligent, multi-tier document classification system designed for insurance mailrooms and corporate document routing. This system classifies images (Patient Bills, Claim Forms, KYC Docs, etc.) using a high-performance pipeline.

---

## 🚀 Key Features

- **🎯 Three-Tier Workflow:**
    1. **Tier 1: Filename Heuristics** (Instant, Zero-Cost) - Matches obvious names like `bill_01.png`.
    2. **Tier 2: Local OCR (EasyOCR)** (Fast, Low-Cost) - Extracts text to find deeper keywords inside generic filenames.
    3. **Tier 3: Gemini 2.5 Flash** (Comprehensive Fallback) - Uses state-of-the-art vision models for ambiguous or complex documents.
- **💻 Dual Interface:**
    - **CLI:** High-speed terminal tool for batch processing.
    - **Web UI:** Premium Streamlit dashboard for interactive classification, analytics, and file uploads.
- **📤 Smart Uploads:** Support for batch uploading new documents with immediate routing results.

---

## 🛠️ Setup & Installation

### 1. Prerequisites
- Python 3.12+
- [uv](https://github.com/astral-sh/uv) (Package manager)

### 2. Configure API Keys
Copy `.env.example` to `.env` and add your Google Gemini API key:
```bash
cp .env.example .env
# Edit .env with your GOOGLE_API_KEY=...
```

### 3. Install Dependencies
```bash
uv sync
```

---

## 📖 Usage

### Option A: Command Line Interface (CLI)
Scan the whole dataset:
```bash
uv run classify_documents.py
```
Limit to the first 5 files:
```bash
uv run classify_documents.py --limit 5
```

### Option B: Interactive UI
Launch the dashboard:
```bash
uv run streamlit run app.py
```

---

## 📁 Project Structure
- `classify_documents.py`: Core classification logic and CLI tool.
- `app.py`: Streamlit dashboard code.
- `dataset/`: Storage for document images (categorized automatically).
- `pyproject.toml`: Dependency and environment configuration.

---

## ⚙️ How it Works
The system follows a "Fail-Fast" architecture to minimize costs and maximize speed:
1. It first checks if the **filename** provides enough information.
2. If not, it uses **EasyOCR** locally to scan document headers for keywords like "Claim No" or "Aadhaar".
3. For truly unknown documents, it crafts a multimodal prompt for **Google Gemini 2.5 Flash** to perform a deep visual interpretation.
