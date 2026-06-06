# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

An end-to-end Intelligent Document Processing (IDP) pipeline that extracts the **Total Amount** from scanned receipts/invoices. It uses EasyOCR with CLAHE image enhancement for text detection and a fine-tuned **LayoutLM** (`microsoft/layoutlm-base-uncased`) model for spatial token classification.

Dataset: [Kaggle SROIE](https://www.kaggle.com/datasets/urbikn/sroie-datasetv2) receipts — images go in `data/raw/`.

## Setup

**Python 3.9–3.10 required.**

```bash
python -m venv venv
.\venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

The model weights (`.safetensors` / `.bin`) are **not tracked in git** — place them manually in `model/total_extractor/` alongside the committed `config.json` and `trainer_state.json`.

Required folders (git ignores their contents):
```
data/raw/          # input .jpg receipts
data/processed/    # labeled JSONs
data/ocr_results/  # OCR output JSONs
```

## Running the Pipeline

```bash
python main.py
```

By default `main.py` processes the first 10 images (`images[:10]`). Remove the slice to process all images in `data/raw/`.

To enable GPU acceleration, change `gpu=False` → `gpu=True` in `src/vision_engine.py:5`.

## Architecture

The pipeline is a strict three-stage sequence:

```
Image (.jpg)
  └─► vision_engine.extract_invoice_data()   # CLAHE → EasyOCR → high-conf tokens + bboxes
        └─► processor.prepare_for_brain()    # Normalize bboxes to 0–1000, LayoutLM tokenization
              └─► extractor.run_inference()  # LayoutLM token classification + Max-Price heuristic
```

### Key design decisions

- **Global singletons**: The EasyOCR `reader` (in `vision_engine`) and the `LayoutLMForTokenClassification` model (in `extractor`) are loaded **once at import time**, not per image. This is intentional for throughput — import order matters.
- **Max-Length 512**: The LayoutLM tokenizer truncates to 512 tokens. Receipts exceeding this will have tail content silently dropped.
- **Heuristic post-processing** (`extractor.py:50`): After the model labels tokens as class `1` (Total block), the pipeline picks the **first** valid price pattern (`\d+[.,]\d{2}`) from that block. This specifically avoids selecting "Cash Given" or "Change" values that appear below the true total on SROIE receipts.
- **Confidence threshold**: EasyOCR results below `prob > 0.5` are dropped in `vision_engine.py:28`.

### Model

- Architecture: `LayoutLMForTokenClassification` (12-layer, hidden size 768, 2D position embeddings)
- Labels: binary NER — class `1` = Total token, class `0` = other
- Weights path: `model/total_extractor/` (ignored by git except `config.json`)
