# ScamShield BD — Multilingual Conversation Intelligence (NSUCEC NeuraHack 2026)

Team **ArchiTech** (`SwadThe Boss` · `Mahiruddin Chy` · `Saiful_Islam`) solution repository for the **NSUCEC NeuraHack 2026 Preliminary Round** (`ScamShield BD`: 6-class fraud classification, `T1–T6` attack technique multi-labeling, intended victim action `0–5` prediction, and Brier-calibrated confidence across English, Bangla Unicode, Banglish, and mixed-language messages).

> **Note on Competition Data & Predictions:** Per competition rules and repository best practices, raw competition datasets (`sample.csv`, `test.csv`), official PDFs, checkpoints, and `500,000`-row prediction CSVs are excluded via `.gitignore`.

---

## Repository Structure (Version Evolution)

```text
scamshield-bd-neurahack-2026/
├── README.md                          # Project overview, version progression, and reproduction guide
├── .gitignore                         # Excludes datasets, predictions, ZIP archives, checkpoints, and secrets
├── .env.example                       # Zero external API keys required
├── requirements.txt                   # Core Python dependencies
└── versions/
    ├── v2_baseline/                   # Initial 4-family ensemble (XLM-R + E5-Small + Lexical TF-IDF + SVD-LGBM)
    │   ├── notebook.ipynb
    │   └── README.md
    ├── v3_oof_calibrated/             # Real-sample OOF ensembling, T1-T6 thresholding, meta-calibration & EDA fixes
    │   ├── notebook.ipynb             # Executed notebook with V3 diagnostics
    │   └── README.md
    └── v4_final/                      # Final T4 submission: 13k zero-overlap full-spectrum corpus & XLM-R left-truncation
        ├── notebook.ipynb             # Executed Tesla T4 final notebook
        └── README.md
```

---

## Architecture & Progression Summary

| Version | Directory | Key Changes | Observed Notes |
| :--- | :--- | :--- | :--- |
| **V2** | [`versions/v2_baseline`](versions/v2_baseline) | First multi-task `xlm-roberta-base` + `intfloat/multilingual-e5-small` + TF-IDF Lexical + SVD-LightGBM pipeline with adversarial text canonicalization & synthetic corpus | `sample.csv` / `test.csv` zero overlap |
| **V3** | [`versions/v3_oof_calibrated`](versions/v3_oof_calibrated) | Replaced synthetic-tuned thresholds with real 5-fold `sample.csv` OOF ensemble weights, threshold tuning (`T1–T6`), disagreement-aware temperature scaling, and slice audits | Real OOF Composite `0.9692` (`Clean F1=0.9876`), Kaggle Public LB `0.77595` (standalone V2 `XLMR` probe scored `0.77257`) |
| **V4 (Final)** | [`versions/v4_final`](versions/v4_final) | Full `test.csv` error audit fixes: Bangla ZW-before-`NFC` nukta recomposition, mixed-digit leetspeak decoding (`4ir73l`, `b4nk`, `5k1tto`), ALL-CAPS normalization, `space_drop` augmentation, `13,083`-row zero-overlap corpus (Priority-1 rules, scam-warning quotes, hard-legit agent/COD/tuition/receipt traps, unseen novel frauds), `max_len=256` with `truncation_side="left"`, and `0.88 XLM-R + 0.12 Lexical` blend | `sample overlap: 0`, `test overlap: 0`; Unseen-Group Synthetic Composite `0.9719` (`A=0.9682, B=0.9771, C=0.9693, novel=1.0000`), Real OOF Composite `0.8790` |

---

## Compliance & Reproducibility (Rules Sections 4, 5, 6, 8, 15)

* **Zero Test Data Contamination:** `test.csv` (`500,000` records) is never used for training, pseudo-labeling, clustering, TF-IDF/scaler fitting, threshold tuning, or domain adaptation. Models fit strictly on `sample.csv` (`86` rows) and the deterministic synthetic training generator (`SEED = 42`).
* **Open-Weight Models Only (HuggingFace Hub):**
  * `xlm-roberta-base` (`MIT` License)
  * `intfloat/multilingual-e5-small` (`MIT` License — used in V2/V3)
* **External APIs:** None (`$0` cost, no API keys needed — copy `.env.example` to `.env` when packaging).

---

## Quick Reproduction (V4 Final)

1. Install dependencies (tested on Google Colab **Tesla T4 GPU**, Python 3.10+):
   ```bash
   pip install -r requirements.txt
   ```
2. Place competition files (`sample.csv`, `test.csv`, `sample_submission.csv`) under `./data/` (or `MyDrive/NeuraHack_prelim/data/` on Google Drive).
3. Copy `.env.example` to `.env` and run [`versions/v4_final/notebook.ipynb`](versions/v4_final/notebook.ipynb) end-to-end to reproduce `outputs_v4/submission.csv`.
