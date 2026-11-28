# ScamShield BD — Multilingual Conversation Intelligence (NSUCEC NeuraHack 2026)

> **Result:** Team **ArchiTech** (`SwadThe Boss` · `Mahiruddin Chy` · `Saiful_Islam`) — **Selected for the NSUCEC NeuraHack 2026 Hackathon Final (Top 35 Qualifying Teams, 4 December 2026).**

Solution repository for the **NSUCEC NeuraHack 2026 Preliminary Round** (`ScamShield BD`: 6-class fraud classification, `T1–T6` attack technique multi-labeling, intended victim action `0–5` prediction, and Brier-calibrated confidence across English, Bangla Unicode, Banglish, and mixed-language messages).

---

## Repository Structure

```text
scamshield-bd-neurahack-2026/
├── README.md                                              # Overview, version progression, diagnostics & setup
├── .gitignore                                             # Excludes raw 500k test data (>50 MB), model checkpoints, archives & secrets
├── .env.example                                           # Documents zero external API keys required
├── requirements.txt                                       # Core Python dependencies
├── data/
│   └── sample.csv                                         # Official 86-row labeled development sample
├── docs/
│   └── NeuraHack_2026_Preliminary_Problem_Statement.pdf   # Official Preliminary Round problem statement & rules
├── diagnostics/
│   └── quick_probe.ipynb                                  # Model-agreement & error probe isolating V2/V3 bottlenecks
└── versions/
    ├── v2_baseline/                                       # Initial 4-family ensemble (XLM-R + E5-Small + Lexical TF-IDF + SVD-LGBM)
    │   ├── notebook.ipynb
    │   └── README.md
    ├── v3_oof_calibrated/                                 # Real-sample OOF ensembling, T1–T6 thresholding, meta-calibration & EDA fixes
    │   ├── notebook.ipynb                                 # Executed V3 notebook
    │   └── README.md
    └── v4_final/                                          # Winning Final Preliminary Submission (Tesla T4)
        ├── .env                                           # Empty (0 bytes — zero external API calls)
        ├── README.md                                      # Final model card & reproducibility declaration
        ├── error_analysis.png                             # Real 5-Fold Clean & Noisy OOF confusion matrices
        ├── notebook.ipynb                                 # Executed final T4 notebook
        └── submission.csv                                 # Final 500,000-row prediction CSV
```

*(Note: Raw unlabeled evaluation data `test.csv` [`67.8 MB`], `sample_submission.csv`, dataset archives, intermediate `v3` CSVs, private correspondence, and model weight caches remain excluded from Git.)*

---

## Architecture & Progression Summary

| Artifact | Key Approach | Observed Metrics / Outcome |
| :--- | :--- | :--- |
| **[V2 Baseline](versions/v2_baseline)** | 4-family multi-task ensemble (`xlm-roberta-base`, `multilingual-e5-small`, TF-IDF Lexical, SVD-LightGBM) with basic canonicalization & `4.2k` synthetic corpus | Zero overlap with `sample.csv` / `test.csv`; standalone V2 `XLM-R` cached probe scored **`0.77257`** on Kaggle Public LB |
| **[V3 Calibrated](versions/v3_oof_calibrated)** | 5-fold real-sample OOF blend optimization, per-technique `T1–T6` thresholding, disagreement-aware confidence calibration, `|||` slice diagnostics | Real OOF Composite **`0.9692`** (`Clean F1=0.9876`), Kaggle Public LB **`0.77595`** |
| **[Quick Probe](diagnostics/quick_probe.ipynb)** | Audited `test.csv` predictions: `XLMR` vs `LEX` disagreed on `28.2%` of rows (`0.718` agreement), and V2 `XLM-R` failed Priority-1 rules, ALL-CAPS, mixed leetspeak, Bangla nukta decomposition, novel frauds, and right-truncated threads | Pinpointed every major missing test distribution slice |
| **[V4 Final](versions/v4_final)** | Bangla ZW-before-`NFC` nukta fix, mixed leetspeak decoding (`4ir73l`, `b4nk`, `5k1tto`), ALL-CAPS normalization, `space_drop` augmentation, **`13,083`-row** zero-overlap full-spectrum corpus (Priority-1 conflicts, scam-warning quotes, hard-legit agent/COD/tuition/receipt traps, unseen novel frauds), `max_len=256` with `truncation_side="left"`, and **`0.88 XLM-R + 0.12 Lexical`** blend | Zero overlap (`0` sample, `0` test); Unseen-Group Synthetic Composite **`0.9719`** (`A=0.9682, B=0.9771, C=0.9693, domain=0.9578, robust=0.9654, novel=1.0000`), Real OOF Composite **`0.8790`** → **Selected (Top 35 Finalist)** |

---

## V4 Final Error Analysis (`sample.csv` 5-Fold OOF)

![V4 Real Clean & Noisy OOF Confusion Matrices](versions/v4_final/error_analysis.png)

---

## Compliance & Reproducibility (Rules Sections 4, 5, 6, 8, 15)

* **Zero Test Data Contamination:** `test.csv` (`500,000` records) is never used for training, pseudo-labeling, clustering, TF-IDF/scaler fitting, threshold tuning, or domain adaptation. All models fit strictly on `sample.csv` (`86` rows) and the deterministic synthetic training generator (`SEED = 42`).
* **Open-Weight Models Only (HuggingFace Hub):**
  * `xlm-roberta-base` (`MIT` License)
  * `intfloat/multilingual-e5-small` (`MIT` License — V2/V3)
* **External APIs:** None (`0` API calls, `$0` cost; [`versions/v4_final/.env`](versions/v4_final/.env) is empty).

---

## Quick Reproduction (V4 Final)

1. Install dependencies (tested on Google Colab **Tesla T4 GPU**, Python 3.10+):
   ```bash
   pip install -r requirements.txt
   ```
2. Place competition files (`sample.csv`, `test.csv`, `sample_submission.csv`) under `./data/` (or `MyDrive/NeuraHack_prelim/data/` on Google Drive).
3. Run [`versions/v4_final/notebook.ipynb`](versions/v4_final/notebook.ipynb) end-to-end on a CUDA GPU to regenerate `submission.csv`.
