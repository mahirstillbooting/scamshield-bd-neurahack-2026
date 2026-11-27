# ScamShield BD: Multilingual Conversation Intelligence

**Competition:** NSUCEC NeuraHack 2026 â€” Preliminary Round  
**Team Name:** `[Your_Team_Name]` *(replace with your team name when creating `NeuraHack_Preli_<Team_Name>.zip`)*

---

## 1. Approach Summary
To solve conversation-level scam detection (`ScamShield BD`) across **English, Bangla Unicode, Banglish, and mixed-language messages** (`test.csv`: 500,000 rows, `sample.csv`: 86 labeled rows) strictly without using `test.csv` for training or adaptation:

1. **Adversarial-Robust Text Canonicalization & Feature Extraction:**
   - Normalized NFKC text, stripped zero-width invisible characters (`\u200b`â€“`\u200f`, `\u2060`, `\ufeff`), mapped Cyrillic & Greek homoglyphs to Latin equivalents, unified defanged URLs (`hxxps://...[.]...`), collapsed repeated alphabetic letters (`[A-Za-z]` 3+ â†’ 2, preserving `|||` and numeric amounts), and extracted 26 structural/adversarial cues (including pure-gibberish detection).
2. **Reproducible Domain-Authentic Synthetic Corpus & Noise Injection:**
   - Generated a balanced trilingual & multi-channel synthetic corpus (`4,200+` rows) covering single SMS, 6â€“12 turn `|||` threads, formal emails, `[Group]` chats, `Caller:` transcripts, hard legitimate traps (real OTP warnings, trip PINs, HR NID interviews, COD deliveries, scam-warning quotes, noise-only gibberish), priority overrides, precise `T1`/`T5` tagging, and realistic adversarial corruptions.
   - Programmatically verified **zero overlap** with both `sample.csv` and `test.csv`.
3. **4-Family Multi-Task Ensemble & Meta-Calibration:**
   - **Multi-Task `xlm-roberta-base` (`MIT`)** jointly predicting `(label, techniques, action)` with attention pooling, differential LRs, best-epoch checkpointing, and FP16 length-sorted dynamic batching.
   - **Multi-Task `intfloat/multilingual-e5-small` (`MIT`)** jointly predicting `(label, techniques, action)`.
   - **Multi-Channel Lexical TF-IDF (`Word 1-2` + `Char_wb 3-5` + `Last-Turn`) `LogisticRegression`.**
   - **`TruncatedSVD(128)` + 26 Structural Features `LightGBM`.**
   - Optimized convex ensemble weights on 5-Fold OOF, tuned per-technique `T1..T6` thresholds, fitted a logistic meta-calibrator (`1 - Brier`) over probability/margin/entropy/disagreement, and enforced strict `0`/`5` â†” `NONE`/`0` consistency.

---

## 2. External Models & Resources Disclosed (Rules Sections 4, 6, 8)
All external models are publicly available open-weight models on HuggingFace Hub; **no API keys** are used:
* `xlm-roberta-base` (MIT License)
* `intfloat/multilingual-e5-small` (MIT License)
* **Libraries:** `numpy`, `pandas`, `scipy`, `scikit-learn`, `lightgbm`, `torch`, `transformers`, `matplotlib`, `seaborn`, `python-dotenv`.
* **`.env`:** Included as an empty file (no external API keys required).

---

## 3. Reproducibility & Execution Instructions
* **Random Seed:** `SEED = 42` across `random`, `numpy`, and `torch`.
* **Recommended Hardware:** Google Colab T4 GPU (or Kaggle P100/T4 GPU) for fast 500k inference (~25â€“30 min end-to-end).
* **Running in Google Colab:**
  1. Upload `notebook.ipynb` and the `data/` folder (or `nsucec-neurahack-2026-preliminary.zip`) to Google Drive under `MyDrive/NeuraHack_prelim/data/`.
  2. Open `notebook.ipynb` in Google Colab, set **Runtime â†’ Change runtime type â†’ T4 GPU**, and run all cells.
  3. Final predictions are saved automatically to `MyDrive/NeuraHack_prelim/outputs/submission.csv`.
