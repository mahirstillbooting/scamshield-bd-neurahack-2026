# ScamShield BD: Multilingual Conversation Intelligence

**Competition:** NSUCEC NeuraHack 2026 — Preliminary Round  
**Team Name:** `ArchiTech`  
**Team Members:** `SwadThe Boss` (Team Leader), `Mahiruddin Chy`, `Saiful_Islam`

---

## 1. Methodology, Pipeline & Validation Strategy

To classify Bangladeshi SMS and multi-turn chat conversations (`ScamShield BD`) across **English, Bangla Unicode, Banglish, and mixed-language text** (`test.csv`: 500,000 rows; `sample.csv`: 86 labeled rows) strictly without learning from `test.csv`:

1. **Adversarial Canonicalization & De-Obfuscation:**
   - Strips zero-width invisible characters (`\u200b`–`\u200f`, `\u2060`, `\ufeff`, `\u00ad`) **before** Unicode `NFKC` + `NFC` normalization so decomposed Bangla nuktas re-compose cleanly (`আয‌়` → `আয়`).
   - Maps Cyrillic/Greek homoglyphs to Latin equivalents, decodes defanged URLs (`h77p5://`, `hxxps://`, `[]`, `[.]`), decodes mixed-digit leetspeak (`4ir73l`, `b4nk`, `5k1tto`, `p1n`, `0tp`, `7h3`) while preserving transaction/order codes (`EJTUMK314F`), normalizes masked phone numbers into `<PHONE>`, normalizes ALL-CAPS messages (`>65%` uppercase), and extracts 26 structural/adversarial features (including punctuation-aware pure-gibberish detection).
2. **Full-Spectrum Domain-Authentic Synthetic Corpus (`13,083` Rows, `SEED = 42`):**
   - Deterministically synthesizes a balanced trilingual & multi-channel corpus (`13,083` rows across all 6 classes) covering Priority-1 credential-harvesting conflict rules (`Parcel/Prize/Job/Scholarship/Remittance + PIN/OTP/CVV/NID` → Class 1), hard legitimate distinctions (2FA OTP warnings, MFS agent cash-out chats, buyer-seller COD chats, university tuition portal notices, HR shortlist/offer letters, Banglish send/cash-out receipts with `fee Tk`, Bangla utility bills, multi-turn scam-warning reports, and noise-only gibberish), unseen/novel scenarios (government stipend/allowance advance-fees, AnyDesk/TeamViewer remote code traps, AI arbitrage bots, Ludo cash doubling, USDT airdrops, brand-ambassador/relief-volunteer hiring fees), cross-class suffix distractors, multi-turn threads with neutral ending replies, and realistic corruptions including missing spaces (`space_drop`), leetspeak, homoglyphs, zero-width insertion, typos, and emojis.
   - Programmatically verified **zero overlap (`0` rows)** with both `sample.csv` and `test.csv`.
3. **Validation & Model Architecture:**
   - **Validation:** 5-Fold Stratified CV on `sample.csv` (Clean + Adversarial Noisy) paired with 5-Fold `StratifiedGroupKFold` across synthetic template groups.
   - **Models:** Multi-Task `xlm-roberta-base` (mean + attention pooling, `max_len=256` with `truncation_side="left"` fitting full 12-turn threads, `9×` real-fold weighting, per-fold checkpoint resume, FP16 sorted batch-`512` inference averaged over 3 folds) blended (`0.88` / `0.12`) with regularized multi-channel Lexical TF-IDF (`LogisticRegression`).
   - **Post-Processing:** Real-anchored `T1..T6` thresholds (`70%` real OOF + `30%` synthetic group OOF), neural-anchored confidence calibration (`1 - Brier`), pure-gibberish Class `0` safeguard, and deterministic `0`/`5` ↔ `NONE`/`0` consistency.

---

## 2. External Models, Libraries & Compliance (Rules Sections 4, 5, 6, 8)
* **External Datasets:** None. `test.csv` is strictly excluded from training, pseudo-labeling, clustering, and domain adaptation.
* **Pretrained Models:** `xlm-roberta-base` — MIT License (Provider: FacebookAI / HuggingFace Hub).
* **API Usage:** None (`0` API calls, `$0` cost; `.env` is intentionally empty).
* **Required Libraries (`Python 3.10+`, tested on Google Colab T4 GPU):**
  ```bash
  pip install numpy pandas scipy scikit-learn torch transformers matplotlib seaborn python-dotenv
  ```

---

## 3. Random Seeds & Reproduction Instructions
* **Random Seed:** `SEED = 42` fixed across `random`, `PYTHONHASHSEED`, `numpy`, and `torch`.
* **Running:** Place `sample.csv`, `test.csv`, `sample_submission.csv`, `notebook.ipynb`, and `.env` in the working directory (or `MyDrive/NeuraHack_prelim/` on Colab with data in `data/`) and run all cells on a T4 GPU to generate `outputs_v4/submission.csv`.
