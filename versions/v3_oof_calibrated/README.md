# ScamShield BD: Multilingual Conversation Intelligence

**Competition:** NSUCEC NeuraHack 2026 — Preliminary Round  
**Team Name:** `ArchiTech`  
**Team Members:** `SwadThe Boss` (Team Leader), `Mahiruddin Chy`, `Saiful_Islam`

---

## 1. Methodology, Pipeline & Validation Strategy

To classify Bangladeshi SMS and multi-turn chat conversations (`ScamShield BD`) across **English, Bangla Unicode, Banglish, and mixed-language text** (`test.csv`: 500,000 rows; `sample.csv`: 86 labeled rows) strictly without using `test.csv` for training or adaptation:

1. **Preprocessing & Adversarial Canonicalization:**
   - Normalized text using Unicode `NFKC`, stripped invisible zero-width characters (`\u200b`–`\u200f`, `\u2060`, `\ufeff`), mapped Cyrillic and Greek homoglyphs to Latin equivalents, unified defanged URLs (`hxxps://...[.]...`), collapsed elongated alphabetic repetitions (`[A-Za-z]` 3+ → 2, preserving `|||` turn delimiters and numeric amounts), and extracted 26 strictly per-row structural/adversarial cues (including pure-gibberish detection).
2. **Reproducible Synthetic Training Data (`4,292` rows, Zero Test Overlap):**
   - Generated a balanced, deterministic trilingual synthetic corpus (`SEED = 42`) derived from the Section 2/4/5/6/7 problem specifications—covering single messages, 6–12 turn `|||` threads, formal emails, `[Group]` chats, `Caller:` transcripts, hard legitimate traps (OTP warnings, ride PINs, HR NID interviews, COD deliveries, scam-warning quotes, noise-only gibberish), priority overrides, and realistic adversarial corruptions.
   - Programmatically verified **zero overlap (`0` rows)** with both `sample.csv` and `test.csv`.
3. **Validation Strategy (Leak-Free):**
   - Evaluated via **5-Fold Stratified CV** on `sample.csv` (both Clean and Adversarial-Noisy splits) alongside **5-Fold `StratifiedGroupKFold`** over synthetic template groups (`Real Clean+Noisy Macro-F1 = 0.9876`, `Task B F1 = 0.9403`, `Task C F1 = 0.9353`, `Real Composite = 0.9692`, `Unseen-Group Synthetic Composite = 0.9985`).
4. **4-Family Multi-Task Ensemble & Post-Processing:**
   - **Multi-Task `xlm-roberta-base`:** Joint `(label, techniques, action)` heads with mean + attention pooling, differential learning rates, best-epoch checkpointing, and FP16 length-sorted dynamic batching (`max_len = 256`).
   - **Multi-Task `intfloat/multilingual-e5-small`:** Same multi-task architecture and training setup.
   - **Multi-Channel Lexical TF-IDF (`LogisticRegression`):** Word (`1–2`), `char_wb` (`3–5`), last-turn word (`1–2`), and 26 structural features.
   - **`TruncatedSVD(128)` + 26 Structural Features (`LightGBM`):** Tree ensemble on dense lexical projections and adversarial features.
   - **Decoding & Calibration:** Real-OOF-anchored blend weights, per-technique `T1..T6` thresholds, disagreement-aware temperature-scaled confidence calibration (`1 - Brier`), and deterministic `0`/`5` ↔ `NONE`/`0` consistency.
5. **Model Justification & Limitations:**
   - *Why this ensemble:* Combining deep multilingual transformers (which understand 12-turn context, hard legitimate warnings, and unseen brands) with canonicalized lexical/GBDT models balances semantic generalization with exact Bangla/Banglish keyword resilience while scoring 500,000 rows quickly on a single T4 GPU (`4.04s` post-processing, `0.0081 ms/row`).
   - *Limitations:* Because only 86 real labeled samples exist, rare technique distinctions (`T1` vs generic sender, `T5` subtle urgency) rely partially on synthetic template diversity and OOF threshold tuning.

---

## 2. Declaration of Libraries, External Resources & API Usage

* **External Datasets:** None (strictly `sample.csv` + in-notebook deterministic synthetic corpus; `test.csv` is never used for training, pseudo-labeling, clustering, or domain adaptation).
* **Pretrained Models (Open-Weight, HuggingFace Hub):**
  * `xlm-roberta-base` — MIT License (Provider: FacebookAI / HuggingFace Hub)
  * `intfloat/multilingual-e5-small` — MIT License (Provider: intfloat / HuggingFace Hub)
* **API-Dependent Steps & Costs:** None (`0` external API calls; `$0` cost; `.env` is intentionally empty).
* **Required Libraries & Environment (tested on Google Colab Tesla T4 GPU, Python 3.10+, PyTorch `2.14.1+cu130`, Pandas `2.2.3`):**
  ```bash
  pip install numpy pandas scipy scikit-learn lightgbm torch transformers matplotlib seaborn python-dotenv
  ```

---

## 3. Random Seeds & Reproduction Instructions

* **Random Seed:** `SEED = 42` fixed across Python `random`, `PYTHONHASHSEED`, `numpy`, and `torch` (`manual_seed` + `manual_seed_all`).
* **How to Run:**
  1. Place `sample.csv`, `test.csv`, `sample_submission.csv`, `notebook.ipynb`, and `.env` in the working directory (or inside `data/` or `MyDrive/NeuraHack_prelim/data/` on Google Colab).
  2. Run all cells in `notebook.ipynb` on a CUDA GPU runtime (e.g., Colab T4 or Kaggle P100/T4).
  3. On a clean run without prior cache files, all 4 model families train deterministically from scratch, run all compliance/validation assertions, and output `submission.csv` (`500,000` rows) to `outputs_v3/submission.csv`.
