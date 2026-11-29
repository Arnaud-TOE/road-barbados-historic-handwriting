# R.O.A.D. Barbados Historic Handwriting Challenge — code package of team Arnaud_TOE

Line-level handwritten text recognition (HTR) of 17th–19th century Barbadian records. Thirteen vision-language models
(VLMs) fine-tuned with LoRA and one CTC recogniser (PP-OCRv6) read every Test line. A metric-aware selection then
combines their outputs: minimum-Bayes-risk (MBR) voting, a CTC likelihood term, a word-level search, and a final
near-tie rule.

| Submission reproduced by this package | File | Public LB | Private LB |
|---|---|---|---|
| sub14 (the submission scored on the private leaderboard, 8th place among 619 participants) | `docs/scored_submission/sub14_tie_joint_neartie.csv` (MD5 `fa2be01c9fefec30e19d4dfa940f1ea9`) | **0.931198346** | **0.927477219** |

```bash
bash install.sh                                   # 1. environments (uv, Python 3.12), checks
bash run_training.sh                              # 2. (optional, ~16 h on 1 RTX 4090) retrains every model -> models/
bash run_inference.sh                             # 3. weights -> Test predictions -> outputs/submission/final_submission.csv
bash run_inference.sh --competition-predictions   # 3'. CPU only, ~10 min: rebuilds the scored file byte for byte
```

### What this repository does and does not contain

This repository holds the **code package only**. Two things it deliberately leaves out, and how to put them back:

| Not in the repository | How to obtain it | Goes to |
|---|---|---|
| Competition data: `Train.csv`, `Test.csv`, `SampleSubmission.csv` and the 5 472 line images (435 MB) | download from the [challenge page](https://zindi.world/competitions/road-barbados-historic-handwriting-challenge) (a Zindi account is needed, as the challenge terms do not allow the data to be redistributed here) | `data/` and `data/images/` |
| Trained weights: 13 LoRA adapters + the fine-tuned PP-OCRv6, 5.43 GB | `bash download_weights.sh`, which `run_inference.sh` calls on its own — a [public Drive folder](https://drive.google.com/drive/folders/1CILAtB5sGlBKFI2p3x2nOhOXYlG9e3rc), no account needed (§7) | `models/<member>/` |

`data/folds.csv` is likewise not shipped; `scripts/make_folds.py` rebuilds it bit for bit from `Train.csv`
(seed 42, MD5 `467f05af4db30c5174aa939abc60eac3`), and `run_inference.sh` runs that step itself when the file is
missing. What **is** in the repository is every per-model Test prediction behind the scored submission
(`outputs/competition_predictions/`, 6.9 MB) and the scored submission itself
(`docs/scored_submission/`), so `bash run_inference.sh --competition-predictions` reproduces the leaderboard
file once the data and the PP-OCRv6 weights are in place. `bash install.sh` checks for the 5 472 images and stops
if `data/images/` is not filled in, so put the data there first.

Contents: [1 Overview](#1-overview-and-objectives) · [2 Architecture](#2-architecture) · [3 Data / ETL](#3-data-and-etl) ·
[4 Models](#4-models-data-modeling) · [5 Inference](#5-inference) · [6 Environment](#6-environment-hardware-and-dependencies) ·
[7 Weights](#7-model-weights) · [8 Configuration](#8-configuration) · [9 Outputs](#9-outputs) · [10 Run time](#10-run-time) ·
[11 Performance](#11-performance-metrics) · [12 Reproducibility](#12-reproducibility-and-verification) ·
[13 Errors and logging](#13-error-handling-and-logging) · [14 Maintenance](#14-maintenance-and-monitoring) ·
[15 Limitations](#15-limitations) · [16 Rules compliance](#16-rules-compliance) · [17 Package layout](#17-package-layout)

---

## 1. Overview and objectives

**Problem.** Each sample is one cropped line image from scanned historical documents; the target is its exact
transcription (original spelling, case and punctuation). Score = `1 − 0.5 · (word_edits / 12 + char_edits / 55)`,
with Levenshtein distances averaged over lines (`utils/metric.py`).

**Solution.**
1. *Recognisers.* 12 LoRA-fine-tuned VLMs from four open families (Qwen3.5 4B/9B, Qwen3-VL 4B/8B, Qwen2.5-VL 7B,
   Qwen3.8-27B in 4-bit), trained on the competition lines, and PP-OCRv6, a CTC line recogniser fine-tuned with
   kraken. One Qwen3.5-4B member also sees 10 000 synthetic StackMix lines built from word crops of the training images.
2. *Selection* (CPU). For each line, the candidates of all VLMs (top-1 and beam n-best) form a pool. The chosen string
   minimises `risk − 0.0075 · CTC`: `risk` is the expected leaderboard loss against the readings of 12 weighted
   voters, `CTC` the log-likelihood of the string under PP-OCRv6 for that image. A greedy word-level search can then
   build a string that no single model produced.
3. *Near-tie rule.* When the two best candidates are within 0.05 of the objective and ≥ 3 of 5 joint VLM + CTC
   decoders read the runner-up, the runner-up is output.

**Objectives.** Best leaderboard score with open-licence models only, a fully scripted and reproducible pipeline,
and a selection step that needs no extra training (a few weights and one λ chosen on a held-out fold).

## 2. Architecture

```
                         ┌──────────────────────── TRAINING (run_training.sh, GPU) ───────────────────────┐
 data/Train.csv ─┐       │                                                                                │
 data/images/ ───┼──► scripts/make_folds.py ──► data/folds.csv (5 folds; fold 0 = validation, 820 lines)   │
                 │       │                                                                                │
                 │       ├──► scripts/train_ppocr.py ──► PP-OCRv6 (kraken, CTC) ──► models/ppocr/          │
                 │       │          └──► scripts/word_align.py ──► scripts/stackmix.py ──► 10 000 lines ─┐ │
                 │       └──► scripts/train_vlm.py × 12 configs (LoRA) ◄── synthetic lines (sm4b only) ◄─┘ │
                 │                     └──► models/<member>/ (LoRA adapters; q27 also -> models/q27e0/)    │
                 │                                                                                        │
                 │       ┌──────────────────────── INFERENCE (run_inference.sh) ───────────────────────────┤
 data/Test.csv ──┘       │ download_weights.sh ──► models/ (public Google Drive, MD5-checked)             │
                         │ STAGE A (GPU) Test predictions -> outputs/predictions/<member>/                 │
                         │   train_vlm.py (prediction mode) ×9 · infer_vlm.py ×4 · predict_ppocr.py        │
                         │   dump_ctc.py -> PP-OCRv6 posteriors -> infer_vlm.py ctc_fusion=0.3 ×5 (joint)   │
                         │ STAGE B (CPU)                                                                  │
                         │   build_pool.py ──► pool of candidates (13 VLMs, top-1 / n-best)                │
                         │   select_hybrid.py ──► argmin risk − 0.0075·CTC + word-level search ──► sub09    │
                         │   near_tie.py ──► outputs/submission/final_submission.csv                      │
                         └────────────────────────────────────────────────────────────────────────────────┘
```

## 3. Data and ETL

**Extract.** Only the competition files (in `data/`, as downloaded from the competition page):

| File | Content | Size |
|---|---|---|
| `Train.csv` | `ID, Target` — 4 098 labelled lines | 334 KB |
| `Test.csv` | `ID` — 1 374 lines to transcribe (UTF-8 with BOM) | 25 KB |
| `SampleSubmission.csv` | submission schema `ID, Target` | 45 KB |
| `images/<ID>.jpg` | 5 472 line images (train + test), RGB JPEG | 435 MB |

Files are read once per run with pandas and PIL; no database, no external data.

**Transform** (all in code, nothing done by hand):
- `scripts/make_folds.py` → `data/folds.csv`: 5 folds stratified by scan batch (A: image height ≤ 150 px, B: taller,
  25 % of lines, harder) and by line length. Lines with near-duplicate transcriptions (normalised similarity ≥ 0.9)
  stay in the same fold. Seed 42; the shipped `data/folds.csv` is the file used in the competition (MD5
  `467f05af4db30c5174aa939abc60eac3`).
- Text: whitespace normalised to single spaces; no other change to the labels; no training row removed.
- Images for the VLMs: resized to a pixel budget (200 000 px, 400 000 px for member e3), aspect ratio kept, width ≤ 2048,
  height ≤ 320 (400 for e3), bicubic. Member e5 uses a cleaned version (`flatten_gray_contrast`: flat-field
  correction, grey levels, contrast stretch). Member fin_e4 trains with light photometric/geometric augmentation.
- PP-OCRv6: kraken's own pipeline (height normalisation, `--augment` during training).
- StackMix (member sm4b only): `scripts/word_align.py` finds the x-span of every word of the training lines (Viterbi
  CTC forced alignment under PP-OCRv6); `scripts/stackmix.py` renders 10 000 synthetic lines (50 % real texts with
  other crops of the same words, 30 % spliced texts, 20 % random word sequences), with crops height-normalised on the
  text band and paper colour matched. Only folds 1–4 are used (as text and crop sources).

**Load.** Batches are built on the fly from the CSV files and JPEGs (length-grouped shuffling for training, width-sorted
batches for inference). Intermediate results are CSV files: per-model predictions (`ID, rank, text, seq_score` or
`ID, Target`), the candidate pool, the selection output, and the submission.

## 4. Models (data modeling)

### 4.1 Recognisers of the final ensemble

All VLM members use the prompt *"Transcribe the handwritten text in this image exactly, preserving the original
spelling."*, LoRA α = 2r, dropout 0.05, AdamW (lr 2e-4, cosine, 5 % warm-up), effective batch 16, gradient clipping 1,
seed 42. Hyper-parameters: `configs/train/<member>.json`.

| Member | Base model (licence) | Recipe | Training data | Trained on (precision) | Fold-0 score* | Test output | Pool | Vote |
|---|---|---|---|---|---|---|---|---|
| fin_e2 | Qwen/Qwen3.5-4B (Apache-2.0) | LoRA r32 on LM + vision, 2 ep | all 4 098 lines | Kaggle T4 (fp16) | (0.907) | beam-3 n-best | n-best | 1 |
| fin_e4 | Qwen/Qwen3.5-4B | same + augmentation | all lines | Kaggle T4 (fp16) | (0.903) | beam-3 n-best | top-1 | 1 |
| fin_9b | Qwen/Qwen3.5-9B (Apache-2.0) | LoRA r32 LM + vision, 2 ep | all lines | Kaggle 2×T4 (fp16) | (0.909) | beam-3 n-best | n-best | 2 |
| e5 | Qwen/Qwen3.5-4B | LoRA LM + vision, cleaned images | folds 1–4 | Kaggle T4 (fp16) | 0.9034 | greedy | top-1 | 1 |
| e6 | Qwen/Qwen3.5-4B | LoRA LM + full fine-tuning of the vision tower (lr 2e-5) | folds 1–4 | Kaggle 2×T4 (fp16) | 0.9027 | greedy | top-1 | 1 |
| e3 | Qwen/Qwen3.5-4B | LoRA LM + vision, 400k-pixel images | folds 1–4 | Kaggle T4 (fp16) | 0.9028 | beam-3 n-best | top-1 | 1 |
| qvl | Qwen/Qwen3-VL-4B-Instruct (Apache-2.0) | LoRA r32 LM + vision, 2 ep | folds 1–4 | Lightning T4 (fp16) | 0.8983 | beam-3 n-best | n-best | – |
| e2x3 | Qwen/Qwen3.5-4B | LoRA LM + vision, 3 ep | folds 1–4 | Lightning T4 (fp16) | 0.9031 | beam-3 n-best | n-best | – |
| sm4b | Qwen/Qwen3.5-4B | LoRA LM + vision, + 3 278 StackMix lines per epoch | folds 1–4 + synthetic | RTX 4090 (bf16) | 0.9061 | beam-3 n-best | n-best | 1.5 |
| q27 | Qwen/Qwen3.8-27B (Apache-2.0) | QLoRA: NF4 LM, LoRA r16 LM + vision, paged AdamW 8-bit, 2 ep | folds 1–4 | RTX 4090 (bf16) | 0.9018 | beam-3 n-best | n-best | 1.5 |
| q27e0 | (same run, epoch-0 checkpoint) | | folds 1–4 | RTX 4090 | 0.8932 | greedy | top-1 | 1.5 |
| q3vl | Qwen/Qwen3-VL-8B-Instruct (Apache-2.0) | LoRA r32 LM + vision, AdamW 8-bit, 2 ep | folds 1–4 | RTX 4090 (bf16) | 0.9003 | beam-3 n-best | n-best | 1 |
| q25vl | Qwen/Qwen2.5-VL-7B-Instruct (Apache-2.0) | same | folds 1–4 | RTX 4090 (bf16) | 0.9063 | beam-3 n-best | n-best | 1 |
| ppocr | PP-OCRv6 medium, kraken 7.1.1 (Apache-2.0, Zenodo 21788410) | CTC fine-tuning, 12 ep, batch 4, augmentation, best checkpoint on fold 0 | folds 1–4 | Kaggle GPU | 0.8818 | greedy CTC | – | 4 |

\* Single-model score on fold 0 (820 lines): beam top-1 when a fold-0 n-best exists, greedy otherwise. Members trained
on all lines have no held-out score; the value in brackets is the same recipe trained on folds 1–4.

**Joint decoders** (near-tie rule only): sm4b, q27, q27e0, q3vl and q25vl decoded again with beam search scored by
`log P_VLM + 0.3 · log P_CTC(PP-OCRv6)` (CTC prefix probabilities in closed form, `scripts/infer_vlm.py`,
class `CTCPrefixFusion`; hybrid CTC/attention decoding, Watanabe et al. 2017).

### 4.2 Selection (CPU, `configs/ensemble.json`)
1. **Pool** (`scripts/build_pool.py`): union of the VLM candidates of each line (top-1, plus ranks 1–2 for "n-best"
   members): 18 738 candidates for 1 374 lines. PP-OCRv6 is not selectable (it always maximises its own CTC score).
2. **Objective**: `risk(c) − λ · CTC(c)`, λ = 0.0075. `risk(c)` = weighted mean of the per-line leaderboard loss between
   `c` and every voter's top-1 (vote weight w) and its ranks 1–2 (weight 0.3·w). `CTC(c)` = log P(c | image) under the
   fine-tuned PP-OCRv6, from one forward pass per line image (`utils/ctc.py`).
3. **Word-level hybrid search** (`scripts/select_hybrid.py`): from the best candidate, try every single-word
   substitution, deletion or insertion suggested by the word alignments of the pool candidates; keep the edit that
   lowers the objective the most; at most 6 edits.
4. **Near-tie rule** (`scripts/near_tie.py`): runner-up of step 2 if its objective is within δ = 0.05 of the best and
   ≥ 3 of the 5 joint decoders read it exactly (89 Test lines changed).
5. **Format** (`utils/submission.py`): IDs in Test.csv order, single spaces, degenerate repetition loops collapsed,
   non-empty texts.

### 4.3 Validation and model choice
- All decisions were taken on fold 0 (820 lines, models trained on folds 1–4), never on the public leaderboard alone.
- Vote weights, λ and the near-tie parameters were chosen on one random half of fold 0 and checked on the other half,
  over 20 random splits (the near-tie rule: +0.00039 held out, 18 of 20 splits positive).
- Many other ideas (about 190 logged experiments in total) were tested and rejected on fold 0: pseudo-labelling, GRPO,
  ROVER, learned rerankers, VLM verifiers, character language models, test-time augmentation, larger images, other
  model families, …

## 5. Inference

`run_inference.sh` (never trains):
1. `download_weights.sh`: downloads the weight archives of the members to predict that are missing from `models/`,
   checks size and MD5, extracts them.
2. **Stage A (GPU)**: Test predictions of each member from its trained weights, with the exact decoding settings of the
   competition (`configs/infer/<member>.json`):
   - the 9 members whose competition Test file was written at the end of their training run (fin_e2, fin_e4, fin_9b,
     e5, e6, qvl, e2x3, q3vl, q25vl) are re-run through the same code in *prediction mode* (`scripts/train_vlm.py`
     with `epochs = 0`, `init_adapter = models/<member>`: unmerged LoRA in float32, as at the end of training);
   - e3, sm4b, q27, q27e0 and the 5 joint decoders run with `scripts/infer_vlm.py` (adapter merged, as in the
     competition), PP-OCRv6 with the kraken command line (`scripts/predict_ppocr.py`).
3. **Stage B (CPU)**: pool → selection + word-level search → near-tie rule → `outputs/submission/final_submission.csv`
   (`ID, Target`, 1 374 rows, Test.csv order, UTF-8 without BOM, checked by `utils/submission.check_submission`).
4. The result is compared with the scored submission (`scripts/compare_submissions.py`); after stage A, each member's
   predictions are compared with the shipped competition predictions (`scripts/compare_predictions.py`).

**New data.** Put the new line images in `data/images/` and their IDs in `data/Test.csv`, then run
`bash run_inference.sh`. Output = one transcription per line; no confidence score is produced (the objective value of
the chosen string is in `outputs/ensemble/hybrid_test.csv` only implicitly).

**Fast path.** `bash run_inference.sh --competition-predictions` skips stage A and runs stage B on
`outputs/competition_predictions/` — the exact per-model Test files that produced the scored submission. It needs no
GPU and no weights except PP-OCRv6 (shipped in `models/ppocr/`), and reproduces the scored file byte for byte.

## 6. Environment, hardware and dependencies

| Where | Hardware | Software | Used for |
|---|---|---|---|
| Kaggle notebooks | 2 × NVIDIA T4 16 GB | Python 3.12, torch 2.10, transformers ≥ 5.17, peft 0.21 (fp16) | fin_e2, fin_e4, fin_9b, e5, e6, e3 (training + Test), PP-OCRv6 |
| Lightning AI Studio | 1 × NVIDIA T4 16 GB | torch 2.8.0+cu128, transformers 5.17, peft 0.21 (fp16) | qvl, e2x3 |
| Workstation | 1 × RTX 4090 24 GB, Intel i9-14900K (32 threads), 47 GB RAM, Windows 11 + WSL2 Debian 13, NVIDIA driver 581.42 | Python 3.12.14 (uv venvs), torch 2.10.0+cu128, transformers 5.17.0, peft 0.21.0, bitsandbytes 0.50.2, flash-linear-attention 0.5.2, kraken 7.1.1 (bf16) | sm4b, q27, q3vl, q25vl, joint decoders, CPU selection, package verification |

**Supported environment for this package**: Linux x86_64, one NVIDIA GPU with ≥ 24 GB memory (verified on an RTX 4090;
every inference step fits in 24 GB, fin_9b included). fin_9b and e6 were trained with the 2-GPU layer split on 2 × 16 GB:
with `TRAIN_GPUS=0,1` the same split is used; on a single GPU below 30 GB, `train_vlm.py` halves the micro-batch and
doubles the gradient accumulation (same effective batch of 16) and logs it (`single_gpu_fallback` in `log.json`).
NVIDIA driver supporting CUDA 12.8 (≥ 570), ≥ 32 GB RAM, disk: 15 GB for the
Python environments, ~140 GB for the base models (Hugging Face cache, `HF_HOME`), 6 GB for the weights, 10 GB for outputs.
Internet access is needed for the installation, the weights and the base models.

**Dependencies** (all free / open source):
- `requirements.txt` → `.venv_vlm`: the libraries used by the VLM scripts, pinned (torch, torchvision, transformers,
  peft, accelerate, bitsandbytes, flash-linear-attention, pandas, numpy, pillow, rapidfuzz, …).
- `requirements-ppocr.txt` → `.venv_ppocr`: kraken 7.1.1 and the libraries of the CPU ensemble steps, pinned. kraken
  pins dependency versions that differ from the VLM stack, hence two environments.
- `install.sh` creates both with uv (installed in `~/.local/bin` if missing; no sudo), with the PyTorch CUDA 12.8 wheel
  index for torch.

**Base models** (pretrained weights, downloaded automatically from the Hugging Face Hub at the first run, pinned to the
commit used in the competition through the `revision` field of every config; all allow commercial use):

| Model | Revision | Size | Licence |
|---|---|---|---|
| `Qwen/Qwen3.5-4B` | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` | 8.8 GB | Apache-2.0 |
| `Qwen/Qwen3.5-9B` | `c202236235762e1c871ad0ccb60c8ee5ba337b9a` | 26 GB | Apache-2.0 |
| `Qwen/Qwen3-VL-4B-Instruct` | `ebb281ec70b05090aa6165b016eac8ec08e71b17` | 8.3 GB | Apache-2.0 |
| `Qwen/Qwen3-VL-8B-Instruct` | `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b` | 17 GB | Apache-2.0 |
| `Qwen/Qwen2.5-VL-7B-Instruct` | `cc594898137f460bfe9f0759e9844b3ce807cfb5` | 16 GB | Apache-2.0 |
| `Qwen/Qwen3.8-27B` | `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0` | 65 GB | Apache-2.0 |
| PP-OCRv6 medium (kraken, B. Kiessling) | Zenodo record 21788410 (`train_ppocr.py` downloads it) | 64 MB | Apache-2.0 |

## 7. Model weights

The trained weights (LoRA adapters and the fine-tuned PP-OCRv6) are **not in this repository**. They are in a
**public Google Drive folder, downloadable without any account, login or access request**:

**https://drive.google.com/drive/folders/1CILAtB5sGlBKFI2p3x2nOhOXYlG9e3rc**

`bash download_weights.sh` (called by `run_inference.sh`) downloads each archive with `curl` from its Drive file id
(`configs/weights.tsv`), checks its size and MD5 and extracts it into `models/<member>/`. Manual alternative: download the
archives from the folder into `models/_download/` and run `bash download_weights.sh` (it then only checks and extracts).

| Archive (Drive folder) | Extracted to | Content | Size | MD5 |
|---|---|---|---|---|
| `fin_e2.tar` | `models/fin_e2/ (adapter_config.json, adapter_model.safetensors)` | Qwen3.5-4B LoRA, all lines | 312 MB | `937d499e05689cd5b2708c8d53597e29` |
| `fin_e4.tar` | `models/fin_e4/ (adapter_config.json, adapter_model.safetensors)` | Qwen3.5-4B LoRA + augmentation, all lines | 312 MB | `c5147eece9ebc08298a5df3811a13954` |
| `fin_9b.tar` | `models/fin_9b/ (adapter_config.json, adapter_model.safetensors)` | Qwen3.5-9B LoRA, all lines | 411 MB | `a6850725a715d830258dc538f557fa96` |
| `e5.tar` | `models/e5/ (adapter_config.json, adapter_model.safetensors)` | Qwen3.5-4B LoRA, cleaned images | 312 MB | `e74544e6a31143033f27d55499442249` |
| `e6.tar` | `models/e6/ (adapter_config.json, adapter_model.safetensors, vision_full.pt)` | Qwen3.5-4B LoRA + full vision tower (`vision_full.pt`) | 927 MB | `187246fa6abcbf5e25dd6b53860adb33` |
| `e3.tar` | `models/e3/ (adapter_config.json, adapter_model.safetensors)` | Qwen3.5-4B LoRA, 400k pixels | 312 MB | `d6d21ece746ee3f6d5dca80beb003716` |
| `qvl.tar` | `models/qvl/ (adapter_config.json, adapter_model.safetensors)` | Qwen3-VL-4B LoRA | 323 MB | `c21da464393e52d1391d98da8092242e` |
| `e2x3.tar` | `models/e2x3/ (adapter_config.json, adapter_model.safetensors)` | Qwen3.5-4B LoRA, 3 epochs | 312 MB | `8eca1d143de22dd9957e955ef67118e1` |
| `sm4b.tar` | `models/sm4b/ (adapter_config.json, adapter_model.safetensors)` | Qwen3.5-4B LoRA + StackMix | 312 MB | `23bd8d17fcaf262c0dc4aa6c59fa0fde` |
| `q27.tar` | `models/q27/ (adapter_config.json, adapter_model.safetensors)` | Qwen3.8-27B QLoRA, final | 499 MB | `920c8907069a21c200d9bd7563a3a1c6` |
| `q27e0.tar` | `models/q27e0/ (adapter_config.json, adapter_model.safetensors)` | Qwen3.8-27B QLoRA, epoch-0 checkpoint | 499 MB | `14ddcfa10009e08acdce9d13b8607df0` |
| `q3vl.tar` | `models/q3vl/ (adapter_config.json, adapter_model.safetensors)` | Qwen3-VL-8B LoRA | 420 MB | `ff0c7faff324d5bd22adef31b1755bcc` |
| `q25vl.tar` | `models/q25vl/ (adapter_config.json, adapter_model.safetensors)` | Qwen2.5-VL-7B LoRA | 415 MB | `ff4da5528d9d5479631a708c6c9f8b0e` |
| `ppocr.tar` | `models/ppocr/model_final.safetensors` | PP-OCRv6 fine-tuned | 64 MB | `dd8a59f848edd2115efe943ffd68ac01` |
| **total** | | 14 archives | **5.43 GB** | |

**Same weights for training and inference?** These archives are exactly the weights produced by our training runs
during the competition; `run_inference.sh` uses them to reproduce the scored submission. `run_training.sh` re-creates
weights with the same recipes and writes them to the same `models/<member>/` locations, so a later `run_inference.sh`
uses the retrained weights (they are not bit-identical to ours, see §12).

## 8. Configuration

Nothing needs to be edited in the scripts; all settings are in `configs/`:

| File | Content |
|---|---|
| `configs/env.sh` | paths (data, models, outputs), Python environments, GPU index (`GPU`, `TRAIN_GPUS`), CPU workers, Hugging Face cache (`HF_HOME`), Drive folder, members to train / predict (`TRAIN_MEMBERS`, `INFER_MEMBERS`), StackMix size, seed. Every value can be overridden from the environment, e.g. `GPU=1 bash run_inference.sh` |
| `configs/train/<member>.json` | every training hyper-parameter of a member (base model + revision, dtype, epochs, batch, LoRA rank, pixels, augmentation, …) |
| `configs/infer/<member>.json` | Test decoding of a member (adapter path, dtype, beams, batch, view, 4-bit, CTC fusion weight) |
| `configs/ensemble.json` | ensemble members and their files, pool use, vote weights, λ, n-best weight, maximum edits, near-tie δ / k, joint decoders |
| `configs/weights.tsv` | weight archives: file, size, MD5, Drive file id |

## 9. Outputs

| Path | Content |
|---|---|
| `outputs/submission/final_submission.csv` | **final submission** (`ID, Target`) |
| `outputs/predictions/<member>/` | stage A: Test predictions (`cands_test*.csv`: ID, rank, text, seq_score; `test_preds.csv`: ID, Target) and logs |
| `outputs/competition_predictions/<member>/` | shipped: the per-model Test predictions behind the scored submission |
| `outputs/ensemble/` | `pool_test.csv`, `hybrid_test.csv` (ID, start, hybrid, n_edits), `sub09_test.csv` (before the near-tie rule) |
| `outputs/ctc/` | PP-OCRv6 log-posteriors of the Test lines (joint decoders) |
| `outputs/train/<member>/` | training runs: `adapter/`, per-epoch checkpoints, fold-0 predictions, `log.json` |
| `outputs/stackmix_f0/` | synthetic lines (`synth.csv`, JPEGs) and word alignments |
| `outputs/logs/` | one log per step + `install.log`, `run_training.log`, `run_inference.log` |
| `docs/scored_submission/` | the submission scored on the leaderboard (reference for the comparisons) |

## 10. Run time

**Training** (`run_training.sh`). Times measured in the competition runs (from each run's `log.json`), on the
original hardware; the RTX 4090 column gives measured times of the same recipes retrained on one RTX 4090 when
available (all-folds retrains of 28 Sep 2026), otherwise an estimate (~).

| Step | Original hardware | Training | Held-out fold / n-best | Test predictions | One RTX 4090, end to end |
|---|---|---|---|---|---|
| ppocr | Kaggle GPU | 241 min (12 epochs) | 2 min | 4 min | ~1.5 h |
| stackmix (word alignment + 10 000 lines) | RTX 4090 | 2 min + 9 min | | | 11 min |
| fin_e2 | 1 × T4 | 2 × 72 min | – | 40 min | ~1 h |
| fin_e4 | 1 × T4 | 2 × 71 min | – | 38 min | ~1 h |
| fin_9b | 2 × T4 | 2 × 95 min | – | 46 min | ~2.5 h (single-GPU fallback) |
| e5 | 1 × T4 | 2 × 79 min | 2 × 13 min | (greedy) | 56 min |
| e6 | 2 × T4 | 2 × 57 min | 2 × 9 min | (greedy) | 38 min |
| e3 | 1 × T4 | 2 × 72 min | 2 × 9 min | 35 min (`infer_vlm.py`) | 50 min |
| qvl | 1 × T4 | 2 × 36 min | 2 × 5 + 15 min | 26 min | 30 min |
| e2x3 | 1 × T4 | 3 × 71 min | 3 × 7 + 21 min | 35 min | 43 min |
| sm4b | RTX 4090 | 2 × 18 min | 2 × 2 + 6 min | 7 min (`infer_vlm.py`) | 48 min |
| q27 (+ q27e0 checkpoint) | RTX 4090 | 2 × 68 min | 2 × 13 + 28 min | 46 + 21 min (`infer_vlm.py`) | ~3.5 h |
| q3vl | RTX 4090 | 2 × 15 min | 2 × 3 + 7 min | 11 min | 50 min |
| q25vl | RTX 4090 | 2 × 21 min | 2 × 3 + 7 min | 12 min | 64 min |
| **total** | | | | | **about 16 h on one RTX 4090** |

**Inference** (`run_inference.sh`), measured end to end on the RTX 4090 workstation (full clean-environment run,
6 October 2026, one GPU, members run one after another):

| Stage | Time |
|---|---|
| Stage A: Test predictions of 13 VLM/CTC members + 5 joint decoders (sequential, one RTX 4090) | 4 h 37 min |
| Stage B: candidate pool (1 s) + word-level hybrid search (4 min 7 s) + near-tie rule (4 min 5 s) | 8 min 13 s |
| **Total** (weights already downloaded) | **4 h 45 min** |
| `bash run_inference.sh --competition-predictions` (stage B only, shipped predictions) | 8 min 37 s |

Per-member Test-prediction time (this run): fin_e2 10.3 min, fin_e4 9.7 min, fin_9b 11.3 min, e5 7.5 min, e6 3.3 min,
e3 7.2 min, qvl 9.2 min, e2x3 9.6 min, sm4b 6.1 min, q27 40.7 min, q27e0 20.5 min, q3vl 10.9 min, q25vl 11.4 min,
ppocr 2.2 min, PP-OCRv6 CTC posteriors (joint decoders) 7.9 min, joint_sm4b 7.1 min, joint_q3vl 8.4 min,
joint_q25vl 9.3 min, joint_q27 42.1 min, joint_q27e0 42.3 min. Running members on several GPUs in parallel
(`INFER_MEMBERS` split across `run_inference.sh --stage-a-only` calls with different `GPU`) shortens this a lot.

**Other scripts**: `install.sh` 3–10 min (depends on the download speed; ~5 GB of wheels); `download_weights.sh`
~5 min at 20 MB/s (5.4 GB); base models (~140 GB) are downloaded once at the first use of each model.

## 11. Performance metrics

Metric: the competition score (`utils/metric.py`, `1 − 0.5·(W/12 + C/55)`, W/C = mean word/char edits per line).

| Step (fold 0, 820 lines) | Fold-0 score | Public LB |
|---|---|---|
| best single model (Qwen3.5-9B, beam) | 0.909 | |
| MBR over 6 VLMs | 0.917 | 0.9179 |
| + PP-OCRv6 vote (w = 4) | 0.922 | |
| + PP-OCRv6 CTC term (λ = 0.0075) | 0.9268 | 0.9277 |
| + word-level hybrid search | 0.9286 | 0.9292 |
| + sm4b, q27, q27e0 (w = 1.5) | 0.9312 | 0.9296 |
| + q3vl, q25vl (= "sub09") | 0.9320 | 0.9302 |
| + near-tie rule (= **sub14**, this package) | **0.9326** | **0.931198** (private **0.927477**, 11th) |

Batch B (tall images, 25 % of the lines) is the hard part: about 0.888 on fold 0 against 0.942 for batch A. Error
anatomy on fold 0: 94 % of the remaining loss is on lines that no recogniser reads exactly; case and punctuation
conventions are ~31 % of it.

## 12. Reproducibility and verification

**Seeds and determinism.** Seed 42 everywhere: `random`, `numpy`, `torch` (`train_vlm.py`), the fold split
(`make_folds.py`), PP-OCRv6 training (`ketos -s 42`), StackMix (`stackmix.py`), and `PYTHONHASHSEED=0` for the set
iteration order of the word-level search. Decoding is deterministic (beam search / greedy, no sampling); the selection
stage is pure CPU arithmetic in a fixed order.

**What reproduces what.**
- `run_inference.sh --competition-predictions` rebuilds the scored submission **byte for byte** from the shipped
  per-model predictions (the exact files of the competition run).
- `run_inference.sh` recomputes those predictions from the weights. The members trained and decoded on the RTX 4090
  use the same hardware and software as in the competition; the Kaggle / Lightning members were decoded on T4 GPUs in
  fp16, and another GPU generation uses other numerical kernels, so a few beam-search results can change. The ensemble
  absorbs most of such changes (see the agreement table below).
- `run_training.sh` re-creates the models with the same recipes; GPU non-determinism (atomic adds in attention /
  convolution backward passes) makes retrained weights close to, but not bit-identical with, the shipped ones.

**Verification in a clean environment (6 October 2026).** The ZIP was unpacked into a new directory on the RTX 4090
workstation (Debian 13 / WSL2, NVIDIA driver 581.42, no pre-existing environment), then:

| Step | Result |
|---|---|
| `bash install.sh` | OK: Python 3.12.14, torch 2.10.0+cu128, transformers 5.17.0, peft 0.21.0, kraken 7.1.1, GPU detected |
| `bash run_inference.sh --competition-predictions` | **IDENTICAL to the scored submission** (MD5 `fa2be01c9fefec30e19d4dfa940f1ea9`), 8 min 37 s: pool 1 s, selection + word search 4 min 22 s (4 workers), near-tie rule 4 min 14 s (89 lines switched) |
| `bash run_inference.sh` (full run: `download_weights.sh` + stage A on all 18 GPU members + stage B) | **1 line out of 1374 differs** from the scored submission (MD5 `ded88f835d2fc5127169bf111133759a`, 4 h 45 min total); 90 lines switched by the near-tie rule (vs 89 from the shipped predictions) |

**The one differing line** (`ID wqzPqv2ppsCNGwiL`): reproduced *"that they Saw Daniell Densberry..."* vs scored
*"that they Sam Daniell Densberry..."* — a single word, from re-decoding one of the Kaggle/Lightning (T4, fp16)
members on different GPU hardware (RTX 4090 kernels round beam scores slightly differently in fp16; see "What
reproduces what" above). It does not come from the five members trained and decoded on the RTX 4090 in the
competition (sm4b, q27, q27e0, q3vl, q25vl) or their joint decoders, which are **100 % identical**, top-1 and n-best,
to the shipped predictions.

**Per-member agreement with the shipped competition predictions** (`scripts/compare_predictions.py`, same run):

| Member | Same top-1 | Same n-best | Member | Same top-1 | Same n-best |
|---|---|---|---|---|---|
| fin_e2 (Kaggle) | 98.9 % | 96.1 % | q3vl (RTX 4090) | 100.0 % | 100.0 % |
| fin_e4 (Kaggle) | 99.2 % | 96.8 % | q25vl (RTX 4090) | 100.0 % | 100.0 % |
| fin_9b (Kaggle) | 99.7 % | 96.7 % | qvl (Lightning) | 99.4 % | 96.4 % |
| e5 (Kaggle) | 99.3 % | 99.3 % | e2x3 (Lightning) | 99.8 % | 97.5 % |
| e6 (Kaggle) | 99.5 % | 99.7 % | joint_sm4b (RTX 4090) | 100.0 % | 100.0 % |
| e3 (Kaggle) | 98.9 % | 96.1 % | joint_q3vl (RTX 4090) | 100.0 % | 100.0 % |
| ppocr (Kaggle, CPU decode) | 98.3 % | 98.3 % | joint_q25vl (RTX 4090) | 100.0 % | 100.0 % |
| sm4b (RTX 4090) | 100.0 % | 100.0 % | joint_q27 (RTX 4090) | 100.0 % | 100.0 % |
| q27 (RTX 4090) | 100.0 % | 100.0 % | joint_q27e0 (RTX 4090) | 100.0 % | 100.0 % |
| q27e0 (RTX 4090) | 100.0 % | 100.0 % | | | |

This confirms the design predicted in "What reproduces what": members decoded on the **same hardware and software**
as the competition run (RTX 4090) are bit-for-bit reproducible; members originally decoded on Kaggle/Lightning T4 GPUs
and re-decoded here on an RTX 4090 keep ≥ 98.3 % of their exact top-1 outputs, and the ensemble absorbs nearly all of
the remaining differences (1 line out of 1374, 0.07 %, in the final submission).

## 13. Error handling and logging

- Every shell script runs with `set -euo pipefail` and an `ERR` trap that prints the failing command and line; each step
  runs through `run_step` (`utils/common.sh`), which writes the step output to its own log in `outputs/logs/`, prints
  its duration, and on failure shows the last 30 lines of that log and stops.
- `install.sh` checks the imports, the CUDA device and the presence of the 5 472 images; `run_*.sh` check that the
  environments exist; `download_weights.sh` checks size and MD5 of every archive and the extracted files, and tells how to
  download manually if Drive refuses a download (quota page) — a wrong file can never be used silently.
- Python scripts assert their inputs (adapter present, pool covering every Test line, IDs unique and complete, non-empty
  texts) and the final file is validated against `Test.csv` (`check_submission`).
- Training logs (`outputs/train/<member>/log.json`) keep the full configuration, per-epoch loss, fold-0 score by batch,
  timings and hardware; inference logs keep the configuration and timings (`infer_log.json`).
- Training skips non-finite losses (logged) and saves a checkpoint after each epoch (an interrupted run loses at most one
  epoch).

## 14. Maintenance and monitoring

- **Monitoring**: track the per-batch score (A/B) of each recogniser on a labelled hold-out (the training logs report
  it), the share of lines where the selection departs from every model (word-search edits), and the agreement between
  members (`scripts/compare_predictions.py` style); a drop in agreement signals a domain shift (new hands, new scans).
- **Updating**: new labelled lines are added to `data/Train.csv` + `data/images/`; re-run `scripts/make_folds.py`,
  then `run_training.sh` (one member at a time is possible: `bash run_training.sh sm4b`); the ensemble weights and λ
  can be kept (they proved stable) or re-chosen on fold 0.
- **Versioning**: each model is identified by its config file, its base-model revision and the MD5 of its archive
  (`configs/weights.tsv`); outputs are deterministic files under `outputs/`.
- **Scaling**: stage A is embarrassingly parallel across members and GPUs (`INFER_MEMBERS`, `GPU`), stage B across
  CPU processes (`ENSEMBLE_WORKERS`). A lighter deployment can drop members from `configs/ensemble.json` (each member
  adds little on its own; the ensemble degrades gracefully, at the cost of a re-check on fold 0).

## 15. Limitations

- Heavy: 13 VLMs (up to 27B) — about 3 h of GPU for the Test predictions and ~140 GB of base models.
- Retraining is not bit-exact: GPU kernels, precision (fp16 on T4 / bf16 on RTX 4090) and data-loader order on other
  hardware give slightly different weights; the downloaded weights are needed to reproduce the leaderboard file.
- The fold-0 score over-estimates the leaderboard (only part of the late fold-0 gains transferred to the public LB).
- Batch B (tall, faded lines) and case / punctuation conventions remain the main error sources.
- fin_9b and e6 were trained on 2 GPUs; on one 24 GB GPU their training uses micro-batch / accumulation 2 × 8 instead of
  4 × 4 (same effective batch, not the exact competition configuration).

## 16. Rules compliance

- Data: only the competition data (`Train.csv`, `Test.csv`, `images/`); no external dataset, no manual labelling, no
  paid API; Test images are used only for inference.
- Pretrained weights: only models whose licence allows commercial use (table in §6). PP-OCRv6 and Qwen3.5 were
  explicitly accepted by Zindi staff in the challenge discussion; StackMix from training images was allowed by staff
  (thread 34514).
- Training rows removed: none.
- Free compute only (Kaggle, Lightning AI free tiers, personal workstation).

## 17. Package layout

```
road-barbados-historic-handwriting/
├── README.md                     this file
├── LICENSE                       MIT, code only
├── install.sh                    environments + checks
├── run_training.sh               complete training workflow (PP-OCRv6, StackMix, 12 VLM trainings)
├── run_inference.sh              complete inference workflow (weights -> stage A -> stage B -> submission)
├── download_weights.sh           public Drive download + MD5 check + extraction into models/
├── requirements.txt              VLM environment (pinned)
├── requirements-ppocr.txt        PP-OCRv6 / ensemble environment (pinned)
├── configs/                      env.sh, ensemble.json, weights.tsv, train/*.json, infer/*.json
├── data/                         Train.csv, Test.csv, SampleSubmission.csv, folds.csv, images/  (not in the repo)
├── models/                       <member>/ filled by download_weights.sh or run_training.sh  (not in the repo)
├── scripts/                      make_folds, train_vlm, infer_vlm, train_ppocr, predict_ppocr, word_align, stackmix,
│                                 dump_ctc, build_pool, select_hybrid, near_tie, compare_predictions, compare_submissions
├── utils/                        metric.py, submission.py, systems.py, ctc.py, common.sh
├── outputs/                      competition_predictions/ (in the repo), submission/, predictions/, ensemble/, logs/, …
└── docs/                         scored_submission/sub14_tie_joint_neartie.csv
```

Mapping to the competition run names (as in our logs): fin_e2 / fin_e4 = Kaggle `fin-4b-a/fin_e2|fin_e4`, fin_9b =
`fin-9b-a/fin_9b_vis`, e5 = `b2-4b-aug-clean/e5_vis_clean`, e6 = `e6-4b-visfull`, e3 = `b1-4b-vision/e3_vis_px400`
(Test: `qvl4b-e3test/inf_e3_test`), qvl = Lightning `qvl4b_vis_f0`, e2x3 = Lightning `e2_3ep_f0`, ppocr = Kaggle
`kraken-gpu-f0`, sm4b = `sm4b_f0` (Test `sm4b_test`), q27 / q27e0 = `q38_27b_f0` adapter / adapter_ep0 (Test
`q38_27b_test` / `q38_27b_e0_test`), q3vl = `q3vl8b_f0`, q25vl = `q25vl7b_f0`, joint_* = `jt_*`.
