# Automated Curation, Vision Training & LLM Data Auditing

An end-to-end pipeline that **scrapes** images with Playwright, **auto-labels**
them with foundation models (Grounding DINO + SAM), **trains a from-scratch CNN**
detector in PyTorch, and **audits** the dataset and training run with an
**agentic RAG system** (vector retrieval + LLM tool calling).

Target domain: **industrial robot arms** (classes: `robot arm`, `gripper`).

```
 Playwright ─► images/ ─► Grounding DINO ─► SAM masks ─► curation ─► COCO JSON ─► validate
 (Phase 1)                 (boxes)          (polygons)   (NMS, size,  (strict)       │
                                                          mask-fill)                 ▼
                    metrics.jsonl ◄─ train.py (ArmNet, custom loss/loop) ◄─ dataset.py (OpenCV)
                         │                (Phase 2)                         letterbox/affine/flip
                         ▼
               chunk + embed ─► vector store ─► retrieval ─► LLM ◄─► Python tools
                                                 (Phase 3: llm_auditor.py)
```

## Contents

1. [Quick start](#1-quick-start)
2. [First real run - step-by-step checklist](#2-first-real-run---step-by-step-checklist)
3. [What has been verified, and how](#3-what-has-been-verified-and-how)
4. [Repository layout](#4-repository-layout)
5. [Phase 1 - Collection, auto-labeling, COCO, preprocessing](#5-phase-1---collection-auto-labeling-coco-preprocessing)
6. [Phase 2 - Custom training](#6-phase-2---custom-training)
7. [Phase 3 - Agentic RAG data auditor](#7-phase-3---agentic-rag-data-auditor)
8. [Demo run (logged)](#8-demo-run-logged)
9. [Troubleshooting](#9-troubleshooting)
10. [Known limitations](#10-known-limitations)

---

## 1. Quick start

Requires **Python 3.12 or newer** (the pinned `numpy`/`scipy` need it; 3.12 is the
version everything was tested on), ~8 GB free disk, and internet access for the real run.

```bash
git clone <your-repo-url> && cd <repo>
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
playwright install chromium          # Linux/CI: playwright install --with-deps chromium

python scripts/preflight.py --download-models   # checks the machine + pre-fetches models
python scripts/smoke_test.py                    # ~2 min, offline, proves the install works

export ANTHROPIC_API_KEY=...         # Windows: setx / $env:ANTHROPIC_API_KEY="..."
python scripts/run_pipeline.py --backend anthropic   # scrape -> label -> train -> audit
```

Run the stages individually:

```bash
python collect_and_annotate.py scrape   --out-dir data --target 180
python collect_and_annotate.py annotate --out-dir data
python train.py --ann data/annotations.json --image-dir data/images
tensorboard --logdir runs
python llm_auditor.py --coco data/annotations.json \
    --metrics runs/armnet/metrics.jsonl --backend anthropic --demo
python llm_auditor.py --backend anthropic --query "Which boxes look wrong?"
ruff check . && pytest              # quality gates (61 tests)
```

---

## 2. First real run - step-by-step checklist

Some steps can only be done on a machine with internet access (live website,
model downloads, LLM APIs, optionally a GPU). They are listed here in order, each
with the command, what success looks like, and the first thing to try if it fails.
Tick each box; paste the final logs into [section 8](#real-data-run-paste-your-logs-here).

### Step 0 - Environment

- [ ] `pip install -r requirements.txt` and `playwright install chromium`
- [ ] `python scripts/preflight.py --download-models`
  **Success:** no `FAIL` lines (warnings about CPU-only / missing API key are OK).
  **If Commons/Hugging Face show UNREACHABLE:** you are behind a proxy/firewall -
  set `HTTPS_PROXY`, or run the scrape/download on another network. Behind a
  corporate proxy also set `HF_ENDPOINT` / `REQUESTS_CA_BUNDLE` as needed.
- [ ] Edit the contact e-mail in `USER_AGENT` (top of `collect_and_annotate.py`).
  Wikimedia asks automated clients to identify themselves.

### Step 1 - Live scraping (Phase 1.1)

```bash
python collect_and_annotate.py scrape --out-dir data --target 180
```

**Success:** log lines `[n/180] img_XXXX.jpg`; afterwards `data/images/` holds
**>= 150** `.jpg` files and `data/scrape_manifest.json` lists the source page of each.

| Symptom | Fix |
|---|---|
| Fewer than 150 images | add more queries: `--queries "robot arm" "robotic manipulator" "FANUC robot" ...`; lower `--min-long-side 800 --min-short-side 500`; raise `--target` |
| `HTTP 429` warnings | increase politeness: `--delay 2.0` and re-run (existing files are overwritten from `img_0000`) |
| 0 images and no errors | Commons markup may have changed: run with `--headed`, open a search page and a `File:` page in DevTools, and update the selectors in `CommonsScraper._collect_file_links` / `_parse_file_page` |
| `Executable doesn't exist` | `playwright install chromium` (Linux: `--with-deps`) |

Spot-check a few images in `data/images/` - search results contain some noise;
irrelevant images are removed automatically in Step 2 if nothing is detected.

### Step 2 - Zero-shot annotation (Phase 1.2-1.3)

```bash
python collect_and_annotate.py annotate --out-dir data
```

First run downloads Grounding DINO (tiny) and SAM (base), ~1.2 GB. Slow on CPU;
a GPU is used automatically when available.

**Success:** `data/annotations.json` (COCO), `data/annotation_report.json` with
`"validation": "passed"`, `data/preview/*.jpg`, `data/annotation_scores.json`.
Open 10-20 previews and check that boxes/masks sit on the robots/grippers.

| Symptom | Fix |
|---|---|
| `No object was detected in any of the N images` | lower `--box-threshold 0.25 --text-threshold 0.2`; confirm Step 1 images show robot arms |
| Many images in `images_skipped` | same as above; or change prompts: `--prompts "robot arm" "gripper" "robotic hand"` (each prompt becomes a COCO category) |
| Boxes good, masks poor | try a larger SAM: `--sam-id facebook/sam-vit-large`; or `--no-sam` for boxes only |
| `CUDA out of memory` | the labeler processes one image at a time; close other GPU jobs or use CPU (`CUDA_VISIBLE_DEVICES=`) |

Make sure `annotation_report.json` shows `images_annotated >= 150` for the
assignment's minimum (if you scraped 180 and some were skipped, scrape more).

### Step 3 - Training (Phase 2)

```bash
python train.py --ann data/annotations.json --image-dir data/images
tensorboard --logdir runs        # open http://localhost:6006
```

On GPU add `--device cuda --amp --num-workers 4`. Apple silicon: `--device mps`.

**Success:** per-epoch log lines (`train`, `val`, `AP50`), `runs/armnet/metrics.jsonl`,
`summary.json`, `best.pt`; in TensorBoard the *Images* tab shows
`train/augmented_samples` and `val/predictions` for each epoch.

| Symptom | Fix |
|---|---|
| Out of memory | `--batch-size 8` (or 4) / `--input-size 224` / `--base-width 24` |
| AP50 stays ~0 | check Step 2 previews; try `--lr 1e-3 --epochs 100 --patience 25` |
| Stops very early | `--patience` counts epochs without validation-loss gain; raise it |
| Weights & Biases instead of TensorBoard | `wandb login`, then `--tracker wandb` (`WANDB_MODE=offline` works without an account) |

### Step 4 - LLM auditor with a real model (Phase 3)

```bash
export ANTHROPIC_API_KEY=...       # or: export OPENAI_API_KEY=... and --backend openai
python llm_auditor.py --coco data/annotations.json \
    --metrics runs/armnet/metrics.jsonl --backend anthropic --demo
```

**Success:** console shows, for each of 4 questions, the retrieved chunk ids, the
tool calls and a written answer; `outputs/auditor_demo.md` / `.json` are created and
`tools:` lists at least two *distinct* tools (e.g. `find_suspicious_boxes`,
`class_balance`, `summarize_training_metrics`).

| Symptom | Fix |
|---|---|
| `... is not set` | export the API key (or use `--backend mock` to test offline) |
| `model not found` / 404 | the default model id may not exist for your account: `export AUDITOR_MODEL=<a valid model id>` or pass `--model` |
| Embedding download fails | automatic TF-IDF fallback is used (warning is logged); or `--embedder tfidf` |
| Rate limit | re-run; the demo issues ~4-10 requests |

### Step 5 - Submit

- [ ] Paste the real console output and `outputs/auditor_demo.md` into
  [section 8](#real-data-run-paste-your-logs-here) (replace the placeholder).
- [ ] Optionally commit a few `data/preview/*.jpg` and the TensorBoard screenshot
  (`data/`, `runs/`, `outputs/` are git-ignored by default; remove the line from
  `.gitignore` or `git add -f` the files you want to show).
- [ ] `ruff check . && pytest` -> all green.
- [ ] `git add . && git commit -m "Complete assignment" && git push` to a **private**
  repo, then share access with the reviewer.

---

## 3. What has been verified, and how

| Area | Verified? | How |
|---|---|---|
| OpenCV geometry (letterbox, affine, flip), exact polygon clipping, box/mask vs warped pixels | Yes | unit tests with random transforms; box agrees with warped-pixel bounding box within 2.5 px |
| COCO writing + strict validation (mutation tests), custom `Dataset`/`DataLoader` | Yes | tests + end-to-end run |
| Custom CNN, loss, manual loop, scheduler, early stopping, AP metric | Yes | gradient-flow, single-batch overfit, decode/encode inverse, AP edge cases; trains to AP50 ~0.57 on synthetic data |
| Reproducibility | Yes | same seed -> identical losses, also with `num_workers=2`, also across separate processes |
| TensorBoard scalars + per-epoch images | Yes | read back from the event file in a test |
| W&B tracker | Yes (offline mode) | `WANDB_MODE=offline` test; live login not tested |
| Playwright scraper logic (links, dimension parsing, fallbacks, dedupe, size filter, manifest) | Yes, against a **local fixture** | real headless Chromium vs a local server mimicking Commons markup |
| **Live Wikimedia Commons scraping** | **No - needs internet (Step 1)** | selectors follow Commons' documented markup but were not run against the live site |
| Grounding DINO + SAM code path (post-processing API, label matching, masks -> polygons -> COCO) | Yes, with **tiny random-weight models of the real architectures** loaded via `from_pretrained` | integration tests |
| **Detection quality of the real pretrained checkpoints** | **No - needs download (Step 2)** | inspect `data/preview/` |
| Anthropic and OpenAI SDK request/response + tool-use loop | Yes, over a **mocked HTTP transport** with the real SDKs | tests assert the wire format (tool_use re-sent, tool_result ids) |
| **Live LLM answers / model-id validity** | **No - needs API key (Step 4)** | |
| RAG: chunking, embeddings (real `sentence-transformers` API with a tiny local model, TF-IDF fallback), vector store save/load | Yes | tests |
| Tool maths (areas, imbalance, entropy, duplicates, training flags) | Yes | tests with hand-computed values |
| `requirements.txt` | Every pin verified to exist on PyPI; installed set passes `pip check` | |
| Fresh-clone run (`smoke_test.py`, `pytest`) from a clean copy | Yes | 61 tests pass; smoke test passes |
| **GPU / AMP / MPS training** | **No - CPU only here (Step 3)** | code is device-agnostic (`.to(device)`, GradScaler only on CUDA) |

---

## 4. Repository layout

| File | Purpose |
|---|---|
| `collect_and_annotate.py` | Playwright scraper + Grounding DINO/SAM auto-labeler + COCO writer/validator |
| `dataset.py` | From-scratch COCO parser, `Dataset`/collate helpers, all OpenCV geometry |
| `train.py` | `ArmNet` CNN, custom loss, training loop, LR scheduler, early stopping, TensorBoard/W&B |
| `llm_auditor.py` | RAG pipeline (chunking, embeddings, vector store) and tool-calling auditor + demo |
| `coco_utils.py` | Shared COCO IO, mask/polygon conversion, schema validator |
| `scripts/preflight.py` | Machine/network/dependency check; `--download-models` pre-fetches HF models |
| `scripts/run_pipeline.py` | One command for scrape -> annotate -> train -> audit |
| `scripts/smoke_test.py`, `scripts/make_synthetic_dataset.py` | Offline end-to-end test on synthetic data |
| `tests/` | 61 pytest tests (geometry, COCO, training, auditor, scraper, real-API integration) |
| `requirements.txt`, `pyproject.toml` | Pinned versions; ruff/pytest config |

---

## 5. Phase 1 - Collection, auto-labeling, COCO, preprocessing

**Scraping (Playwright).** Headless Chromium walks Wikimedia Commons image search
results (8 robot-arm queries, paginated), opens each file page, reads the
original-resolution URL (and pixel size when advertised), downloads through
Playwright's request context, and keeps an image only if its long side is
>= 1000 px and short side >= 600 px (verified again on the decoded image).
Near-duplicates are rejected with a 64-bit average hash (Hamming <= 4). Images are
stored at <= 1600 px. Commons was chosen because its content is freely licensed;
`data/scrape_manifest.json` records the source page (author + licence) of every
image for attribution. Requests are rate-limited and use a descriptive User-Agent.

**Auto-labeling.** Grounding DINO turns the text prompts (`robot arm`, `gripper`)
into boxes; SAM turns each box into a mask. Returned text spans are mapped back to
prompts tolerant of punctuation/special tokens (ambiguous merged spans are
dropped). Curation then applies: score threshold, relative-area bounds,
SAM-mask/box fill ratio (rejects bad masks), and per-class NMS. Images with no
surviving detection are dropped and listed in `annotation_report.json`. Previews
are saved to `data/preview/` for human QA; an empty result raises a clear error.

**COCO output.** Strict COCO: `images`, `annotations` (`bbox` = `[x,y,w,h]`, polygon
`segmentation`, `area` = mask pixel count, `iscrowd=0`), `categories`. Detector
confidences are not part of the ground-truth schema, so they go to a sidecar
`annotation_scores.json`. `coco_utils.validate_coco` checks required keys, unique ids,
referential integrity, bbox/polygon validity and bounds, and file existence; the
annotation script **refuses to write** a non-compliant file and `train.py`
re-validates before training.

**OpenCV preprocessing (`dataset.py`).** Every transform is a 3x3 homogeneous
matrix; the *same matrix* drives the image (`cv2.warpAffine`) and the labels:

* letterbox (aspect-preserving `INTER_AREA` resize + gray padding) -> 256x256
* training augmentation: rotation (+-15 deg), scale (0.75-1.25), x-shear (+-5 deg),
  translation (+-10 %), horizontal flip, brightness/contrast jitter
* mean/std normalisation (ImageNet statistics)
* annotation polygons are transformed and **clipped exactly** to the frame
  (Sutherland-Hodgman); boxes are the tight extent of the clipped polygons (not a
  loose rotated-corner box) and masks are rasterised from the same polygons.
  Annotations with < 35 % visible area, or a side < 2 px, are dropped.
  Bbox-only annotations fall back to their rectangle.

## 6. Phase 2 - Custom training

**Task formulation.** Anchor-free CenterNet-style detection plus an auxiliary
foreground-segmentation head that uses the SAM masks. Outputs at stride 4: class
heatmaps, box width/height, sub-pixel centre offset, and a mask logit map.

**`ArmNet` (5.5 M parameters at `--base-width 32`; no pretrained / off-the-shelf backbone).**

| Decision | Choice | Justification |
|---|---|---|
| Stem | 5x5 conv, stride 2, then 3x3 | A larger first kernel widens the early receptive field cheaply (3 input channels); stride 2 immediately reduces cost at 256 px. |
| Depth | 4 stages x 2 residual blocks (strides 4/8/16/32) | Robot arms span a large part of the frame, so stride-32 context is needed to see the whole articulated structure; ~20 conv layers is deep enough to learn that without overfitting a ~150-image dataset. |
| Kernels | 3x3 everywhere except the stem and 1x1 projections | Two stacked 3x3 convs give a 5x5 receptive field with fewer parameters and more non-linearity than one 5x5. 1x1 convs are used only for channel projection/lateral links. |
| Skip connections | (1) residual identity/1x1-projection shortcuts, (2) FPN lateral connections encoder->decoder | (1) keeps gradients healthy in a from-scratch net and eases optimisation; (2) re-injects high-resolution detail lost at stride 32, needed for precise boxes/masks at stride 4. |
| Residual init | Last BN gamma of each block = 0 | Every block starts as the identity, giving stable early training (gradients still reach those gammas - tested). |
| Normalisation | BatchNorm | Works with the small-but-not-tiny batch sizes used here. |
| Head init | bias = logit(0.1), weights ~ N(0, 0.01) | Low initial foreground prior stops the focal loss being dominated by negatives at step 0. |
| Width | 32 -> 256 channels, 64-channel FPN | Moderate capacity for a small dataset; `--base-width` scales it. |

**Custom loss (`DetectionLoss`).** `1.0 x` penalty-reduced focal loss on heatmaps +
`0.1 x` masked L1 on size + `1.0 x` masked L1 on offset + `1.0 x` (BCE + Dice) on the
segmentation map. Regression terms are gathered only at object-centre cells.

**Training loop (manual).** `zero_grad(set_to_none)` -> forward (optional CUDA AMP)
-> fp32 loss -> `backward` -> `unscale_` -> gradient-norm clipping -> `step` ->
per-iteration scheduler step; tensors moved with `.to(device, non_blocking=True)`;
non-finite losses abort the run. **AdamW**, **warm-up + cosine LR scheduler**
(`LambdaLR`, written from scratch), **`EarlyStopping`** on validation loss
(patience/min-delta configurable). Validation reports loss and **AP@0.5** (own
Pascal-VOC all-point implementation, unit-tested).

**Tracking.** TensorBoard (default) or W&B: per-epoch loss components, AP50, LR,
grad-norm, **augmented training samples with GT boxes/masks** and **validation
predictions** at every epoch. `runs/<name>/metrics.jsonl` and `summary.json` are
also written (consumed by Phase 3).

**Reproducibility.** One seed controls Python/NumPy/PyTorch, deterministic cuDNN and
`use_deterministic_algorithms(warn_only=True)`, a seeded `DataLoader` generator and
per-worker augmentation RNG re-seeding. Train/val split is a seeded permutation.

## 7. Phase 3 - Agentic RAG data auditor

1. **Ingestion & chunking.** The COCO file is *not* split blindly; it becomes semantic
   chunks - `coco:summary`, one `coco:category:<name>` per class and
   `coco:images:<a>-<b>` windows listing each box, its area and % of the image. The
   metrics log becomes `metrics:summary` plus `metrics:epochs:<a>-<b>` windows.
2. **Embedding & store.** `sentence-transformers/all-MiniLM-L6-v2` (automatic TF-IDF
   fallback if it cannot be downloaded) into an exact cosine-similarity vector store
   (normalised vectors + dot product - brute force is exact and ample for a few
   hundred chunks). Persisted to `outputs/vector_store/`.
3. **Retrieval-grounded answers.** Each question retrieves top-k chunks that are
   injected into the prompt with their ids; the system prompt requires citing them.
   The model can also call `search_context` to retrieve more.
4. **Tools** (JSON-schema function calling, computed over the *whole* file):

| Tool | What it computes |
|---|---|
| `compute_bbox_area_stats` | area (px, % of image) and aspect-ratio statistics per class |
| `find_suspicious_boxes` | tiny relative area / tiny side / extreme aspect / out-of-bounds boxes |
| `class_balance` | per-class counts, imbalance ratio, normalised entropy, verdict |
| `find_duplicate_boxes` | same-class same-image pairs above an IoU threshold |
| `summarize_training_metrics` | best epoch, generalisation gap, trends, overfit/plateau/NaN flags |

Backends: `anthropic` (Claude `tool_use` loop; default model id from
`AUDITOR_MODEL`/`--model`), `openai` (function calling) and `mock` - a keyword router
that simulates tool selection **without an LLM**, used only to test the plumbing
offline. Tool errors are returned to the model, not raised. `--demo` asks four
questions that trigger five tool calls (five distinct tools) and writes
`outputs/auditor_demo.{json,md}`.

---

## 8. Demo run (logged)

> **What this run is.** Output of `python scripts/smoke_test.py` on a **synthetic**
> dataset (rotated coloured bars + circles, 60 images, annotated through the real
> `annotate_images` / COCO-validation code with a stub labeler), using the **mock**
> auditor backend, CPU only, 1.4 M-parameter `ArmNet` (`--base-width 16`, 128 px). It
> proves the pipeline runs end to end; it is **not** a result on the scraped robot-arm
> dataset. Raw log: `docs/sample_outputs/smoke_test_log.txt`.

```
annotation: 60 images, 184 annotations, COCO validation: passed
device=cpu params=1.38M train=48 val=12
epoch 001 | train 5.2312 | val 5.1473 | AP50 0.000 | lr 7.78e-04 *
epoch 010 | train 2.9796 | val 3.1316 | AP50 0.138 | lr 1.83e-03 *
epoch 020 | train 2.0645 | val 2.1937 | AP50 0.275 | lr 1.14e-03 *
epoch 030 | train 1.6126 | val 1.8531 | AP50 0.524 | lr 3.73e-04 *
epoch 036 | train 1.5136 | val 1.8050 | AP50 0.574 | lr 9.60e-05 *   (best)
epoch 040 | train 1.4987 | val 1.8144 | AP50 0.533 | lr 4.00e-05
```

Augmented training samples (boxes and masks follow rotation/scale/shear/flip):

![augmented samples](docs/sample_outputs/augmented_samples_synthetic.jpg)

Auditor output (mock backend; tool results are real computations):

```
Q: Are there any suspiciously small bounding boxes ...?
  retrieved: coco:summary, coco:category:robot arm, coco:category:gripper, ...
  tools: [find_suspicious_boxes] -> flagged_annotations: 0 of 184

Q: Is the dataset class-imbalanced? ...
  tools: [class_balance] -> robot arm 92 / gripper 92, ratio 1.0, verdict "balanced"

Q: How did training go - any signs of overfitting or a plateau?
  retrieved: metrics:summary, ...
  tools: [summarize_training_metrics] -> best_epoch 36, best_val_loss 1.805,
         flags: possible_overfitting, plateau   (small-data noise at the cosine LR tail)

Q: Compare the bounding-box area distribution of each class and check for duplicates.
  tools: [compute_bbox_area_stats, find_duplicate_boxes]
```

Full logs: `docs/sample_outputs/auditor_demo_synthetic_mock.md`, `metrics_synthetic.jsonl`,
`train_summary_synthetic.json`.

### Real-data run (paste your logs here)

```
(replace this block with the console output of Steps 1-4 on the scraped dataset:
 annotation_report.json, the training log / summary.json, and outputs/auditor_demo.md)
```

---

## 9. Troubleshooting

| Problem | Solution |
|---|---|
| `pip install` fails to build/resolve | check `python --version` is **3.12+** (older Pythons cannot install the pinned numpy/scipy); use a fresh venv; `python -m pip install -U pip` |
| `torch` wheel is huge / want CPU-only | install the CPU build of the same torch/torchvision versions using the command from pytorch.org (not tested here), then the rest of `requirements.txt` |
| `playwright: Executable doesn't exist` | `playwright install chromium` (Linux: `--with-deps`) |
| Hugging Face download stalls | `python scripts/preflight.py --download-models`; set `HF_TOKEN` if rate-limited; for offline use `HF_HUB_OFFLINE=1` after caching |
| Windows: `export` not found | PowerShell: `$env:ANTHROPIC_API_KEY="..."`; activate venv with `.venv\Scripts\Activate.ps1` |
| Everything in `data/` shows in `git status` | it should not - `data/`, `runs/`, `outputs/`, `*.pt` are in `.gitignore` |

## 10. Known limitations

* The live-only items in section 3 (Commons scraping, real checkpoints, live LLM
  calls, GPU/AMP) could not be executed in the development sandbox; Section 2 is the
  procedure to confirm them on your machine and what to adjust if they differ.
* Scraper selectors target Wikimedia Commons' current markup; Wikimedia may change it.
* Auto-labels are zero-shot; spot-check `data/preview/` before trusting metrics.
* Annotation coordinates are treated as positions on the OpenCV pixel grid; the
  resulting <= 0.5 px convention offset is applied identically to image and labels.
* The vector store is an in-process exact index (swap in FAISS/Chroma for very large
  annotation sets).
