# AGENTS.md

RS Semantic Segmentation Platform
Unified Dataset + Unified Trainer + Pluggable Models

---

## 0. Execution Principle

This repository must be built incrementally following strict contracts.

Codex MUST:

* Respect directory structure.
* Implement contracts exactly as defined.
* Add tests for each module.
* Ensure reproducibility.
* Avoid implicit behavior or silent fallbacks.
* Build strictly in phases (see Section 13).
* Never run external training scripts.

All training must go through the unified platform Trainer.

---

## 1. Repository Structure (MANDATORY)

```
rs-seg-platform/
  AGENTS.md
  README.md
  pyproject.toml
  .env.example
  docker/
  scripts/
  data/
  backend/
  core/
  worker/
  examples/
  webui/
```

---

## 2. Layer Responsibilities

### 2.1 Backend (API Layer)

`backend/rs_platform_api/`

Responsibilities:

* FastAPI server
* Request validation
* Trigger core services
* Return run status & artifacts
* No business logic

---

### 2.2 Core (Business Logic Layer)

`core/rs_platform_core/`

Responsibilities:

* Dataset inspection
* Dataset preprocessing
* Model registry
* Unified training
* Run lifecycle management
* Metric computation
* Storage management

Core is the only place where platform logic exists.

---

### 2.3 Worker Layer

`worker/rs_platform_worker/`

Responsibilities:

* Execute preprocessing jobs
* Execute training jobs
* Manage async execution (future support)

MVP may use synchronous executor.

---

## 3. Storage Contract (STRICT)

Root directory defined by:

```
RS_PLATFORM_DATA_ROOT
```

Structure:

```
data/
  raw/{dataset_id}/
  processed/{dataset_id}/
  models/{model_id}/
  runs/{run_id}/
```

Rules:

* All paths must be generated via `core/storage/paths.py`
* No hard-coded paths
* All write operations must be atomic:

  * Write to temp folder
  * Rename when completed

---

## 4. Processed Dataset Contract

All trainable datasets MUST follow:

```
processed/{dataset_id}/
  images/
    train/*.png|*.tif|*.npy
    val/*.png
  masks/
    train/*.png
    val/*.png
  meta/
    classes.json
    splits.json
    dataset.json
```

### 4.1 Mask Rules

* Single channel
* Pixel range: 0..K-1
* ignore_index = 255
* dtype: uint8 or uint16

### 4.2 Data Leakage Prevention

* Split must occur at original image level.
* Tiles from same source image cannot appear in both train and val.

---

## 5. Dataset Inspector Requirements

Inspector must:

* Detect image directory
* Detect label directory
* Match image-label pairs
* Detect label type:

  * INDEX_MASK
  * RGB_MASK
  * UNKNOWN
* Estimate class count
* Return fields requiring user confirmation

Inspector must never silently guess critical values.

---

## 6. Model Plugin Contract

Model package structure:

```
model_package/
  model.py
  config.yaml (optional)
  signature.json (optional)
  weights.pth (optional)
```

### Required API

`model.py` MUST implement:

```python
def build_model(cfg: dict) -> torch.nn.Module
```

cfg includes:

* num_classes
* in_channels

Forward output must be:

* logits: (B, K, H, W)
  OR
* dict containing "logits"

---

## 7. Model Registry Requirements

On upload:

* Extract zip
* Validate model.py exists
* Import safely
* Run dummy forward pass
* Validate output shape
* Save metadata

If contract fails → reject model.

---

## 8. Unified Training Contract

All training must go through:

```
core/training/trainer.py
```

Trainer must:

* Load processed dataset only
* Load model via registry
* Use unified loss
* Compute mIoU
* Save:

  * metrics.json
  * config.resolved.json
  * checkpoints
  * logs

---

## 9. Run State Machine

States:

```
PENDING
RUNNING
SUCCEEDED
FAILED
```

State stored in:

```
runs/{run_id}/state.json
```

---

## 10. API Endpoints (MVP)

### Datasets

* POST /datasets/upload
* GET /datasets/{id}/inspect
* POST /datasets/{id}/preprocess

### Models

* POST /models/upload
* GET /models/{id}

### Runs

* POST /runs
* GET /runs/{id}
* GET /runs/{id}/artifacts

### Health

* GET /health

---

## 11. Reproducibility Rules

Trainer must:

* Fix random seed
* Log resolved config
* Log environment info
* Save version hash (if available)

---

## 12. Testing Requirements

Must include:

* Dataset inspection test
* RGB → mask conversion test
* Tiling & split test
* Model contract test
* CPU training smoke test
* API smoke test

All tests must pass before moving to next phase.

---

## 13. Implementation Phases (STRICT ORDER)

### Phase 1

Project skeleton + storage + config + baseline tests.

### Phase 2

Dataset inspector + preprocessing.

### Phase 3

Model registry + contract validation.

### Phase 4

Unified trainer + metrics + artifact saving.

### Phase 5

API integration + demo script.

### Phase 6 (optional)

Async worker support.

Codex must complete each phase before proceeding.

---

END OF AGENTS.md
