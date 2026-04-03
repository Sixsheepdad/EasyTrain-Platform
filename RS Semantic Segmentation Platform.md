# RS Semantic Segmentation Platform

Architecture & Design Specification

---

## 1. Background

In remote sensing semantic segmentation research, the following fragmentation problems commonly occur:

1. Dataset structures vary significantly.
2. Label formats differ (RGB masks, index masks, vector annotations).
3. Each GitHub project has its own training pipeline.
4. Model migration requires heavy code modification.

This platform solves these problems through normalization.

---

## 2. Core Philosophy

Everything must be normalized before training.

The platform enforces three unifications:

1. Unified dataset structure
2. Unified model interface
3. Unified training engine

---

## 3. System Architecture

The platform consists of three layers:

### API Layer (FastAPI)

Handles:

* Upload
* Configuration
* Run management
* Status querying

### Core Layer

Handles:

* Dataset inspection
* Preprocessing
* Model registration
* Training execution
* Metric calculation
* Artifact storage

### Worker Layer

Handles:

* Asynchronous execution (optional in MVP)

---

## 4. Data Flow

Raw Dataset
↓
Inspector
↓
Preprocessing
↓
Processed Dataset (standardized format)
↓
Unified Trainer
↓
Reproducible Runs

---

## 5. Processed Dataset Design

Each dataset is normalized into:

```
processed/{dataset_id}/
  images/
  masks/
  meta/
```

Meta includes:

* classes.json
* splits.json
* dataset.json

All masks must be single-channel indexed format.

Splits must be performed at original image level to prevent data leakage.

---

## 6. Model Plugin Design

Models are uploaded as minimal packages.

Each model must expose:

```
build_model(cfg)
```

The model must output logits shaped:

```
(B, num_classes, H, W)
```

Training logic is fully controlled by the platform.

External train.py scripts are not allowed.

---

## 7. Unified Training System

All experiments use one trainer.

The trainer controls:

* Data loading
* Loss function
* Metrics (mIoU)
* Checkpoint saving
* Logging
* Reproducibility

Outputs stored in:

```
runs/{run_id}/
```

Including:

* metrics.json
* checkpoints
* resolved config
* logs

---

## 8. Reproducibility Strategy

Each run records:

* Full resolved configuration
* Random seed
* Environment information
* Model metadata

This ensures experiment traceability.

---

## 9. Safety & Robustness

* Model import must pass contract validation.
* Dataset inspection must avoid silent assumptions.
* All disk writes must be atomic.
* Data leakage prevention is mandatory.
* Clear state machine for run lifecycle.

---

## 10. Extensibility Roadmap

Future extensions:

* Multi-spectral image support
* GeoTIFF coordinate handling
* Vector annotation rasterization
* MLflow integration
* Distributed training
* Hyperparameter search

The architecture already reserves extension points.

---

## 11. Engineering Principles

The platform is not a collection of scripts.

It is a structured experimentation system designed to:

* Eliminate project fragmentation
* Reduce model migration cost
* Ensure fair evaluation
* Improve research productivity

---

END OF DOCUMENT
