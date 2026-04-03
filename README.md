# RS Semantic Segmentation Platform

Unified Dataset + Unified Trainer + Pluggable Models.

## Current Status

- Phase 1 complete: project skeleton, storage, config, baseline tests.
- Phase 2 complete: dataset inspector and preprocessing.
- Phase 3 complete: model registry and contract validation.
- Phase 4 complete: unified trainer, metrics, run state, and artifacts.
- Phase 5 complete: FastAPI MVP integration and demo script.
- Phase 6 complete (optional): worker async execution support.

## Repository Layout

- `backend/`: API layer (`backend/rs_platform_api`)
- `core/`: business logic layer (`core/rs_platform_core`)
- `worker/`: execution layer (`worker/rs_platform_worker`)
- `data/`: platform data root
- `scripts/`: helper scripts
- `examples/`: example payloads/configs
- `webui/`: frontend placeholder

## Environment

Copy `.env.example` and set:

- `RS_PLATFORM_DATA_ROOT`: absolute or relative data root path.

## Test

```powershell
python -m pytest
```

## Run API

```powershell
uvicorn rs_platform_api.main:app --host 0.0.0.0 --port 8000 --app-dir backend --reload
```

Then open:

- `http://127.0.0.1:8000/` (interactive Web UI)

Web UI includes a workspace inventory panel to list existing datasets, models, runs, and jobs,
and auto-populate ID suggestions in forms.

Training UI supports optional data augmentations via checkboxes:

- `hflip`, `vflip`, `rot90`
- `brightness`, `contrast`, `gaussian_noise`

Training UI also supports configurable optimizer and scheduler:

- Optimizer: `adam`, `adamw`, `sgd`, `rmsprop`
- Scheduler: `none`, `steplr`, `multisteplr`, `cosineannealinglr`, `exponentiallr`, `reducelronplateau`
- Extra parameters can be passed via JSON fields (`optimizer_params`, `scheduler_params`)

Pretrained weights loading modes:

- `none`: do not load package `weights.pth`
- `full`: load full model state dict
- `backbone`: load backbone-only weights (heuristic prefixes or model.py custom loader)
- `weights_strict` controls strict/non-strict loading behavior

Web UI supports uploading a weights file at run creation time when `weights_mode` is `full` or `backbone`.
The backend endpoint for this flow is `POST /runs/upload`.

Test split upload is supported (without re-uploading train/val dataset):

- `POST /datasets/{dataset_id}/upload-test`
- Form fields:
  - `test_zip` (required): zip containing test images
  - `image_dir` (optional): image directory path inside zip (for disambiguation)

Uploaded test images are normalized into:

- `processed/{dataset_id}/images/test/*.png`

Prediction (inference) is supported using a trained run checkpoint:

- Create prediction:
  - `POST /predict` (or `POST /predict?async_mode=true`)
- List predictions under a run:
  - `GET /runs/{run_id}/predictions`
- Get one prediction summary:
  - `GET /runs/{run_id}/predictions/{predict_id}`

Prediction output directory:

- `runs/{run_id}/predictions/{predict_id}/masks_index/*.png`
- `runs/{run_id}/predictions/{predict_id}/masks_rgb/*.png`

Notes:

- `split` can be `train`, `val`, or `test`.
- Checkpoint can be `best` or `last`.
- The prediction pipeline reuses run-time normalization statistics when available.

## Demo Script

```powershell
python scripts/demo_api_flow.py --dataset-zip <dataset.zip> --model-zip <model.zip>
```

## Async Jobs (Optional)

- Submit preprocess asynchronously:
  - `POST /datasets/{dataset_id}/preprocess?async_mode=true`
- Submit training asynchronously:
  - `POST /runs?async_mode=true`
- Submit prediction asynchronously:
  - `POST /predict?async_mode=true`
- Query job status:
  - `GET /jobs/{job_id}`

Job records are stored under:

- `data/jobs/{job_id}/job.json`
