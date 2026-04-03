from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class StoragePaths:
    """Centralized path generator for all platform data directories."""

    root: Path

    @classmethod
    def from_root(cls, root: str | Path) -> "StoragePaths":
        return cls(root=Path(root).expanduser().resolve())

    def raw_dataset_dir(self, dataset_id: str) -> Path:
        return self.root / "raw" / dataset_id

    def processed_dataset_dir(self, dataset_id: str) -> Path:
        return self.root / "processed" / dataset_id

    def processed_images_dir(self, dataset_id: str, split: str) -> Path:
        return self.processed_dataset_dir(dataset_id) / "images" / split

    def processed_masks_dir(self, dataset_id: str, split: str) -> Path:
        return self.processed_dataset_dir(dataset_id) / "masks" / split

    def processed_meta_dir(self, dataset_id: str) -> Path:
        return self.processed_dataset_dir(dataset_id) / "meta"

    def model_dir(self, model_id: str) -> Path:
        return self.root / "models" / model_id

    def run_dir(self, run_id: str) -> Path:
        return self.root / "runs" / run_id

    def run_state_file(self, run_id: str) -> Path:
        return self.run_dir(run_id) / "state.json"

    def run_predictions_dir(self, run_id: str) -> Path:
        return self.run_dir(run_id) / "predictions"

    def run_prediction_dir(self, run_id: str, predict_id: str) -> Path:
        return self.run_predictions_dir(run_id) / predict_id

    def jobs_dir(self) -> Path:
        return self.root / "jobs"

    def job_dir(self, job_id: str) -> Path:
        return self.jobs_dir() / job_id

    def job_file(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "job.json"
