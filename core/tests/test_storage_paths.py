from pathlib import Path

from rs_platform_core.storage.paths import StoragePaths


def test_storage_paths_follow_contract() -> None:
    root = Path("./data").resolve()
    p = StoragePaths.from_root(root)

    assert p.raw_dataset_dir("d1") == root / "raw" / "d1"
    assert p.processed_dataset_dir("d1") == root / "processed" / "d1"
    assert p.processed_images_dir("d1", "train") == root / "processed" / "d1" / "images" / "train"
    assert p.processed_masks_dir("d1", "val") == root / "processed" / "d1" / "masks" / "val"
    assert p.processed_meta_dir("d1") == root / "processed" / "d1" / "meta"
    assert p.model_dir("m1") == root / "models" / "m1"
    assert p.run_dir("r1") == root / "runs" / "r1"
    assert p.run_state_file("r1") == root / "runs" / "r1" / "state.json"
    assert p.run_predictions_dir("r1") == root / "runs" / "r1" / "predictions"
    assert p.run_prediction_dir("r1", "p1") == root / "runs" / "r1" / "predictions" / "p1"
    assert p.jobs_dir() == root / "jobs"
    assert p.job_dir("j1") == root / "jobs" / "j1"
    assert p.job_file("j1") == root / "jobs" / "j1" / "job.json"
