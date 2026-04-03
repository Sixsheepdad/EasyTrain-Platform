import pytest

from rs_platform_core.training.trainer import _parse_train_config


def test_parse_train_config_accepts_augmentations() -> None:
    cfg = _parse_train_config(
        {
            "run_id": "r1",
            "dataset_id": "d1",
            "model_id": "m1",
            "num_classes": 2,
            "in_channels": 3,
            "augmentations": ["hflip", "contrast", "hflip"],
        }
    )
    assert cfg.augmentations == ("hflip", "contrast")


def test_parse_train_config_rejects_invalid_augmentation() -> None:
    with pytest.raises(ValueError, match="unsupported augmentation"):
        _parse_train_config(
            {
                "run_id": "r1",
                "dataset_id": "d1",
                "model_id": "m1",
                "num_classes": 2,
                "in_channels": 3,
                "augmentations": ["not_real"],
            }
        )


def test_parse_train_config_accepts_optimizer_scheduler_fields() -> None:
    cfg = _parse_train_config(
        {
            "run_id": "r1",
            "dataset_id": "d1",
            "model_id": "m1",
            "num_classes": 2,
            "in_channels": 3,
            "optimizer_name": "sgd",
            "optimizer_params": {"momentum": 0.9},
            "scheduler_name": "steplr",
            "scheduler_params": {"step_size": 3, "gamma": 0.5},
        }
    )
    assert cfg.optimizer_name == "sgd"
    assert cfg.optimizer_params == {"momentum": 0.9}
    assert cfg.scheduler_name == "steplr"
    assert cfg.scheduler_params == {"step_size": 3, "gamma": 0.5}


def test_parse_train_config_rejects_invalid_optimizer_name() -> None:
    with pytest.raises(ValueError, match="unsupported optimizer"):
        _parse_train_config(
            {
                "run_id": "r1",
                "dataset_id": "d1",
                "model_id": "m1",
                "num_classes": 2,
                "in_channels": 3,
                "optimizer_name": "bad_opt",
            }
        )


def test_parse_train_config_rejects_invalid_scheduler_name() -> None:
    with pytest.raises(ValueError, match="unsupported scheduler"):
        _parse_train_config(
            {
                "run_id": "r1",
                "dataset_id": "d1",
                "model_id": "m1",
                "num_classes": 2,
                "in_channels": 3,
                "scheduler_name": "bad_sched",
            }
        )


def test_parse_train_config_weights_mode_from_legacy_flag() -> None:
    cfg = _parse_train_config(
        {
            "run_id": "r1",
            "dataset_id": "d1",
            "model_id": "m1",
            "num_classes": 2,
            "in_channels": 3,
            "load_package_weights": True,
        }
    )
    assert cfg.weights_mode == "full"


def test_parse_train_config_explicit_weights_mode() -> None:
    cfg = _parse_train_config(
        {
            "run_id": "r1",
            "dataset_id": "d1",
            "model_id": "m1",
            "num_classes": 2,
            "in_channels": 3,
            "weights_mode": "backbone",
            "weights_strict": False,
        }
    )
    assert cfg.weights_mode == "backbone"
    assert cfg.weights_strict is False


def test_parse_train_config_rejects_invalid_weights_mode() -> None:
    with pytest.raises(ValueError, match="weights_mode must be one of"):
        _parse_train_config(
            {
                "run_id": "r1",
                "dataset_id": "d1",
                "model_id": "m1",
                "num_classes": 2,
                "in_channels": 3,
                "weights_mode": "abc",
            }
        )
