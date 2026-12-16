"""Config loading, validation and hardware-profile behaviour."""

from __future__ import annotations

import pytest

from ednupscale.utils.config import (
    ConfigError,
    apply_profile,
    get,
    load_config,
    validate_config,
)


@pytest.fixture(scope="module")
def config() -> dict:
    return load_config()


def test_config_file_is_valid(config: dict) -> None:
    validate_config(config)
    assert get(config, "project.seed") == 1337


def test_every_profile_resolves(config: dict) -> None:
    names = sorted(get(config, "hardware.profiles"))
    assert names == ["cpu", "gpu_15gb_t4", "gpu_16_24gb", "gpu_24gb_plus", "gpu_4_6gb", "gpu_8_12gb"]
    for name in names:
        resolved = apply_profile(config, name)
        assert resolved["hardware"]["resolved_profile"] == name


def test_profile_only_overrides_runtime_keys(config: dict) -> None:
    resolved = apply_profile(config, "cpu")
    assert resolved["data"]["patch_size"] == 128
    assert resolved["train"]["batch_size"] == 1
    assert resolved["train"]["amp"] is False
    # Model and loss settings must stay identical across hardware.
    assert resolved["models"] == config["models"]
    assert resolved["train"]["lr"] == config["train"]["lr"]


def test_apply_profile_does_not_mutate_source(config: dict) -> None:
    before = get(config, "data.patch_size")
    apply_profile(config, "cpu")
    assert get(config, "data.patch_size") == before


def test_patch_sizes_are_unet_friendly(config: dict) -> None:
    for name in get(config, "hardware.profiles"):
        resolved = apply_profile(config, name)
        patch = resolved["data"]["patch_size"]
        assert patch % 16 == 0, f"{name}: patch {patch} not divisible by 16"


def test_tier_weights_and_op_probabilities(config: dict) -> None:
    tiers = get(config, "degradation.tiers")
    assert abs(sum(spec["weight"] for spec in tiers.values()) - 1.0) < 1e-6
    for spec in tiers.values():
        assert spec["passes"] == 2  # second-order degradation
    for prob in get(config, "degradation.op_prob").values():
        assert 0.0 <= prob <= 1.0


def test_unknown_profile_is_rejected(config: dict) -> None:
    with pytest.raises(ConfigError):
        apply_profile(config, "gpu_9000")


def test_missing_key_is_rejected(config: dict) -> None:
    broken = dict(config)
    broken.pop("train")
    with pytest.raises(ConfigError):
        validate_config(broken)


def test_bad_patch_size_is_rejected(config: dict) -> None:
    broken = {**config, "data": {**config["data"], "patch_size": 250}}
    with pytest.raises(ConfigError):
        validate_config(broken)


def test_env_override_redirects_clean_dir(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("EDN_CLEAN_DIR", str(tmp_path))
    resolved = load_config()
    assert resolved["paths"]["clean_dir"] == str(tmp_path)
    monkeypatch.delenv("EDN_CLEAN_DIR")
    assert load_config()["paths"]["clean_dir"] != str(tmp_path)
