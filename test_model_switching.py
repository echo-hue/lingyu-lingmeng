# -*- coding: utf-8 -*-
import json
import sys
import types

import pytest

# 训练虚拟环境不需要安装推理引擎；本单元测试在导入时提供同名轻量桩。
if "llama_cpp" not in sys.modules:
    stub = types.ModuleType("llama_cpp")
    stub.Llama = object
    sys.modules["llama_cpp"] = stub

from chat_ai import config, llm_client


def teardown_function():
    llm_client._llm = None
    llm_client._active_model_id = config.DEFAULT_MODEL_ID


def test_registry_exposes_only_validated_existing_candidates(tmp_path, monkeypatch):
    valid = tmp_path / "valid.gguf"
    valid.write_bytes(b"test-model")
    missing = tmp_path / "missing.gguf"
    unvalidated = tmp_path / "unvalidated.gguf"
    unvalidated.write_bytes(b"test-model")
    registry = tmp_path / "registry.json"
    registry.write_text(json.dumps({"models": [
        {"id": "valid", "name": "Valid", "path": str(valid), "sha256": "abc",
         "technical_validated": True, "quality_status": "experimental"},
        {"id": "missing", "path": str(missing), "sha256": "abc", "technical_validated": True},
        {"id": "unvalidated", "path": str(unvalidated), "sha256": "abc", "technical_validated": False},
    ]}), encoding="utf-8")
    monkeypatch.setattr(config, "MODEL_REGISTRY_FILE", str(registry))
    models = config.available_models()
    assert config.DEFAULT_MODEL_ID in {model["id"] for model in models}
    assert "valid" in {model["id"] for model in models}
    assert "missing" not in {model["id"] for model in models}
    assert "unvalidated" not in {model["id"] for model in models}


def test_failed_switch_reloads_previous_model(monkeypatch):
    monkeypatch.setattr(config, "get_model_info", lambda model_id=None: {
        "id": model_id or config.DEFAULT_MODEL_ID,
        "name": model_id or config.DEFAULT_MODEL_ID,
        "path": "unused.gguf",
    })
    created = []

    def fake_create(model_id):
        created.append(model_id)
        if model_id == "candidate":
            raise RuntimeError("simulated load failure")
        return object()

    monkeypatch.setattr(llm_client, "_create_model", fake_create)
    llm_client.get_llm(config.DEFAULT_MODEL_ID)
    with pytest.raises(llm_client.ModelSwitchError) as caught:
        llm_client.switch_model("candidate")
    assert caught.value.rollback_model_id == config.DEFAULT_MODEL_ID
    assert llm_client.current_model_id() == config.DEFAULT_MODEL_ID
    assert created == [config.DEFAULT_MODEL_ID, "candidate", config.DEFAULT_MODEL_ID]


def test_successful_switch_changes_active_model_without_touching_settings(monkeypatch):
    monkeypatch.setattr(config, "get_model_info", lambda model_id=None: {
        "id": model_id or config.DEFAULT_MODEL_ID,
        "name": model_id or config.DEFAULT_MODEL_ID,
        "path": "unused.gguf",
    })
    monkeypatch.setattr(llm_client, "_create_model", lambda model_id: object())
    llm_client.get_llm(config.DEFAULT_MODEL_ID)
    assert llm_client.switch_model("candidate") == "candidate"
    assert llm_client.current_model_id() == "candidate"
