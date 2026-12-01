# -*- coding: utf-8 -*-
"""本机 4bit QLoRA 训练（基座取自 sources.json）；只写独立 artifacts，不触碰 7B。"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_OFFLINE", "0")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import psutil
import torch
from datasets import load_dataset
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
    set_seed,
)

from .chat_template import tokenize_conversation
from .prepare_data import PROJECT_ROOT, SOURCE_FILE, sha256_file

ARTIFACTS = PROJECT_ROOT / "artifacts"
DATA_DIR = PROJECT_ROOT / "data" / "training"


def json_dump(path: Path, value: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def memory_info() -> dict:
    memory = psutil.virtual_memory()
    result = {
        "ram_total_gib": round(memory.total / 1024**3, 3),
        "ram_available_gib": round(memory.available / 1024**3, 3),
        "process_rss_gib": round(psutil.Process().memory_info().rss / 1024**3, 3),
    }
    if torch.cuda.is_available():
        result.update({
            "gpu": torch.cuda.get_device_name(0),
            "gpu_allocated_mib": round(torch.cuda.memory_allocated(0) / 1024**2, 2),
            "gpu_reserved_mib": round(torch.cuda.memory_reserved(0) / 1024**2, 2),
            "gpu_peak_allocated_mib": round(torch.cuda.max_memory_allocated(0) / 1024**2, 2),
            "gpu_peak_reserved_mib": round(torch.cuda.max_memory_reserved(0) / 1024**2, 2),
        })
    return result


def environment_info() -> dict:
    import accelerate
    import bitsandbytes
    import datasets
    import peft
    import transformers
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "datasets": datasets.__version__,
        "peft": peft.__version__,
        "accelerate": accelerate.__version__,
        "bitsandbytes": bitsandbytes.__version__,
    }


def check_data(data_dir: Path = DATA_DIR) -> dict:
    manifest_path = data_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not manifest.get("frozen_test"):
        raise ValueError("数据清单缺少冻结测试集标记")
    for split, expected in manifest["files"].items():
        path = data_dir / f"{split}.jsonl"
        actual = sha256_file(path)
        if actual != expected:
            raise ValueError(f"{split}.jsonl 哈希不匹配：{actual} != {expected}")
    return manifest


class AssistantCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, features: list[dict]) -> dict[str, torch.Tensor]:
        max_length = max(len(feature["input_ids"]) for feature in features)
        input_ids, attention_mask, labels = [], [], []
        for feature in features:
            padding = max_length - len(feature["input_ids"])
            input_ids.append(feature["input_ids"] + [self.pad_token_id] * padding)
            attention_mask.append(feature["attention_mask"] + [0] * padding)
            labels.append(feature["labels"] + [-100] * padding)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def load_quantized_base(model_name: str, revision: str, compute_dtype):
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    return AutoModelForCausalLM.from_pretrained(
        model_name,
        revision=revision,
        quantization_config=quantization,
        device_map={"": 0},
        torch_dtype=compute_dtype,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    )


def verify_adapter_reload(model_name: str, revision: str, adapter_path: Path,
                          tokenizer, compute_dtype) -> dict:
    base = load_quantized_base(model_name, revision, compute_dtype)
    model = PeftModel.from_pretrained(base, str(adapter_path), is_trainable=False)
    model.eval()
    text = tokenizer.apply_chat_template([
        {"role": "user", "content": "Reply briefly: hello."},
        {"role": "assistant", "content": "Hello."},
    ], tokenize=False, add_generation_prompt=False)
    batch = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.no_grad():
        output = model(**batch)
    loss = float(output.loss) if output.loss is not None else None
    result = {"adapter_reload": True, "forward_pass": True, "forward_loss": loss}
    del output, batch, model, base
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="仅 3 个 optimizer steps，并验证 adapter 保存/重载")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--limit", type=int, default=0, help="限制训练会话数；0 使用全部")
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261125)
    parser.add_argument("--run-id", help="默认生成新 run_id，禁止覆盖已有目录")
    parser.add_argument("--resume", action="store_true",
                        help="从 artifacts/<run_id>/checkpoints 下的最新 checkpoint 续训；"
                             "需配合 --run-id 指定已存在的 run")
    parser.add_argument("--save-steps", type=int, default=50,
                        help="save_strategy=steps 时每隔多少步存一次 checkpoint；默认 50")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR,
                        help="包含 manifest.json 与 train/validation.jsonl 的数据目录")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("未检测到 CUDA PyTorch；请在 .venv-train 安装 CUDA 版 torch，不使用 CPU 勉强训练")
    if args.max_length < 128 or args.max_length > 1024:
        raise ValueError("max-length 应在 128-1024 之间；本机默认 512，OOM 时先降低它")

    data_manifest = check_data(args.data_dir)
    sources = json.loads(SOURCE_FILE.read_text(encoding="utf-8"))
    model_config = sources["base_model"]
    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + ("-smoke" if args.smoke else "-full")
    run_dir = ARTIFACTS / run_id
    if args.resume:
        if not run_dir.is_dir():
            raise FileNotFoundError(f"续训需指定已存在的 run 目录：{run_dir}")
    else:
        if run_dir.exists():
            raise FileExistsError(f"拒绝覆盖已有训练目录（如需续训加 --resume）：{run_dir}")
        run_dir.mkdir(parents=True)
    config = vars(args).copy()
    config.update({
        "base_model": model_config,
        "quantization": "NF4 + double quantization",
        "gradient_accumulation_steps": 16,
        "micro_batch_size": 1,
        "lora_alpha": 16,
        "lora_dropout": 0.05,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "optimizer": "paged_adamw_8bit",
        "data_manifest_sha256": sha256_file(args.data_dir / "manifest.json"),
        "data_dir": str(args.data_dir),
        "data_files": data_manifest["files"],
    })
    json_dump(run_dir / "run_config.json", config)
    json_dump(run_dir / "environment.json", environment_info())
    print(f"Run: {run_id}\n{json.dumps(config, ensure_ascii=False, indent=2)}", flush=True)

    try:
        set_seed(args.seed)
        tokenizer = AutoTokenizer.from_pretrained(
            model_config["repo_id"], revision=model_config["revision"], use_fast=True
        )
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        raw = load_dataset("json", data_files={
            "train": str(args.data_dir / "train.jsonl"),
            "validation": str(args.data_dir / "validation.jsonl"),
        })
        if args.smoke:
            raw["train"] = raw["train"].select(range(min(24, len(raw["train"]))))
            raw["validation"] = raw["validation"].select(range(min(4, len(raw["validation"]))))
        elif args.limit:
            raw["train"] = raw["train"].select(range(min(args.limit, len(raw["train"]))))

        def encode(example):
            encoded = tokenize_conversation(tokenizer, example["messages"], args.max_length)
            encoded.pop("assistant_spans")
            return encoded

        tokenized = raw.map(encode, remove_columns=raw["train"].column_names, num_proc=1,
                            desc="Tokenize assistant-only conversations")
        tokenized = tokenized.filter(lambda example: any(label != -100 for label in example["labels"]), num_proc=1)
        if not tokenized["train"] or not tokenized["validation"]:
            raise ValueError("token 化后训练集或验证集为空；不要继续训练")

        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        base = load_quantized_base(model_config["repo_id"], model_config["revision"], dtype)
        base.config.use_cache = False
        model = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)
        lora = LoraConfig(
            r=args.lora_rank,
            lora_alpha=16,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        )
        model = get_peft_model(model, lora)
        model.print_trainable_parameters()
        training_args = TrainingArguments(
            output_dir=str(run_dir / "checkpoints"),
            overwrite_output_dir=True,
            per_device_train_batch_size=1,
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=16,
            num_train_epochs=args.epochs,
            max_steps=3 if args.smoke else -1,
            learning_rate=args.learning_rate,
            lr_scheduler_type="cosine",
            warmup_ratio=0.03,
            logging_steps=1,
            eval_strategy="steps" if args.smoke else "epoch",
            eval_steps=2,
            save_strategy="steps",
            save_steps=args.save_steps,
            bf16=dtype == torch.bfloat16,
            fp16=dtype == torch.float16,
            optim="paged_adamw_8bit",
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            max_grad_norm=0.3,
            weight_decay=0.0,
            report_to=[],
            seed=args.seed,
            data_seed=args.seed,
            dataloader_num_workers=0,
            remove_unused_columns=True,
            save_safetensors=True,
        )
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=tokenized["train"],
            eval_dataset=tokenized["validation"],
            data_collator=AssistantCollator(tokenizer.pad_token_id),
        )
        json_dump(run_dir / "before_training_memory.json", memory_info())
        started = time.time()
        resume_arg = True if args.resume else None
        result = trainer.train(resume_from_checkpoint=resume_arg)
        metrics = dict(result.metrics)
        metrics["elapsed_seconds"] = round(time.time() - started, 3)
        metrics["peak_memory"] = memory_info()
        metrics["train_conversations"] = len(tokenized["train"])
        metrics["validation_conversations"] = len(tokenized["validation"])
        json_dump(run_dir / "train_metrics.json", metrics)
        adapter_dir = run_dir / "adapter"
        trainer.save_model(str(adapter_dir))
        tokenizer.save_pretrained(str(adapter_dir))
        metrics["adapter_saved"] = True
        json_dump(run_dir / "train_metrics.json", metrics)
        print(f"Adapter saved: {adapter_dir}", flush=True)

        del trainer, model, base
        gc.collect()
        torch.cuda.empty_cache()
        reload_result = verify_adapter_reload(
            model_config["repo_id"], model_config["revision"], adapter_dir, tokenizer, dtype
        )
        metrics.update(reload_result)
        metrics["adapter_files"] = {path.name: sha256_file(path) for path in adapter_dir.iterdir() if path.is_file()}
        json_dump(run_dir / "train_metrics.json", metrics)
        json_dump(run_dir / "status.json", {"status": "smoke_passed" if args.smoke else "trained",
                                           "run_id": run_id, "default_7b_modified": False})
        print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)
    except Exception as error:
        json_dump(run_dir / "status.json", {
            "status": "failed", "run_id": run_id, "error": str(error),
            "traceback": traceback.format_exc(), "memory": memory_info(),
            "default_7b_modified": False,
        })
        raise


if __name__ == "__main__":
    main()
