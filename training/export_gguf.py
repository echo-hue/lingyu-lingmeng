# -*- coding: utf-8 -*-
"""低内存合并 LoRA，并用官方 llama.cpp 转换/量化为独立 Q4_K_M 候选。"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_OFFLINE", "0")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "0")

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from .prepare_data import PROJECT_ROOT, SOURCE_FILE, sha256_file

ARTIFACTS = PROJECT_ROOT / "artifacts"
LLAMA_CPP_REVISION = "e8906e6b0c0af70a974b8d398117180aa22e0fa7"


def run_command(command: list[str], cwd: Path | None = None, env=None):
    print("+", " ".join(str(part) for part in command), flush=True)
    result = subprocess.run(command, cwd=str(cwd) if cwd else None, env=env)
    if result.returncode:
        raise RuntimeError(f"命令失败（{result.returncode}）：{' '.join(command)}")


def ensure_llama_cpp(path: Path, revision: str | None) -> str:
    if not (path / "convert_hf_to_gguf.py").is_file():
        if path.exists() and any(path.iterdir()):
            raise FileNotFoundError(f"{path} 不是完整 llama.cpp 源码目录")
        path.parent.mkdir(parents=True, exist_ok=True)
        run_command(["git", "clone", "--filter=blob:none", "https://github.com/ggml-org/llama.cpp.git", str(path)])
    is_git_checkout = (path / ".git").exists()
    if revision and is_git_checkout:
        run_command(["git", "fetch", "origin", revision], cwd=path)
        run_command(["git", "checkout", revision], cwd=path)
    if not is_git_checkout:
        if revision != LLAMA_CPP_REVISION:
            raise ValueError("官方归档目录只能使用已固定的 LLAMA_CPP_REVISION；其他版本请提供 Git checkout")
        return LLAMA_CPP_REVISION
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(path), text=True).strip()


def ensure_quantizer(llama_cpp: Path) -> Path:
    candidates = [
        llama_cpp / "build" / "bin" / "Release" / "llama-quantize.exe",
        llama_cpp / "build" / "bin" / "llama-quantize.exe",
        llama_cpp / "build" / "bin" / "llama-quantize",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    run_command(["cmake", "-S", str(llama_cpp), "-B", str(llama_cpp / "build"),
                 "-DGGML_NATIVE=OFF", "-DLLAMA_CURL=OFF", "-DCMAKE_BUILD_TYPE=Release"])
    run_command(["cmake", "--build", str(llama_cpp / "build"), "--config", "Release",
                 "--target", "llama-quantize", "-j", "2"])
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("llama-quantize 构建后仍不存在")


def merge_adapter(base_model: str, revision: str, adapter: Path, output: Path):
    if output.exists():
        raise FileExistsError(f"拒绝覆盖合并目录：{output}")
    print("以 CPU float16、low_cpu_mem_usage 合并；不加载 7B。", flush=True)
    base = AutoModelForCausalLM.from_pretrained(
        base_model, revision=revision, torch_dtype=torch.float16,
        device_map="cpu", low_cpu_mem_usage=True,
    )
    model = PeftModel.from_pretrained(base, str(adapter), is_trainable=False)
    model = model.merge_and_unload()
    output.mkdir(parents=True)
    model.save_pretrained(str(output), safe_serialization=True, max_shard_size="1GB")
    tokenizer = AutoTokenizer.from_pretrained(base_model, revision=revision, use_fast=True)
    tokenizer.save_pretrained(str(output))
    del model, base, tokenizer
    gc.collect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", help="已训练 artifacts/<run_id>；--base-only 时不需要")
    parser.add_argument("--base-only", action="store_true", help="导出未微调的原始基座供公平对比")
    parser.add_argument("--llama-cpp-dir", type=Path, default=PROJECT_ROOT / "training" / "tools" / "llama.cpp")
    parser.add_argument("--llama-cpp-revision", default=LLAMA_CPP_REVISION,
                        help="固定 llama.cpp commit；默认使用随本项目固定的官方版本")
    args = parser.parse_args()
    if args.base_only == bool(args.run):
        raise ValueError("必须且只能指定 --run <run_id> 或 --base-only")
    sources = json.loads(SOURCE_FILE.read_text(encoding="utf-8"))["base_model"]
    if args.base_only:
        base_config = sources
        base_dir = ARTIFACTS / f"base-{base_config['repo_id'].split('/')[-1]}"
        merged = base_dir / "merged"
        stem = f"{base_config['repo_id'].split('/')[-1]}-base"
        adapter = None
        run_dir = base_dir
    else:
        run_dir = ARTIFACTS / args.run
        status_path = run_dir / "status.json"
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if status.get("status") not in {"trained", "smoke_passed"}:
            raise ValueError(f"训练状态不可导出：{status}")
        run_config = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
        base_config = run_config.get("base_model", sources)
        adapter = run_dir / "adapter"
        if not (adapter / "adapter_model.safetensors").is_file():
            raise FileNotFoundError(f"adapter 不存在：{adapter}")
        merged = run_dir / "merged"
        stem = f"{base_config['repo_id'].split('/')[-1]}-psych-{args.run}"
    output_dir = run_dir / "gguf"
    output_dir.mkdir(parents=True, exist_ok=True)
    f16_path = output_dir / f"{stem}-f16.gguf"
    q4_path = output_dir / f"{stem}-Q4_K_M.gguf"
    if f16_path.exists() or q4_path.exists():
        raise FileExistsError("拒绝覆盖已存在的 GGUF；请使用新 run_id")

    started = time.time()
    if adapter is not None:
        merge_adapter(base_config["repo_id"], base_config["revision"], adapter, merged)
    else:
        # 原始基座也经同一转换/量化路径，避免候选和 baseline 的工具链不同。
        from huggingface_hub import snapshot_download
        merged = Path(snapshot_download(repo_id=base_config["repo_id"], revision=base_config["revision"],
                                        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"]))
    llama_commit = ensure_llama_cpp(args.llama_cpp_dir, args.llama_cpp_revision)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(args.llama_cpp_dir / "gguf-py") + os.pathsep + env.get("PYTHONPATH", "")
    run_command([sys.executable, str(args.llama_cpp_dir / "convert_hf_to_gguf.py"), str(merged),
                 "--outfile", str(f16_path), "--outtype", "f16"], cwd=args.llama_cpp_dir, env=env)
    quantizer = ensure_quantizer(args.llama_cpp_dir)
    run_command([str(quantizer), str(f16_path), str(q4_path), "Q4_K_M"])
    if not q4_path.is_file() or q4_path.stat().st_size < 100_000_000:
        raise RuntimeError("量化文件缺失或异常小")
    export = {
        "status": "exported_not_yet_validated",
        "base_model": base_config,
        "run_id": args.run,
        "base_only": args.base_only,
        "llama_cpp_commit": llama_commit,
        "merged_path": str(merged),
        "f16_file": str(f16_path.relative_to(PROJECT_ROOT)),
        "f16_sha256": sha256_file(f16_path),
        "q4_file": str(q4_path.relative_to(PROJECT_ROOT)),
        "q4_sha256": sha256_file(q4_path),
        "q4_bytes": q4_path.stat().st_size,
        "quantization": "Q4_K_M",
        "elapsed_seconds": round(time.time() - started, 3),
        "default_7b_modified": False,
    }
    (run_dir / "export.json").write_text(json.dumps(export, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(export, ensure_ascii=False, indent=2))
    print("注意：exported 不等于已验证；须通过加载/生成与对比评测后才会出现在模型选择器。")


if __name__ == "__main__":
    main()
