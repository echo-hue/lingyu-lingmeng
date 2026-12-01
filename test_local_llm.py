# -*- coding: utf-8 -*-
"""本地 DeepSeek-R1-Distill-Qwen-7B 推理验证（llama-cpp-python / llama.cpp + CUDA，GPU 运行）"""

import os
import time

# CUDA 运行时 DLL 不在系统 PATH 中，需在导入 llama_cpp 前加入
CUDA_BIN = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin"
if os.path.isdir(CUDA_BIN):
    os.environ["PATH"] = CUDA_BIN + os.pathsep + os.environ.get("PATH", "")

from llama_cpp import Llama

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
MODEL_FILE = "DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf"

PROMPT = "用一句话解释什么是单片机。"
MAX_TOKENS = 256


def main():
    model_path = os.path.join(MODEL_DIR, MODEL_FILE)
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"模型文件不存在: {model_path}")

    print(f"[1/3] 加载模型: {MODEL_FILE} ({os.path.getsize(model_path) / 1024**3:.2f} GB)")
    t0 = time.time()
    llm = Llama(
        model_path=model_path,
        n_ctx=2048,
        n_gpu_layers=-1,  # 全部层放到 GPU
        n_batch=512,
        verbose=False,
    )
    print(f"      加载完成，耗时 {time.time() - t0:.2f} s")

    print(f"[2/3] 提问: {PROMPT}")
    t1 = time.time()
    resp = llm.create_chat_completion(
        messages=[{"role": "user", "content": PROMPT}],
        max_tokens=MAX_TOKENS,
        temperature=0.6,
        top_p=0.9,
    )
    elapsed = time.time() - t1

    text = resp["choices"][0]["message"]["content"].strip()
    ct = resp["usage"]["completion_tokens"]

    print("[3/3] 回答:")
    print("-" * 60)
    print(text)
    print("-" * 60)
    print(f"耗时 {elapsed:.2f} s，生成 {ct} tokens，约 {ct / elapsed:.2f} tokens/s")


if __name__ == "__main__":
    main()
