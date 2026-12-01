# -*- coding: utf-8 -*-
"""全局配置：路径、模型参数、RAG 参数"""
import os
import json

# 项目根目录（chat_ai 的上一级）
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
KNOWLEDGE_DIR = os.path.join(DATA_DIR, "knowledge")
MEMORY_FILE = os.path.join(DATA_DIR, "memory.json")
KB_INDEX_FILE = os.path.join(DATA_DIR, "kb_index.json")
KBANK_FILE = os.path.join(DATA_DIR, "knowledge_bank.json")   # 自主学习知识银行
SETTINGS_FILE = os.path.join(DATA_DIR, "settings.json")       # 学习开关等设置
MODELS_DIR = os.path.join(BASE_DIR, "models")
DEFAULT_MODEL_ID = "deepseek-r1-7b-q4km"
MODEL_FILE = os.path.join(MODELS_DIR, "DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf")
MODEL_REGISTRY_FILE = os.path.join(MODELS_DIR, "registry.json")

# CUDA 运行时 DLL 路径（import llama_cpp 前需注入 PATH）；可用环境变量 CUDA_BIN 覆盖
CUDA_BIN = os.environ.get(
    "CUDA_BIN", r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin"
)

# 推理参数（驱动已升级 621.24 修复蓝屏，可正常放开）
# R1 推理模型会先输出 <think> 思考过程再给正式回答，N_CTX/MAX_TOKENS 必须留足空间，
# 否则思考过程占满额度、正式回答被截断（只产出思考没有答案）。
N_CTX = 4096         # 上下文窗口：容纳对话历史 + 思考 + 回答（4096 实测显存仅 +56MiB）
N_BATCH = 128        # 预填充批次越小，显存峰值和功耗尖峰越低
N_THREADS = 6        # 留 2 个核给系统，降低 CPU 发热
N_GPU_LAYERS = -1
# 思考 + 正式回答的总额度。实测 1024 会打满截断（思考约 700 tokens），1536 三次采样均自然收尾。
MAX_TOKENS = 1536
TEMPERATURE = 0.7
TOP_P = 0.9

# 短期对话记忆：最多保留的消息条数（含 user/assistant）
SHORT_TERM_MAX = 12

# 嵌入模型：已下载到本地，永久离线可用
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
EMBED_MODEL = os.path.join(MODELS_DIR, "embed_model")
KB_CHUNK_SIZE = 300      # 每块字符数
KB_CHUNK_OVERLAP = 50    # 块之间重叠字符数
KB_TOP_K = 3
KB_SIM_THRESHOLD = 0.36  # 语义检索低于该值视为无关，避免死亡问题被危机资料带偏

# 自主学习（知识银行）
KBANK_TOP_K = 3
KBANK_SIM_THRESHOLD = 0.55   # 低于该相似度的不注入（0.25 会让寒暄命中无关条目）
EXTRACT_MAX_TOKENS = 448     # 抽取学习内容时的输出上限（R1 会先思考，需留余量出 JSON）
THERMAL_SKIP_C = 82          # GPU 温度达到该值时，本轮跳过自主学习抽取，防过热重启
LEARNING_ENABLED_DEFAULT = True


def available_models() -> list[dict]:
    """默认 7B 加已通过技术验证的候选；未验证或文件缺失的登记项不暴露给 UI。"""
    models = [{
        "id": DEFAULT_MODEL_ID,
        "name": "DeepSeek 7B（默认）",
        "path": MODEL_FILE,
        "technical_validated": True,
        "quality_status": "default",
    }]
    try:
        with open(MODEL_REGISTRY_FILE, "r", encoding="utf-8") as f:
            registered = json.load(f).get("models", [])
    except (OSError, ValueError, AttributeError):
        registered = []
    known = {DEFAULT_MODEL_ID}
    for item in registered:
        if not isinstance(item, dict):
            continue
        model_id = str(item.get("id", "")).strip()
        path = os.path.abspath(str(item.get("path", "")))
        if (not model_id or model_id in known or not item.get("technical_validated")
                or not item.get("sha256") or not path.lower().endswith(".gguf")
                or not os.path.isfile(path)):
            continue
        known.add(model_id)
        models.append({
            "id": model_id,
            "name": str(item.get("name") or model_id),
            "path": path,
            "sha256": str(item["sha256"]),
            "run_id": str(item.get("run_id") or ""),
            "quality_status": str(item.get("quality_status") or "experimental"),
            "technical_validated": True,
        })
    return models


def get_model_info(model_id: str = None) -> dict:
    """解析已验证模型；未知 id 明确回退到默认 7B。"""
    models = available_models()
    selected = model_id or DEFAULT_MODEL_ID
    for model in models:
        if model["id"] == selected:
            if not os.path.isfile(model["path"]):
                raise FileNotFoundError(f"模型文件不存在：{model['path']}")
            return model
    if selected != DEFAULT_MODEL_ID:
        return get_model_info(DEFAULT_MODEL_ID)
    raise FileNotFoundError(f"默认模型文件不存在：{MODEL_FILE}")

