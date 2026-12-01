# -*- coding: utf-8 -*-
"""封装 llama-cpp 模型调用：单例加载、流式生成、JSON 抽取"""
import os
import json
import re
import subprocess
import gc
import threading

from . import config

# 关键：import llama_cpp 前把 CUDA bin 注入 PATH，否则找不到 cudart 等 DLL
if os.path.isdir(config.CUDA_BIN):
    os.environ["PATH"] = config.CUDA_BIN + os.pathsep + os.environ.get("PATH", "")

from llama_cpp import Llama  # noqa: E402

_llm = None
_active_model_id = config.DEFAULT_MODEL_ID
_model_lock = threading.RLock()

_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"


class _ThinkFilter:
    """流式剥离模型的思考段（<think>…</think>），只把正式回答交给界面"""

    def __init__(self):
        self.buf = ""
        self.in_think = False

    def feed(self, piece: str) -> str:
        self.buf += piece
        out = []
        while self.buf:
            if self.in_think:
                idx = self.buf.find(_THINK_CLOSE)
                if idx == -1:
                    self.buf = self.buf[-(len(_THINK_CLOSE) - 1):]
                    break
                self.buf = self.buf[idx + len(_THINK_CLOSE):]
                self.in_think = False
            else:
                idx = self.buf.find(_THINK_OPEN)
                if idx == -1:
                    keep = len(_THINK_OPEN) - 1
                    if len(self.buf) > keep:
                        out.append(self.buf[:-keep])
                        self.buf = self.buf[-keep:]
                    break
                out.append(self.buf[:idx])
                self.buf = self.buf[idx + len(_THINK_OPEN):]
                self.in_think = True
        return "".join(out)

    def flush(self) -> str:
        if self.in_think:
            self.buf = ""
            return ""
        rest, self.buf = self.buf, ""
        return rest


_SENTENCE_END = "。！？!?；;\n…"
# 只在句首或标点/空白之后匹配，避免把“那不是吵架，是吵架”误合并成“那不是吵架”
_DUP_PHRASE_RE = re.compile(
    r"(?:^|(?<=[，,。！？!?；;、\s]))([^\s，,。！？!?；;、]{2,12})([，,、\s]+)\1"
)
_ECHO_PREFIX_RE = re.compile(r"^(?:你(?:说|提到|刚才说|刚才提到)|听起来你|看起来你)")
_STRIP_RE = re.compile(r"[\s。！？!?；;，,、．.…~～—\-“”\"'‘’（）()《》\[\]【】]")
# 无依据推荐专业帮助：只有用户给出持续/功能受损/主动询问渠道的信号时才保留
_REFERRAL_RE = re.compile(r"心理咨询|心理医生|心理治疗|精神科|心理援助|热线|就医|专业帮助|专业人员")
_SEVERITY_RE = re.compile(
    r"持续|长期|长时间|反复|两周|几周|一个月|好几个月|每天|整夜|影响|睡不着|吃不下|"
    r"无法|撑不住|想死|自伤|渠道|怎么找|去哪里"
)


def _norm(text: str) -> str:
    return _STRIP_RE.sub("", text or "")


class _DedupFilter:
    """流式清理：按句缓冲，去掉整句复读、紧邻重复短语和开头复述用户原句。"""

    def __init__(self, user_msg: str = ""):
        self.buf = ""
        self.prev_norm = ""
        self.first_sentence = True
        self.emitted = False
        self.user_norm = _norm(user_msg)
        self.allow_referral = bool(_SEVERITY_RE.search(user_msg or ""))

    def _clean(self, sentence: str) -> str:
        # 坐下来，坐下来 -> 坐下来（同一短语被逗号/空格紧邻重复）
        cleaned = sentence
        previous = None
        while previous != cleaned:
            previous = cleaned
            cleaned = _DUP_PHRASE_RE.sub(r"\1", cleaned)
        # 开头固定句式“听起来……”改为直接称呼，避免每条都以同一句式开场
        if self.first_sentence and cleaned.startswith("听起来"):
            cleaned = cleaned[len("听起来"):].lstrip("，,、 ")
        norm = _norm(cleaned)
        if not norm:
            return ""
        if norm == self.prev_norm:
            return ""
        if self.first_sentence and self.user_norm:
            head = _ECHO_PREFIX_RE.sub("", cleaned)
            if _norm(head) == self.user_norm:
                return ""  # 整句只是复述用户原话，丢弃
        # 用户没有给出持续或功能受损信号时，丢掉凭空推荐专业帮助的句子
        if not self.allow_referral and _REFERRAL_RE.search(cleaned):
            return ""
        self.first_sentence = False
        self.prev_norm = norm
        return cleaned

    def _take(self, text: str, out: list):
        cleaned = self._clean(text)
        if cleaned:
            self.emitted = True
            out.append(cleaned)
        elif self.emitted and text.strip() == "" and "\n" in text:
            out.append("\n")  # 保留段落分隔，避免整段挤成一片

    def _drain(self, final: bool) -> str:
        out = []
        while True:
            idx = min((i for i in (self.buf.find(ch) for ch in _SENTENCE_END) if i != -1),
                      default=-1)
            if idx == -1:
                break
            sentence, self.buf = self.buf[:idx + 1], self.buf[idx + 1:]
            self._take(sentence, out)
        # 长时间没有句末标点时，按逗号切出已生成的部分，避免界面长时间空白
        if not final and len(self.buf) >= 60:
            cut = max(self.buf.rfind(ch) for ch in "，,、")
            if cut >= 20:
                sentence, self.buf = self.buf[:cut + 1], self.buf[cut + 1:]
                self._take(sentence, out)
        if final and self.buf.strip():
            sentence, self.buf = self.buf, ""
            self._take(sentence, out)
        return "".join(out)

    def feed(self, piece: str) -> str:
        self.buf += piece
        return self._drain(False)

    def flush(self) -> str:
        return self._drain(True)


class ModelSwitchError(RuntimeError):
    def __init__(self, message: str, rollback_model_id: str | None):
        super().__init__(message)
        self.rollback_model_id = rollback_model_id


def _create_model(model_id: str) -> Llama:
    info = config.get_model_info(model_id)
    return Llama(
        model_path=info["path"],
        n_ctx=config.N_CTX,
        n_batch=config.N_BATCH,
        n_threads=config.N_THREADS,
        n_gpu_layers=config.N_GPU_LAYERS,
        verbose=False,
    )


def _unload_locked():
    global _llm
    _llm = None
    gc.collect()


def get_llm(model_id: str = None) -> Llama:
    """单例加载已验证模型；传入不同 id 时走带失败回滚的切换流程。"""
    global _llm, _active_model_id
    with _model_lock:
        requested = model_id or _active_model_id
        if _llm is not None and requested != _active_model_id:
            return switch_model(requested)
        if _llm is None:
            info = config.get_model_info(requested)
            _llm = _create_model(info["id"])
            _active_model_id = info["id"]
        return _llm


def current_model_id() -> str | None:
    with _model_lock:
        return _active_model_id if _llm is not None else None


def switch_model(model_id: str) -> str:
    """生成锁内卸载并切换；失败时尽力恢复原模型，绝不自动改写默认设置。"""
    global _llm, _active_model_id
    with _model_lock:
        target = config.get_model_info(model_id)["id"]
        if _llm is not None and target == _active_model_id:
            return _active_model_id
        previous_id = _active_model_id
        had_model = _llm is not None
        _unload_locked()
        try:
            _llm = _create_model(target)
            _active_model_id = target
            return target
        except Exception as switch_error:
            rollback_id = None
            if had_model:
                try:
                    _llm = _create_model(previous_id)
                    _active_model_id = previous_id
                    rollback_id = previous_id
                except Exception as rollback_error:
                    _llm = None
                    raise ModelSwitchError(
                        f"候选加载失败：{switch_error}；原模型恢复也失败：{rollback_error}", None
                    ) from switch_error
            raise ModelSwitchError(f"候选加载失败：{switch_error}", rollback_id) from switch_error


def _completion(**kwargs):
    """非流式调用持锁到完整响应返回，避免后台学习时模型被卸载。"""
    with _model_lock:
        return get_llm().create_chat_completion(**kwargs)


def chat(system_text: str, history: list, user_msg: str, stream_cb) -> str:
    """流式对话。生成期间持模型锁，禁止切换/卸载；history 不含 system。"""
    messages = [{"role": "system", "content": system_text}]
    messages.extend(history)
    messages.append({"role": "user", "content": user_msg})

    with _model_lock:
        stream = get_llm().create_chat_completion(
            messages=messages,
            max_tokens=config.MAX_TOKENS,
            temperature=config.TEMPERATURE,
            top_p=config.TOP_P,
            stream=True,
        )
        full = ""
        think_filter = _ThinkFilter()
        dedup = _DedupFilter(user_msg)
        for chunk in stream:
            delta = chunk["choices"][0].get("delta", {}) or {}
            piece = delta.get("content")
            if piece:
                visible = think_filter.feed(piece)
                if visible:
                    cleaned = dedup.feed(visible)
                    if cleaned:
                        full += cleaned
                        stream_cb(cleaned)
        tail = think_filter.flush()
        if tail:
            cleaned = dedup.feed(tail)
            if cleaned:
                full += cleaned
                stream_cb(cleaned)
        cleaned = dedup.flush()
        if cleaned:
            full += cleaned
            stream_cb(cleaned)
        return full


def extract_memory_json(dialogue_text: str) -> dict:
    """从一段对话里抽取用户新信息，返回 dict；抽取失败返回 {}。"""
    prompt = (
        "下面是一段对话，请只提取【对方（用户）】透露的稳定个人信息（名字、年龄、职业/身份、喜好、"
        "重要近况等），忽略模型自己的话。严格只输出一个 JSON 对象，不要有任何多余文字，格式为：\n"
        '{"name": "","info": "","facts": []}\n'
        "如果没有可提取的信息，输出 {}。\n\n对话：\n" + dialogue_text
    )
    try:
        resp = _completion(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=256,
            temperature=0.2,
            top_p=0.9,
            stream=False,
        )
        text = resp["choices"][0]["message"]["content"].strip()
        # 去掉可能的代码围栏
        if text.startswith("```"):
            text = text.strip("`")
            if text.lower().startswith("json"):
                text = text[4:]
        text = text.strip()
        # 截取第一个 { 到最后一个 }
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1:
            return {}
        return json.loads(text[start:end + 1])
    except Exception:
        return {}


def gpu_temp_c():
    """返回 GPU 温度(℃)，读不到返回 None"""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3,
        ).stdout.strip()
        return int(out.splitlines()[0])
    except Exception:
        return None


def _strip_thinking(text: str) -> str:
    tf = _ThinkFilter()
    return (tf.feed(text) + tf.flush()).strip()


def _parse_json(text: str):
    """从模型输出里提取 JSON 对象/数组，失败返回 None"""
    text = (text or "").strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
        text = text.strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        return json.loads(text[start:end + 1])
    except Exception:
        return None


def extract_learning(user_msg: str, assistant_msg: str, history: list = None):
    """统一抽取：用户画像更新 + 新知识条目 + 纠错。一次 LLM 调用。

    返回 dict（可能为空）；GPU 过热返回 None 表示本轮跳过。
    结构：
      {"memory": {"name","info","facts":[]},
       "knowledge": [{"content","category","ask":bool}],
       "correction": {"old","new"} | null}
    """
    # 过热保护：温度过高时不跑这轮抽取，避免叠加负载触发硬件保护
    t = gpu_temp_c()
    if t is not None and t >= config.THERMAL_SKIP_C:
        return None

    recent = ""
    if history:
        for m in history[-4:]:
            role = "用户" if m.get("role") == "user" else "你"
            recent += f"{role}：{m.get('content','')[:200]}\n"
    dialogue = f"{recent}用户：{user_msg}\n你：{assistant_msg}"

    prompt = (
        "阅读下面的对话，完成三件事，严格只输出一个 JSON 对象，不要有任何多余文字或解释：\n"
        "1) memory：只提取【用户明确说出】的稳定个人信息（名字、身份、喜好、重要近况），"
        "不要从助手的话推测，没有就空。\n"
        "2) knowledge：只列出【用户明确说出】且以后仍有用的新信息。"
        "不要保存助手说过的话、助手的能力/人格/口头禅、歌词/例子、闲聊、临时情绪、"
        "用户当前的提问或要求。每条给 content（一句话）、category（user_info/fact/conclusion 三选一）、"
        "ask（仅当你拿不准是否该记、或信息很重要时设 true，否则 false）。没值得记的就给空数组。\n"
        "3) correction：如果用户在纠正你之前说过的话（出现「不对/错了/其实是」等），"
        '给出 {"old":"被纠正的旧说法","new":"正确的新说法"}；没有就 null。\n'
        '输出格式：{"memory":{"name":"","info":"","facts":[]},"knowledge":[],'
        '"correction":null}\n\n对话：\n' + dialogue
    )
    try:
        resp = _completion(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=config.EXTRACT_MAX_TOKENS,
            temperature=0.2,
            top_p=0.9,
            stream=False,
        )
        raw = resp["choices"][0]["message"]["content"] or ""
        text = _strip_thinking(raw)
        obj = _parse_json(text)
        if not isinstance(obj, dict):
            return {}
        obj.setdefault("memory", {})
        obj.setdefault("knowledge", [])
        obj.setdefault("correction", None)

        # 防止模型把自己的回答当成用户知识保存，形成“越聊越复读”的自我强化
        def not_assistant_echo(value) -> bool:
            text = str(value or "").strip()
            return bool(text) and not (text in assistant_msg and text not in user_msg)

        mem = obj.get("memory")
        if isinstance(mem, dict):
            facts = []
            for fact in mem.get("facts") or []:
                if isinstance(fact, dict):
                    fact = fact.get("content")
                if not_assistant_echo(fact):
                    facts.append(str(fact).strip())
            mem["facts"] = facts
        else:
            obj["memory"] = {}

        knowledge = []
        for item in obj.get("knowledge") or []:
            if isinstance(item, dict) and not_assistant_echo(item.get("content")):
                item["content"] = str(item["content"]).strip()
                knowledge.append(item)
        obj["knowledge"] = knowledge

        corr = obj.get("correction")
        if isinstance(corr, dict) and not not_assistant_echo(corr.get("new")):
            obj["correction"] = None
        return obj
    except Exception:
        return {}
