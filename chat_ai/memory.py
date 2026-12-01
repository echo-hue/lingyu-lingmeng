# -*- coding: utf-8 -*-
"""记忆管理：短期对话记忆（滑动窗口）+ 长期记忆（JSON 持久化）"""
import json
import os
import re
import threading

from . import config
from . import llm_client

# 校验模型抽取结果：7B 经常把用户原话、自己的回答当成"用户信息"存下来
_QUESTION_RE = re.compile(r"[？?]|^(?:什么|怎么|为什么|如何|哪|是否|多少)")
_STABLE_MARK_RE = re.compile(r"我叫|我是|我在|我住|我的|我今年|我喜欢|我养|我姓")
_WORLD_FACT_RE = re.compile(r"世界上|地球上|历史上")
_STRIP_RE = re.compile(r"[\s。！？!?；;，,、．.…~～—\-“”\"'‘’（）()《》\[\]【】]")
_NAME_RE = re.compile(r"^[\u4e00-\u9fa5]{2,4}$|^[A-Za-z][A-Za-z .·]{1,19}$")


def _norm(text: str) -> str:
    return _STRIP_RE.sub("", str(text or ""))


def _is_echo(text: str, user_norm: str, assistant_norm: str) -> bool:
    """内容只是复述用户原话或模型自己说过的话（而非稳定信息）"""
    norm = _norm(text)
    if not norm:
        return True
    if norm in user_norm and not _STABLE_MARK_RE.search(text):
        return True   # 用户随口说的事件，不是稳定信息
    if norm in assistant_norm and norm not in user_norm:
        return True   # 模型自己的说法被当成了用户信息
    return False


class MemoryManager:
    def __init__(self):
        os.makedirs(config.DATA_DIR, exist_ok=True)
        self.lock = threading.Lock()
        self.short_term: list = []          # 当前会话消息 [{role, content}, ...]
        self.long_term: dict = self._load()  # {name, info, facts: []}

    # ---------- 持久化 ----------
    def _load(self) -> dict:
        if os.path.isfile(config.MEMORY_FILE):
            try:
                with open(config.MEMORY_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    data.setdefault("name", "")
                    data.setdefault("info", "")
                    data.setdefault("facts", [])
                    return data
            except Exception:
                pass
        return {"name": "", "info": "", "facts": []}

    def _save(self):
        with open(config.MEMORY_FILE, "w", encoding="utf-8") as f:
            json.dump(self.long_term, f, ensure_ascii=False, indent=2)

    # ---------- 短期记忆 ----------
    def add_user(self, text: str):
        with self.lock:
            self.short_term.append({"role": "user", "content": text})
            self._trim()

    def add_assistant(self, text: str):
        with self.lock:
            self.short_term.append({"role": "assistant", "content": text})
            self._trim()

    def get_history(self) -> list:
        """返回给模型的短期历史（不含 system），滑动窗口已控制长度"""
        with self.lock:
            return list(self.short_term)

    def clear_short_term(self):
        with self.lock:
            self.short_term.clear()

    def _trim(self):
        # 只保留最近 SHORT_TERM_MAX 条，防止撑爆上下文
        if len(self.short_term) > config.SHORT_TERM_MAX:
            self.short_term = self.short_term[-config.SHORT_TERM_MAX:]

    # ---------- 长期记忆 ----------
    def to_text(self) -> str:
        """把长期记忆渲染成给 system prompt 的文本"""
        lines = []
        if self.long_term.get("name"):
            lines.append(f"对方名字：{self.long_term['name']}")
        if self.long_term.get("info"):
            lines.append(f"对方信息：{self.long_term['info']}")
        facts = self.long_term.get("facts") or []
        if facts:
            lines.append("已知事实：\n- " + "\n- ".join(facts[-10:]))
        return "\n".join(lines)

    def try_extract_and_save(self, user_msg: str, assistant_msg: str):
        """从一轮对话里抽取用户新信息并写入长期记忆（在后台线程调用，不阻塞 UI）"""
        dialogue = f"用户：{user_msg}\n你：{assistant_msg}"
        extracted = llm_client.extract_memory_json(dialogue)
        if not extracted:
            return
        self.apply_extraction(extracted)

    def apply_extraction(self, extracted: dict, user_msg: str = "", assistant_msg: str = ""):
        """把抽取到的用户画像信息合并进长期记忆并落盘（校验后写入，拒绝原话复述）"""
        if not isinstance(extracted, dict):
            return
        user_norm = _norm(user_msg)
        assistant_norm = _norm(assistant_msg)
        with self.lock:
            changed = False
            name = str(extracted.get("name") or "").strip()
            if name and not self.long_term.get("name") and _NAME_RE.match(name):
                self.long_term["name"] = name
                changed = True
            info = str(extracted.get("info") or "").strip()
            if info:
                for part in re.split(r"[；;]", info):
                    part = part.strip()
                    if (len(part) < 6 or _QUESTION_RE.search(part)
                            or _WORLD_FACT_RE.search(part)
                            or _is_echo(part, user_norm, assistant_norm)):
                        continue
                    old = self.long_term.get("info") or ""
                    if part in old:
                        continue
                    self.long_term["info"] = (old + "；" + part).strip("；") if old else part
                    changed = True
            for fact in extracted.get("facts") or []:
                # 兼容模型偶尔返回 {"content": "..."}，避免把字典原文存进记忆
                if isinstance(fact, dict):
                    fact = fact.get("content")
                fact = str(fact or "").strip()
                if (len(fact) < 6 or _QUESTION_RE.search(fact)
                        or _WORLD_FACT_RE.search(fact)
                        or _is_echo(fact, user_norm, assistant_norm)):
                    continue
                if fact not in self.long_term["facts"]:
                    self.long_term["facts"].append(fact)
                    changed = True
            if changed:
                self._save()

    def clear_long_term(self):
        with self.lock:
            self.long_term = {"name": "", "info": "", "facts": []}
            self._save()
