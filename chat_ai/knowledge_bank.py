# -*- coding: utf-8 -*-
"""自主学习知识银行：从对话中自动抽取的知识条目，持久化 + 语义检索。

条目存于 data/knowledge_bank.json。模型权重不变，只做"可检索记忆"，安全可控。
嵌入器复用知识库（KnowledgeBase）已加载的实例，避免重复加载 sentence-transformers；
若嵌入器不可用，自动降级为字符 trigram 相似度（无需 fit，支持增量写入）。
"""
import json
import os
import re
import threading
import time
import uuid

import numpy as np

from . import config

CATEGORY_LABEL = {
    "user_info": "关于你",
    "fact": "事实",
    "conclusion": "结论",
    "correction": "纠正",
}

# 校验抽取结果：标题式短句、疑问句、用户原话和模型自述都不该入库
_QUESTION_RE = re.compile(r"[？?]|^(?:什么|怎么|为什么|如何|哪|是否|多少)")
_STRIP_RE = re.compile(r"[\s。！？!?；;，,、．.…~～—\-“”\"'‘’（）()《》\[\]【】]")
_STABLE_MARK_RE = re.compile(r"我叫|我是|我在|我住|我的|我今年|我喜欢|我养|我姓")
_WORLD_FACT_RE = re.compile(r"世界上|地球上|历史上")


def _norm(text: str) -> str:
    return _STRIP_RE.sub("", str(text or ""))


def _reject_content(content: str, user_norm: str, assistant_norm: str) -> bool:
    norm = _norm(content)
    if len(content) < 6 or not norm:
        return True
    if _QUESTION_RE.search(content) or _WORLD_FACT_RE.search(content):
        return True
    if content.endswith("了") and "我" not in content:
        return True   # “和好朋友吵架了”这类一次性事件，不是可复用知识
    if norm in assistant_norm and norm not in user_norm:
        return True
    if norm in user_norm and not _STABLE_MARK_RE.search(content):
        return True
    return False


class KnowledgeBank:
    def __init__(self, embedder_getter=None):
        """embedder_getter: 可选，返回一个有 encode([text]) 方法的嵌入器或 None"""
        os.makedirs(config.DATA_DIR, exist_ok=True)
        self.lock = threading.Lock()
        self._embedder_getter = embedder_getter
        self.items: list = self._load()

    # ---------- 持久化 ----------
    def _load(self) -> list:
        if not os.path.isfile(config.KBANK_FILE):
            return []
        try:
            with open(config.KBANK_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                return data
        except Exception:
            pass
        return []

    def _save(self):
        with open(config.KBANK_FILE, "w", encoding="utf-8") as f:
            json.dump(self.items, f, ensure_ascii=False, indent=2)

    # ---------- 嵌入 / 相似度 ----------
    def _get_embedder(self):
        if self._embedder_getter is not None:
            try:
                return self._embedder_getter()
            except Exception:
                return None
        return None

    @staticmethod
    def _trigrams(text: str):
        t = text.lower()
        return set(t[i:i + 3] for i in range(len(t) - 2)) or {t}

    def _index_item(self, item: dict):
        """为条目计算并缓存向量（有嵌入器时），无则缓存 trigram 集合"""
        emb = self._get_embedder()
        if emb is not None:
            try:
                item["embedding"] = emb.encode([item["content"]])[0].tolist()
                item["grams"] = None
                return
            except Exception:
                pass
        item["embedding"] = None
        item["grams"] = sorted(self._trigrams(item["content"]))

    def _score(self, query: str, item: dict) -> float:
        emb = self._get_embedder()
        if emb is not None and item.get("embedding"):
            try:
                qv = emb.encode([query])[0]
                iv = np.asarray(item["embedding"], dtype=np.float32)
                a = np.linalg.norm(qv)
                b = np.linalg.norm(iv)
                if a == 0 or b == 0:
                    return 0.0
                return float(np.dot(qv, iv) / (a * b))
            except Exception:
                pass
        qg = self._trigrams(query)
        ig = set(item.get("grams") or self._trigrams(item["content"]))
        if not qg or not ig:
            return 0.0
        return len(qg & ig) / len(qg | ig)  # Jaccard

    # ---------- 写入 ----------
    def _make_item(self, content: str, category: str, source: str = "", ask: bool = False) -> dict:
        item = {
            "id": uuid.uuid4().hex[:12],
            "content": content.strip(),
            "category": self._norm_category(category),
            "source": source,
            "ts": time.time(),
            "superseded": False,
            "ask": ask,
            "embedding": None,
            "grams": None,
        }
        self._index_item(item)
        return item

    @staticmethod
    def _norm_category(c) -> str:
        c = str(c or "").strip().lower()
        if c in CATEGORY_LABEL:
            return c
        return "fact"

    def add_confirmed(self, item: dict):
        """用户在确认弹窗里点了保存：直接入库（条目已构建好）"""
        with self.lock:
            if any(it["id"] == item.get("id") for it in self.items):
                return
            if any(not it["superseded"] and it["content"] == item["content"] for it in self.items):
                return
            self.items.append(item)
            self._save()

    def apply_learning(self, result: dict, user_msg: str = "", assistant_msg: str = ""):
        """消化一轮抽取结果。返回 (自动保存数, 待确认条目列表)。

        result 结构：
          {"memory": {...}, "knowledge": [{content, category, ask}],
           "correction": {"old": "...", "new": "..."} | null}
        """
        saved = 0
        to_confirm = []
        if not isinstance(result, dict):
            return saved, to_confirm
        user_norm = _norm(user_msg)
        assistant_norm = _norm(assistant_msg)

        with self.lock:
            # 1) 纠错：先把冲突的旧条目标为过期，再写入新认知
            corr = result.get("correction")
            if isinstance(corr, dict):
                old = str(corr.get("old") or "").strip()
                new = str(corr.get("new") or "").strip()
                if new:
                    for it in self.items:
                        if it["superseded"]:
                            continue
                        if old and (old in it["content"] or self._score(old, it) > 0.5):
                            it["superseded"] = True
                    # 去重：已有相同的非过期条目就不再重复写入
                    if any(not it["superseded"] and it["content"] == new for it in self.items):
                        pass
                    else:
                        item = self._make_item(new, "correction", source=f"纠正：{old}" if old else "用户纠正")
                        self.items.append(item)
                        saved += 1

            # 2) 新知识条目
            for k in result.get("knowledge") or []:
                if not isinstance(k, dict):
                    continue
                content = str(k.get("content") or "").strip()
                if _reject_content(content, user_norm, assistant_norm):
                    continue
                category = self._norm_category(k.get("category"))
                ask = bool(k.get("ask"))
                if any(not it["superseded"] and it["content"] == content for it in self.items):
                    continue
                item = self._make_item(content, category, source="对话中学习", ask=ask)
                if ask:
                    to_confirm.append(item)
                else:
                    self.items.append(item)
                    saved += 1

            if saved or to_confirm:
                self._save()
        return saved, to_confirm

    # ---------- 检索 ----------
    def search(self, query: str, top_k: int = None) -> str:
        """返回拼接好的参考文本（含来源/时间），无结果返回空串"""
        if not query or not self.items:
            return ""
        top_k = top_k or config.KBANK_TOP_K
        scored = []
        for it in self.items:
            if it.get("superseded"):
                continue
            s = self._score(query, it)
            if s >= config.KBANK_SIM_THRESHOLD:
                scored.append((s, it))
        scored.sort(key=lambda x: x[0], reverse=True)
        parts = []
        for s, it in scored[:top_k]:
            t = time.strftime("%Y-%m-%d", time.localtime(it["ts"]))
            label = CATEGORY_LABEL.get(it["category"], "知识")
            parts.append(f"[{t} 学到的{label}] {it['content']}")
        return "\n".join(parts)

    # ---------- 管理 ----------
    def all(self) -> list:
        with self.lock:
            return sorted(self.items, key=lambda x: x.get("ts", 0), reverse=True)

    def count_active(self) -> int:
        with self.lock:
            return sum(1 for it in self.items if not it.get("superseded"))

    def delete(self, item_id: str):
        with self.lock:
            self.items = [it for it in self.items if it.get("id") != item_id]
            self._save()

    def clear(self):
        with self.lock:
            self.items.clear()
            self._save()
