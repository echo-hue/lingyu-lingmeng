# -*- coding: utf-8 -*-
"""知识库 RAG：文档分块、嵌入、检索。embedder 可插拔，默认 sentence-transformers，失败降级到字符 n-gram。"""
import json
import os
import re
from collections import Counter

import numpy as np

from . import config


class CharNgramEmbedder:
    """零依赖降级嵌入器：字符 3-gram TF，余弦相似度。质量一般但保证可用。"""

    def __init__(self, n: int = 3):
        self.n = n
        self.vocab: dict = {}

    def _grams(self, text: str):
        t = text.lower()
        return [t[i:i + self.n] for i in range(len(t) - self.n + 1)] or [t]

    def fit(self, texts):
        grams = set()
        for t in texts:
            grams.update(self._grams(t))
        self.vocab = {g: i for i, g in enumerate(sorted(grams))}

    def encode(self, texts, normalize_embeddings=True):
        dim = max(len(self.vocab), 1)
        vecs = np.zeros((len(texts), dim), dtype=np.float32)
        for row, t in enumerate(texts):
            for g, cnt in Counter(self._grams(t)).items():
                idx = self.vocab.get(g)
                if idx is not None:
                    vecs[row, idx] = cnt
        if normalize_embeddings:
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            vecs /= norms
        return vecs

    def to_dict(self):
        return {"type": "charngram", "n": self.n, "vocab": self.vocab}

    @classmethod
    def from_dict(cls, d):
        e = cls(n=d.get("n", 3))
        e.vocab = d.get("vocab", {})
        return e


class _STEmbedder:
    """sentence-transformers 嵌入器包装，加载失败抛异常由外层降级。"""

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)

    def fit(self, texts):
        pass  # 预训练模型无需 fit

    def encode(self, texts, normalize_embeddings=True):
        return self.model.encode(
            list(texts), normalize_embeddings=normalize_embeddings, show_progress_bar=False
        ).astype(np.float32)

    def to_dict(self):
        return {"type": "st", "model": config.EMBED_MODEL}


class KnowledgeBase:
    def __init__(self):
        os.makedirs(config.KNOWLEDGE_DIR, exist_ok=True)
        self.embedder = None
        self.chunks: list = []      # [{text, source, embedding}]
        self._ready = False

    # ---------- 嵌入器 ----------
    def _ensure_embedder(self):
        if self.embedder is not None:
            return self.embedder
        try:
            self.embedder = _STEmbedder(config.EMBED_MODEL)
        except Exception:
            self.embedder = CharNgramEmbedder()
        return self.embedder

    def embedder_name(self) -> str:
        e = self._ensure_embedder()
        return "sentence-transformers" if isinstance(e, _STEmbedder) else "字符n-gram(降级)"

    # ---------- 文档切块 ----------
    @staticmethod
    def _chunk_text(text: str, size: int, overlap: int):
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        if not text:
            return []
        chunks = []
        step = max(size - overlap, 1)
        for i in range(0, len(text), step):
            piece = text[i:i + size]
            if piece.strip():
                chunks.append(piece)
            if i + size >= len(text):
                break
        return chunks

    def _collect_files(self):
        files = []
        for name in sorted(os.listdir(config.KNOWLEDGE_DIR)):
            if name.lower().endswith((".txt", ".md")):
                files.append(name)
        return files

    # ---------- 索引构建 ----------
    def build_index(self, progress_cb=None):
        """扫描知识库目录，切块+嵌入，存盘。progress_cb(done,total)。"""
        files = self._collect_files()
        if progress_cb:
            progress_cb(0, len(files))
        chunk_texts = []
        chunk_sources = []
        for idx, name in enumerate(files):
            path = os.path.join(config.KNOWLEDGE_DIR, name)
            try:
                with open(path, "r", encoding="utf-8") as f:
                    text = f.read()
            except Exception:
                continue
            for ch in self._chunk_text(text, config.KB_CHUNK_SIZE, config.KB_CHUNK_OVERLAP):
                chunk_texts.append(ch)
                chunk_sources.append(name)
            if progress_cb:
                progress_cb(idx + 1, len(files))

        embedder = self._ensure_embedder()
        if isinstance(embedder, CharNgramEmbedder):
            embedder.fit(chunk_texts)

        embeddings = embedder.encode(chunk_texts) if chunk_texts else np.zeros((0, 1))
        self.chunks = [
            {"text": t, "source": s, "embedding": emb.tolist()}
            for t, s, emb in zip(chunk_texts, chunk_sources, embeddings)
        ]
        self._save()
        self._ready = True
        return len(self.chunks)

    def _save(self):
        data = {
            "embedder": self.embedder.to_dict() if self.embedder else {"type": "none"},
            "chunks": self.chunks,
        }
        with open(config.KB_INDEX_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)

    def load_index(self):
        """启动时加载已有索引；没有索引则不构建（等用户点重建）"""
        if not os.path.isfile(config.KB_INDEX_FILE):
            self._ready = True
            return 0
        try:
            with open(config.KB_INDEX_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            ed = data.get("embedder", {})
            if ed.get("type") == "charngram":
                self.embedder = CharNgramEmbedder.from_dict(ed)
            elif ed.get("type") == "st":
                self.embedder = _STEmbedder(config.EMBED_MODEL)  # 可能触发下载
            else:
                self.embedder = None
            self.chunks = data.get("chunks", [])
            self._ready = True
            return len(self.chunks)
        except Exception:
            self._ready = True
            return 0

    # ---------- 检索 ----------
    def is_ready(self) -> bool:
        return self._ready

    def search(self, query: str, top_k: int = None) -> str:
        """返回拼接好的参考资料文本（含来源），无结果返回空串"""
        if not self.chunks or self.embedder is None:
            return ""
        top_k = top_k or config.KB_TOP_K
        qvec = self.embedder.encode([query])[0]
        qnorm = np.linalg.norm(qvec)
        if qnorm == 0:
            return ""
        qvec = qvec / qnorm
        scores = []
        for c in self.chunks:
            emb = np.asarray(c["embedding"], dtype=np.float32)
            n = np.linalg.norm(emb)
            if n == 0:
                scores.append(0.0)
                continue
            scores.append(float(np.dot(qvec, emb / n)))
        order = np.argsort(scores)[::-1][:top_k]
        parts = []
        for i in order:
            # sentence-transformers 可用余弦阈值过滤弱相关；字符 n-gram 降级检索保留原行为。
            min_score = config.KB_SIM_THRESHOLD if isinstance(self.embedder, _STEmbedder) else 0.0
            if scores[i] <= min_score:
                continue
            parts.append(f"[来源: {self.chunks[i]['source']}]\n{self.chunks[i]['text']}")
        return "\n\n".join(parts)
