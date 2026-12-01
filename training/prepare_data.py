# -*- coding: utf-8 -*-
"""下载已许可的真实数据，清洗、去重并按会话/近重复簇冻结数据切分。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import tarfile
import time
import unicodedata
from collections import Counter, defaultdict
from urllib.request import Request, urlopen

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_FILE = Path(__file__).with_name("sources.json")
RAW_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "data" / "training"

GENERAL_SYSTEM_ZH = "你是一个有帮助、诚实、严谨的 AI 助手。直接回应用户请求，不编造事实；不确定时明确说明。"
GENERAL_SYSTEM_EN = "You are a helpful, honest and careful AI assistant. Answer the request directly, do not invent facts, and state uncertainty clearly."
EMPATHY_SYSTEM = (
    "You are an empathetic conversation partner. Listen without judging, respond naturally and specifically, "
    "and do not diagnose, prescribe, moralize, or use a fixed formula. This dataset teaches conversation only, "
    "not professional therapy. Crisis handling remains a separate deterministic safety system."
)

# 陪伴场景定向：考试题与价值观选择题教模型答题/复述，直接排除；通用指令能力限量保留防退化。
BLOCKED_TASKS = {"exam", "value_alignment"}
GENERAL_CAP = 1000

EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)
CN_ID_RE = re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)")
CN_MOBILE_RE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d{1,3}[ .-]?)?(?:\(?\d{2,4}\)?[ .-]?){2,4}\d{3,4}(?!\w)")
ADDRESS_RE = re.compile(
    r"(?:[\u4e00-\u9fff]{2,12}[省市自治区]){1,3}[\u4e00-\u9fff]{2,20}(?:区|县|镇|乡|街道)"
    r"[\u4e00-\u9fff0-9号栋单元室路街巷-]{4,40}|\b\d{1,6}\s+[A-Za-z0-9 .'-]+\s+"
    r"(?:Street|St\.|Road|Rd\.|Avenue|Ave\.|Lane|Drive|Dr\.)\b",
    re.I,
)
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
SPACE_RE = re.compile(r"[ \t]+")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_key(value: str, seed: int = 20261125) -> str:
    return hashlib.sha256(f"{seed}:{value}".encode("utf-8")).hexdigest()


def download_file(url: str, destination: Path) -> dict:
    """流式下载并校验落盘文件；HF 镜像只是传输层，revision 仍指向原始仓库。"""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and destination.stat().st_size:
        return {"url": url, "path": str(destination.relative_to(PROJECT_ROOT)),
                "bytes": destination.stat().st_size, "sha256": sha256_file(destination)}
    temporary = destination.with_suffix(destination.suffix + ".part")
    request = Request(url, headers={"User-Agent": "local-psychology-research/1.0"})
    try:
        with urlopen(request, timeout=90) as response, temporary.open("wb") as output:
            for block in iter(lambda: response.read(1024 * 1024), b""):
                output.write(block)
    except Exception as primary_error:
        # 某些 HF CDN 重定向不接受 Python urllib；curl 仅作为同一 URL 的下载后端。
        result = subprocess.run(
            ["curl.exe", "-L", "--fail", "--retry", "2", "--connect-timeout", "30",
             "--output", str(temporary), url],
            capture_output=True, text=True,
        )
        if result.returncode:
            raise RuntimeError(f"下载失败 {url}: {primary_error}; {result.stderr[-1000:]}") from primary_error
    os.replace(temporary, destination)
    return {"url": url, "path": str(destination.relative_to(PROJECT_ROOT)),
            "bytes": destination.stat().st_size, "sha256": sha256_file(destination)}


def normalize_text(value) -> str:
    text = unicodedata.normalize("NFC", str(value or "")).replace("\r\n", "\n").replace("\r", "\n")
    text = CONTROL_RE.sub("", text).replace("_comma_", ",")
    text = "\n".join(SPACE_RE.sub(" ", line).strip() for line in text.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def contains_pii(text: str) -> bool:
    if EMAIL_RE.search(text) or CN_ID_RE.search(text) or CN_MOBILE_RE.search(text) or ADDRESS_RE.search(text):
        return True
    for match in PHONE_RE.finditer(text):
        digits = re.sub(r"\D", "", match.group(0))
        if 8 <= len(digits) <= 15:
            return True
    return False


def detect_language(text: str) -> str:
    cjk = len(re.findall(r"[\u3400-\u9fff]", text))
    latin = len(re.findall(r"[A-Za-z]", text))
    if cjk >= 2 and cjk >= latin * 0.02:
        return "zh"
    if latin >= 2:
        return "en"
    return "unknown"


def make_record(source: str, conversation_id: str, language: str, task: str,
                turns: list[dict], system: str, original_split: str = "source") -> dict:
    messages = [{"role": "system", "content": normalize_text(system)}]
    last_role = "system"
    for turn in turns:
        role = turn.get("role")
        content = normalize_text(turn.get("content"))
        if role not in {"user", "assistant"} or not content:
            continue
        if role == last_role:
            messages[-1]["content"] += "\n" + content
        else:
            messages.append({"role": role, "content": content})
        last_role = role
    while len(messages) > 1 and messages[-1]["role"] == "user":
        messages.pop()
    return {
        "id": f"{source}:{conversation_id}",
        "source": source,
        "conversation_id": f"{source}:{conversation_id}",
        "language": language,
        "task": task,
        "original_split": original_split,
        "messages": messages,
    }


def validate_record(record: dict) -> str | None:
    messages = record.get("messages", [])
    if len(messages) < 3 or messages[0].get("role") != "system":
        return "missing_turns"
    if not any(m.get("role") == "assistant" for m in messages):
        return "missing_assistant"
    expected = "user"
    for message in messages[1:]:
        if message.get("role") != expected:
            return "role_order"
        content = message.get("content", "")
        if len(content) < 2:
            return "empty_or_short"
        if len(content) > (6000 if expected == "assistant" else 4000):
            return "abnormal_length"
        expected = "assistant" if expected == "user" else "user"
    joined = "\n".join(m.get("content", "") for m in messages)
    if len(joined) > 12000:
        return "abnormal_length"
    if contains_pii(joined):
        return "privacy"
    conversation_text = "\n".join(m.get("content", "") for m in messages[1:])
    language = detect_language(conversation_text)
    if record.get("language") == "zh" and language != "zh":
        return "language"
    if language == "unknown":
        return "language"
    return None


def assistant_text(record: dict) -> str:
    return "\n".join(m["content"] for m in record["messages"] if m.get("role") == "assistant")


def last_user_text(record: dict) -> str:
    for message in reversed(record["messages"]):
        if message.get("role") == "user":
            return message.get("content", "")
    return ""


def _ngrams(text: str, size: int = 3) -> set[str]:
    compact = re.sub(r"\W+", "", text.lower())
    return {compact[i:i + size] for i in range(max(0, len(compact) - size + 1))}


def echo_ratio(assistant: str, user: str) -> float:
    """assistant 有多少 3-gram 直接复制用户文本；高值说明是复述而非回应。"""
    assistant_grams = _ngrams(assistant)
    if not assistant_grams:
        return 0.0
    return len(assistant_grams & _ngrams(user)) / len(assistant_grams)


def quality_gate(record: dict) -> str | None:
    """陪伴数据质量门控：过短、复述用户文本的样本不进入训练。"""
    answer = assistant_text(record)
    question = last_user_text(record)
    language = record.get("language")
    if language == "zh":
        if len(re.findall(r"[\u3400-\u9fff]", answer)) < 40:
            return "assistant_too_short_zh"
    elif language == "en":
        if len(re.findall(r"[A-Za-z]+", answer)) < 18:
            return "assistant_too_short_en"
    if echo_ratio(answer, question) > 0.6:
        return "echoes_user"
    return None


def hf_file_url(config: dict, relative_path: str, mirror: str) -> str:
    return f"{mirror}/datasets/{config['repo_id']}/resolve/{config['revision']}/{relative_path}"


def read_json_records(path: Path):
    text = path.read_text(encoding="utf-8-sig").strip()
    if not text:
        return []
    if text.startswith("["):
        return json.loads(text)
    return [json.loads(line) for line in text.split("\n") if line.strip()]


def coig_records(path: Path, filename: str):
    if filename.endswith(".tar.gz"):
        # gzip 归档按成员名随机 extractfile 会反复从头解压；流式顺序读取只解压一次。
        # 固定原始归档的 SHA256，因此其物理顺序本身就是可复现的取样顺序。
        with tarfile.open(path, "r|gz") as archive:
            for member in archive:
                if not member.isfile() or not member.name.endswith(".json"):
                    continue
                extracted = archive.extractfile(member)
                if extracted is None:
                    continue
                data = json.loads(extracted.read().decode("utf-8"))
                turns = []
                for index in range(10):
                    item = data.get(f"round_{index}")
                    if not item:
                        continue
                    try:
                        conversation = json.loads(item["response"])
                        turns.extend([
                            {"role": "user", "content": conversation["Q"]},
                            {"role": "assistant", "content": conversation["A"]},
                        ])
                    except (KeyError, TypeError, json.JSONDecodeError):
                        continue
                yield make_record("coig", f"correction:{member.name}", "zh", "multi_turn_correction",
                                  turns, GENERAL_SYSTEM_ZH)
        return

    for index, data in enumerate(read_json_records(path)):
        instruction = question = answer = ""
        task = "general_instruction"
        if filename == "translated_instructions.jsonl":
            instruction = data.get("trans_instruction", "")
            question = data.get("trans_input", "")
            answer = data.get("trans_output", "")
        elif filename == "human_value_alignment_instructions_part1.json":
            instruction = data.get("instruction", "")
            question = data.get("input", "")
            answer = data.get("output", "")
            task = "value_alignment"
        elif filename in {"exam_instructions.jsonl", "human_value_alignment_instructions_part2.json"}:
            instruction = data.get("textbox_q_instruction", "")
            context = data.get("textbox_q_context", "")
            question = (context + "\n" if context else "") + data.get("textbox_question", "")
            answer = data.get("textbox_answer_analysis") or data.get("textbox_answer", "")
            task = "exam" if filename.startswith("exam") else "value_alignment"
        if instruction and question:
            question = instruction + "\n" + question
        elif instruction:
            question = instruction
        yield make_record("coig", f"{filename}:{index}", "zh", task, [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ], GENERAL_SYSTEM_ZH)


def prepare_coig(config: dict, mirror: str):
    files = []
    records = []
    rejected = Counter()
    raw_count = 0
    for filename, quota in config["quota"].items():
        path = RAW_DIR / "coig" / filename
        files.append(download_file(hf_file_url(config, filename, mirror), path))
        accepted = 0
        for record in coig_records(path, filename):
            raw_count += 1
            reason = validate_record(record)
            if reason:
                rejected[reason] += 1
                continue
            records.append(record)
            accepted += 1
            if accepted >= quota:
                break
        print(f"coig/{filename}: 接受 {accepted}/{quota}，累计原始记录 {raw_count}", flush=True)
    return records, {"raw": raw_count, "retained_before_global": len(records),
                     "excluded": dict(rejected), "files": files}


def prepare_oasst(config: dict, mirror: str):
    import pyarrow.parquet as pq

    files = []
    messages_by_tree = defaultdict(list)
    raw_count = 0
    rejected = Counter()
    for relative in config["files"]:
        path = RAW_DIR / "oasst1" / Path(relative).name
        files.append(download_file(hf_file_url(config, relative, mirror), path))
        original_split = "validation" if "validation" in relative else "train"
        parquet = pq.ParquetFile(path)
        columns = ["message_id", "parent_id", "text", "role", "lang", "review_result",
                   "deleted", "rank", "synthetic", "message_tree_id", "created_date"]
        for batch in parquet.iter_batches(batch_size=2048, columns=columns):
            for row in batch.to_pylist():
                raw_count += 1
                if row["deleted"] or not row["review_result"] or row["synthetic"]:
                    rejected["moderation_or_synthetic"] += 1
                    continue
                if row["lang"] not in config["languages"]:
                    rejected["language"] += 1
                    continue
                row["text"] = normalize_text(row["text"])
                row["original_split"] = original_split
                messages_by_tree[str(row["message_tree_id"])].append(row)

    records = []
    for tree_id, tree_messages in messages_by_tree.items():
        by_id = {str(item["message_id"]): item for item in tree_messages}
        children = defaultdict(list)
        roots = []
        for item in tree_messages:
            parent = str(item["parent_id"]) if item["parent_id"] else None
            if parent is None or parent not in by_id:
                roots.append(item)
            else:
                children[parent].append(item)
        if not roots:
            rejected["missing_root"] += 1
            continue
        root = sorted(roots, key=lambda item: stable_key(str(item["message_id"])))[0]
        language = root["lang"]
        path = []
        current = root
        visited = set()
        while current and str(current["message_id"]) not in visited:
            visited.add(str(current["message_id"]))
            path.append(current)
            expected = "assistant" if current["role"] in {"prompter", "user"} else "prompter"
            candidates = [item for item in children.get(str(current["message_id"]), [])
                          if item["role"] in ({expected} if expected == "assistant" else {"prompter", "user"})
                          and item["lang"] == language]
            if not candidates:
                break
            if expected == "assistant":
                candidates.sort(key=lambda item: (item["rank"] is None,
                                                  item["rank"] if item["rank"] is not None else 10**9,
                                                  stable_key(str(item["message_id"]))))
            else:
                candidates.sort(key=lambda item: (str(item.get("created_date") or ""),
                                                  stable_key(str(item["message_id"]))))
            current = candidates[0]
        turns = [{"role": "user" if item["role"] in {"prompter", "user"} else "assistant",
                  "content": item["text"]} for item in path]
        record = make_record("oasst1", tree_id, language, "human_conversation", turns,
                             GENERAL_SYSTEM_ZH if language == "zh" else GENERAL_SYSTEM_EN,
                             root["original_split"])
        reason = validate_record(record)
        if reason:
            rejected[reason] += 1
        else:
            records.append(record)

    # 防止英文大树挤掉全部中文；上限仍是清单中的总配额，不生成新数据。
    quota = config["quota"]
    zh = sorted((r for r in records if r["language"] == "zh"), key=lambda r: stable_key(r["id"]))
    en = sorted((r for r in records if r["language"] == "en"), key=lambda r: stable_key(r["id"]))
    zh_take = min(len(zh), quota // 2)
    selected = zh[:zh_take]
    remaining = quota - len(selected)
    selected.extend(en[:remaining])
    if len(selected) < quota:
        selected.extend(zh[zh_take:quota - len(selected) + zh_take])
    return selected, {"raw": raw_count, "conversation_paths": len(records),
                      "retained_before_global": len(selected), "excluded": dict(rejected), "files": files}


def prepare_empathetic(config: dict):
    path = RAW_DIR / "empathetic_dialogues" / "empatheticdialogues.tar.gz"
    file_info = download_file(config["archive_url"], path)
    conversations = defaultdict(list)
    raw_count = 0
    with tarfile.open(path, "r:gz") as archive:
        for split in ("train", "valid", "test"):
            member_name = f"empatheticdialogues/{split}.csv"
            extracted = archive.extractfile(member_name)
            if extracted is None:
                raise FileNotFoundError(f"归档缺少 {member_name}")
            text = io.TextIOWrapper(extracted, encoding="utf-8-sig", newline="")
            for row in csv.DictReader(text):
                raw_count += 1
                row["original_split"] = split
                conversations[(split, row["conv_id"])].append(row)
    records = []
    rejected = Counter()
    for (split, conv_id), rows in conversations.items():
        rows.sort(key=lambda row: int(row["utterance_idx"]))
        first_speaker = rows[0]["speaker_idx"]
        turns = []
        for row in rows:
            role = "user" if row["speaker_idx"] == first_speaker else "assistant"
            turns.append({"role": role, "content": row["utterance"]})
        if turns and turns[0]["role"] == "user":
            situation = normalize_text(rows[0].get("prompt"))
            emotion = normalize_text(rows[0].get("context"))
            prefix = ""
            if situation:
                prefix += f"Situation: {situation}\n"
            if emotion:
                prefix += f"Emotion: {emotion}\n"
            if prefix:
                turns[0]["content"] = prefix + "\n" + str(turns[0]["content"])
        record = make_record("empathetic_dialogues", f"{split}:{conv_id}", "en", "empathetic_conversation",
                             turns, EMPATHY_SYSTEM, split)
        reason = validate_record(record)
        if reason:
            rejected[reason] += 1
        else:
            records.append(record)
    records.sort(key=lambda record: stable_key(record["id"]))
    records = records[:config["quota"]]
    return records, {"raw": raw_count, "conversations": len(conversations),
                     "retained_before_global": len(records), "excluded": dict(rejected), "files": [file_info]}


class UnionFind:
    def __init__(self, size):
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, item):
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left, right):
        left, right = self.find(left), self.find(right)
        if left == right:
            return
        if self.rank[left] < self.rank[right]:
            left, right = right, left
        self.parent[right] = left
        if self.rank[left] == self.rank[right]:
            self.rank[left] += 1


def conversation_fingerprint(record: dict) -> str:
    text = "\n".join(f"{m['role']}:{m['content']}" for m in record["messages"][1:])
    return re.sub(r"\W+", "", text, flags=re.UNICODE).lower()


def simhash(record: dict) -> int:
    text = conversation_fingerprint(record)
    tokens = re.findall(r"[a-z0-9]+|[\u3400-\u9fff]", text.lower())
    shingles = ["".join(tokens[i:i + 5]) for i in range(max(0, len(tokens) - 4))]
    if not shingles:
        shingles = [text]
    if len(shingles) > 128:
        # 等距采样固定上限，避免长会话在纯 Python 中产生数十亿次位运算。
        shingles = [shingles[(i * len(shingles)) // 128] for i in range(128)]
    vector = [0] * 64
    for shingle in shingles:
        value = int.from_bytes(hashlib.blake2b(shingle.encode("utf-8"), digest_size=8).digest(), "big")
        for bit in range(64):
            vector[bit] += 1 if value & (1 << bit) else -1
    result = 0
    for bit, score in enumerate(vector):
        if score >= 0:
            result |= 1 << bit
    return result


def add_near_duplicate_clusters(records: list[dict]) -> int:
    """SimHash 四波段候选 + 汉明距离确认；同一连通簇整体进入同一数据切分。"""
    union = UnionFind(len(records))
    bands = [defaultdict(list) for _ in range(4)]
    signatures = []
    for index, record in enumerate(records):
        signature = simhash(record)
        signatures.append(signature)
        for band in range(4):
            key = (signature >> (band * 16)) & 0xFFFF
            for other in bands[band][key]:
                if (signature ^ signatures[other]).bit_count() <= 6:
                    union.union(index, other)
            bands[band][key].append(index)
    roots = {}
    for index, record in enumerate(records):
        root = union.find(index)
        roots.setdefault(root, f"cluster-{len(roots):07d}")
        record["near_duplicate_cluster"] = roots[root]
    return len(roots)


def assign_splits(records: list[dict], ratios: dict, seed: int) -> None:
    """按来源×语言×任务×长度分层，同时保证会话与近重复簇不跨集。"""
    components = defaultdict(list)
    for index, record in enumerate(records):
        record["length_bucket"] = "short" if sum(len(m["content"]) for m in record["messages"]) < 1200 else "long"
        components[record["near_duplicate_cluster"]].append(index)
    keys = sorted({(r["source"], r["language"], r["task"], r["length_bucket"]) for r in records})
    strata = {key: [r for r in records if (r["source"], r["language"], r["task"], r["length_bucket"]) == key]
              for key in keys}
    targets = {key: {split: len(items) * ratio for split, ratio in ratios.items()}
               for key, items in strata.items()}
    current = {key: {split: 0 for split in ratios} for key in keys}
    global_target = {split: len(records) * ratio for split, ratio in ratios.items()}
    global_current = {split: 0 for split in ratios}
    ordered = sorted(components.items(), key=lambda item: stable_key(item[0], seed))

    for _, indices in ordered:
        counts = Counter((records[i]["source"], records[i]["language"], records[i]["task"],
                          records[i]["length_bucket"]) for i in indices)
        costs = {}
        for split in ratios:
            cost = 0.0
            for key, count in counts.items():
                for name in ratios:
                    target = max(targets[key][name], 1.0)
                    before = (current[key][name] - targets[key][name]) / target
                    after = (current[key][name] + (count if name == split else 0) - targets[key][name]) / target
                    cost += after * after - before * before
            target = max(global_target[split], 1.0)
            cost += 0.01 * (global_current[split] + len(indices) - global_target[split]) / target
            costs[split] = cost
        chosen = min(ratios, key=lambda split: (costs[split], stable_key(split + str(indices[0]), seed)))
        for index in indices:
            records[index]["split"] = chosen
        for key, count in counts.items():
            current[key][chosen] += count
        global_current[chosen] += len(indices)


def write_jsonl(path: Path, records: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in sorted(records, key=lambda item: item["id"]):
            handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    return sha256_file(path)


def distribution(records: list[dict]) -> dict:
    result = {}
    for split in ("train", "validation", "test"):
        subset = [record for record in records if record["split"] == split]
        result[split] = {
            "conversations": len(subset),
            "assistant_turns": sum(sum(m["role"] == "assistant" for m in r["messages"]) for r in subset),
            "by_source": dict(Counter(r["source"] for r in subset)),
            "by_language": dict(Counter(r["language"] for r in subset)),
            "by_task": dict(Counter(r["task"] for r in subset)),
            "by_length": dict(Counter(r["length_bucket"] for r in subset)),
        }
    return result


def check_contamination(records: list[dict]) -> dict:
    split_conversations = defaultdict(set)
    split_clusters = defaultdict(set)
    split_fingerprints = defaultdict(set)
    for record in records:
        split = record["split"]
        split_conversations[split].add(record["conversation_id"])
        split_clusters[split].add(record["near_duplicate_cluster"])
        split_fingerprints[split].add(hashlib.sha256(conversation_fingerprint(record).encode("utf-8")).hexdigest())
    overlaps = {}
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        overlaps[f"{left}:{right}"] = {
            "conversations": len(split_conversations[left] & split_conversations[right]),
            "near_duplicate_clusters": len(split_clusters[left] & split_clusters[right]),
            "exact_fingerprints": len(split_fingerprints[left] & split_fingerprints[right]),
        }
    if any(any(values.values()) for values in overlaps.values()):
        raise AssertionError(f"数据泄漏检查失败: {overlaps}")
    return overlaps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--only", choices=["coig", "oasst1", "empathetic_dialogues"], nargs="*")
    args = parser.parse_args()
    sources = json.loads(SOURCE_FILE.read_text(encoding="utf-8"))
    os.environ.setdefault("HF_HUB_OFFLINE", "0")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "0")
    selected = set(args.only or sources["datasets"].keys())
    records = []
    source_stats = {}
    started = time.time()
    for name in ("coig", "oasst1", "empathetic_dialogues"):
        if name not in selected:
            continue
        print(f"\n=== 准备 {name} ===", flush=True)
        config = sources["datasets"][name]
        if name == "coig":
            current, stats = prepare_coig(config, sources["mirror_transport"])
        elif name == "oasst1":
            current, stats = prepare_oasst(config, sources["mirror_transport"])
        else:
            current, stats = prepare_empathetic(config)
        records.extend(current)
        source_stats[name] = stats
        print(f"{name}: 保留 {len(current)}，原始/排除统计 {stats}", flush=True)

    # 任务定向：剔除答题类样本，通用指令限量保留。
    before_task_filter = len(records)
    records = [record for record in records if record.get("task") not in BLOCKED_TASKS]
    general = [record for record in records if record.get("task") == "general_instruction"]
    general_keep = {record["id"] for record in
                    sorted(general, key=lambda item: stable_key(item["id"]))[:GENERAL_CAP]}
    records = [record for record in records
               if record.get("task") != "general_instruction" or record["id"] in general_keep]
    task_filter_removed = before_task_filter - len(records)
    print(f"任务过滤：移除 {task_filter_removed}，剩余 {len(records)}", flush=True)

    # 全来源精确去重，重复样本只保留排序后的第一个。
    records.sort(key=lambda record: stable_key(record["id"], sources["seed"]))
    unique = []
    seen = set()
    exact_duplicates = 0
    for record in records:
        fingerprint = hashlib.sha256(conversation_fingerprint(record).encode("utf-8")).hexdigest()
        if fingerprint in seen:
            exact_duplicates += 1
            continue
        seen.add(fingerprint)
        unique.append(record)
    records = unique

    # 质量门控：过短或复述用户文本的样本进入训练会教出空泛短答。
    before_gate = len(records)
    gate_rejected = Counter()
    gated = []
    for record in records:
        reason = quality_gate(record)
        if reason:
            gate_rejected[reason] += 1
        else:
            gated.append(record)
    records = gated
    quality_gate_removed = before_gate - len(records)
    print(f"质量门控：移除 {quality_gate_removed} {dict(gate_rejected)}，剩余 {len(records)}", flush=True)

    # 中文陪伴是本项目目标；中文不足时按比例降采样英文，保证中文至少占一半。
    zh_records = [record for record in records if record.get("language") == "zh"]
    en_records = [record for record in records if record.get("language") == "en"]
    before_balance = {"zh": len(zh_records), "en": len(en_records)}
    if zh_records and len(zh_records) < len(en_records):
        en_records = sorted(en_records, key=lambda item: stable_key(item["id"]))[:len(zh_records)]
    records = zh_records + en_records
    language_balance = {"before": before_balance,
                        "after": {"zh": len(zh_records), "en": len(en_records)}}
    print(f"语言平衡：{language_balance}", flush=True)

    cluster_count = add_near_duplicate_clusters(records)
    assign_splits(records, sources["split_ratios"], sources["seed"])
    overlaps = check_contamination(records)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    hashes = {split: write_jsonl(args.output_dir / f"{split}.jsonl",
                                 [r for r in records if r["split"] == split])
              for split in ("train", "validation", "test")}
    source_bytes = SOURCE_FILE.read_bytes()
    manifest = {
        "schema_version": 1,
        "created_at_unix": int(started),
        "elapsed_seconds": round(time.time() - started, 3),
        "sources_file": str(SOURCE_FILE.relative_to(PROJECT_ROOT)),
        "sources_sha256": sha256_bytes(source_bytes),
        "seed": sources["seed"],
        "frozen_test": True,
        "no_private_chats": True,
        "no_synthetic_counselling": True,
        "known_gap": "未纳入许可受限的中文专业心理支持数据；中文共情回复样本不足，不使用合成数据补齐。",
        "companion_tuning": {
            "blocked_tasks": sorted(BLOCKED_TASKS),
            "general_instruction_cap": GENERAL_CAP,
            "task_filter_removed": task_filter_removed,
            "quality_gate_removed": quality_gate_removed,
            "quality_gate_reasons": dict(gate_rejected),
            "min_assistant_chars_zh": 40,
            "min_assistant_words_en": 18,
            "max_echo_ratio": 0.6,
            "language_balance": language_balance,
        },
        "source_stats": source_stats,
        "exact_duplicates_removed": exact_duplicates,
        "near_duplicate_clusters": cluster_count,
        "distribution": distribution(records),
        "contamination_check": overlaps,
        "files": hashes,
    }
    manifest_path = args.output_dir / "manifest.json"
    previous_test_hash = None
    if manifest_path.is_file():
        try:
            previous = json.loads(manifest_path.read_text(encoding="utf-8"))
            if previous.get("sources_sha256") == manifest["sources_sha256"]:
                previous_test_hash = previous.get("files", {}).get("test")
        except Exception:
            pass
    if previous_test_hash and previous_test_hash != hashes["test"]:
        raise AssertionError("冻结测试集发生变化；请使用新的输出目录和版本，而不是覆盖旧测试集")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== 完成 ===")
    print(json.dumps(manifest["distribution"], ensure_ascii=False, indent=2))
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
