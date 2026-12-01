# -*- coding: utf-8 -*-
import hashlib
import json
from pathlib import Path

import pytest

from training import prepare_data
from training.chat_template import tokenize_conversation

ROOT = Path(__file__).resolve().parent


def sample(record_id="a", source="coig", language="zh", task="general", text="今天怎么安排学习？"):
    return prepare_data.make_record(
        source, record_id, language, task,
        [{"role": "user", "content": text}, {"role": "assistant", "content": "先确定一个可完成的小目标。"}],
        prepare_data.GENERAL_SYSTEM_ZH if language == "zh" else prepare_data.GENERAL_SYSTEM_EN,
    )


def test_sources_have_fixed_revisions_and_explicit_noncommercial_terms():
    sources = json.loads((ROOT / "training" / "sources.json").read_text(encoding="utf-8"))
    for config in sources["datasets"].values():
        assert config["official_url"].startswith("https://")
        assert len(config["revision"]) == 40
        assert config["license"] in {"Apache-2.0", "CC-BY-NC-4.0"}
        assert config["attribution"]
        assert config["allowed_use"]
    assert sources["datasets"]["empathetic_dialogues"]["license"] == "CC-BY-NC-4.0"
    knowledge = sources["knowledge"]["openstax_psychology_2e"]
    assert knowledge["license"] == "CC-BY-NC-SA-4.0"
    assert "never used" in knowledge["allowed_use"]
    assert len(sources["base_model"]["revision"]) == 40


@pytest.mark.parametrize("text", [
    "我的邮箱是 person@example.com",
    "联系电话 13812345678",
    "身份证 11010519491231002X",
    "住在北京市海淀区幸福路12号3栋2单元501室",
])
def test_privacy_records_are_excluded(text):
    record = sample(text=text)
    assert prepare_data.validate_record(record) == "privacy"
    assert prepare_data.contains_pii(text)


def test_normal_text_is_not_privacy_false_positive():
    record = sample(text="我有3本书，2026年想学会时间管理。")
    assert prepare_data.validate_record(record) is None
    assert not prepare_data.contains_pii(record["messages"][1]["content"])


def test_messages_are_alternating_and_end_with_assistant():
    record = prepare_data.make_record("test", "1", "en", "conversation", [
        {"role": "user", "content": "first"},
        {"role": "user", "content": "same speaker"},
        {"role": "assistant", "content": "answer"},
        {"role": "user", "content": "unanswered trailing turn"},
    ], prepare_data.GENERAL_SYSTEM_EN)
    assert [m["role"] for m in record["messages"]] == ["system", "user", "assistant"]
    assert record["messages"][1]["content"] == "first\nsame speaker"
    assert prepare_data.validate_record(record) is None


def test_conversation_and_near_duplicate_cluster_never_cross_splits():
    records = []
    for index in range(30):
        record = sample(str(index), text=f"今天怎么安排学习？样本{index}")
        record["near_duplicate_cluster"] = f"pair-{index // 2}"
        records.append(record)
    prepare_data.assign_splits(records, {"train": 0.9, "validation": 0.05, "test": 0.05}, 42)
    cluster_splits = {}
    conversation_splits = {}
    for record in records:
        cluster_splits.setdefault(record["near_duplicate_cluster"], set()).add(record["split"])
        conversation_splits.setdefault(record["conversation_id"], set()).add(record["split"])
    assert all(len(splits) == 1 for splits in cluster_splits.values())
    assert all(len(splits) == 1 for splits in conversation_splits.values())
    assert prepare_data.check_contamination(records)["train:test"]["near_duplicate_clusters"] == 0


def test_exact_duplicate_fingerprint_is_stable():
    left, right = sample("1"), sample("2")
    right["messages"][1]["content"] += "  "
    assert hashlib.sha256(prepare_data.conversation_fingerprint(left).encode()).hexdigest() == hashlib.sha256(
        prepare_data.conversation_fingerprint(right).encode()).hexdigest()


def test_jsonl_parser_does_not_split_unicode_line_separator_inside_string(tmp_path):
    path = tmp_path / "unicode.jsonl"
    path.write_text('{"text":"first\u2028second"}\n', encoding="utf-8")
    assert prepare_data.read_json_records(path) == [{"text": "first\u2028second"}]


class CharacterTokenizer:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        text = "".join(f"<{m['role']}>{m['content']}" for m in messages)
        if add_generation_prompt:
            # 模拟 DeepSeek 原生模板：生成提示中的 think 后缀不属于训练全文。
            text += "<assistant><think>\n"
        return text

    def __call__(self, text, add_special_tokens=False, truncation=False, max_length=None):
        ids = [ord(char) % 251 for char in text]
        if truncation and max_length is not None:
            ids = ids[:max_length]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


def test_loss_mask_only_contains_assistant_tokens():
    tokenizer = CharacterTokenizer()
    messages = [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "QUESTION"},
        {"role": "assistant", "content": "ANSWER"},
        {"role": "user", "content": "NEXT"},
        {"role": "assistant", "content": "SECOND"},
    ]
    encoded = tokenize_conversation(tokenizer, messages, max_length=512)
    supervised = "".join(chr(token) for token, label in zip(encoded["input_ids"], encoded["labels"]) if label != -100)
    # 字符 tokenizer 的 id 对 251 取模，本例只含 ASCII，因此可还原被监督文本。
    assert "ANSWER" in supervised
    assert "SECOND" in supervised
    assert "QUESTION" not in supervised
    assert "NEXT" not in supervised
    assert "SYS" not in supervised
    assert len(encoded["assistant_spans"]) == 2
