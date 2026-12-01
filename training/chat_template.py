# -*- coding: utf-8 -*-
"""使用基座原生 chat template，并把训练损失限制在 assistant 回复 token。"""
from __future__ import annotations


def tokenize_conversation(tokenizer, messages: list[dict], max_length: int = 512) -> dict:
    full_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    encoded = tokenizer(full_text, add_special_tokens=False, truncation=True, max_length=max_length)
    input_ids = list(encoded["input_ids"])
    attention_mask = list(encoded.get("attention_mask", [1] * len(input_ids)))
    labels = [-100] * len(input_ids)
    spans = []
    for index, message in enumerate(messages):
        if message.get("role") != "assistant":
            continue
        prefix_text = tokenizer.apply_chat_template(
            messages[:index], tokenize=False, add_generation_prompt=True
        )
        through_text = tokenizer.apply_chat_template(
            messages[:index + 1], tokenize=False, add_generation_prompt=False
        )
        prefix_ids = tokenizer(prefix_text, add_special_tokens=False)["input_ids"]
        through_ids = tokenizer(through_text, add_special_tokens=False)["input_ids"]
        # DeepSeek 的 generation prompt 会附加 "<think>\n"，它不在训练全文中。
        # 两段 token 序列的最长公共前缀恰好结束于 Assistant 标头，不能直接用 prefix 长度。
        start = 0
        shared = min(len(prefix_ids), len(through_ids))
        while start < shared and prefix_ids[start] == through_ids[start]:
            start += 1
        start = min(start, len(input_ids))
        end = min(len(through_ids), len(input_ids))
        if end > start:
            labels[start:end] = input_ids[start:end]
            spans.append((start, end))
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "assistant_spans": spans,
    }
