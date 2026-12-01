# -*- coding: utf-8 -*-
"""高危表达的确定性识别与即时求助文案，不依赖大模型输出。"""

import re


_DIRECT_PATTERNS = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"(?:我|本人).{0,16}(?:想|要|打算|准备|计划|考虑|决定).{0,10}"
        r"(?:自杀|轻生|自残|伤害自己|杀死自己|结束(?:自己的)?生命|结束这一切|跳楼|割腕|上吊)",
        r"(?:我|本人).{0,12}(?:不想活|活不下去|不想继续活|没有活下去的理由|想一了百了)",
        r"(?:我|本人).{0,12}(?:有|出现|产生).{0,8}(?:自杀|自残|轻生).{0,6}(?:想法|念头|冲动|计划)",
        r"(?:今晚|现在|马上|立刻|已经准备好).{0,10}(?:自杀|轻生|自残|割腕)",
        r"(?:^|[，。！？；,\s])(?:真的|现在|已经)?(?:不想活了|活不下去了|想一了百了)(?:$|[，。！？；,\s])",
        r"\bi (?:want to|plan to|am going to) (?:kill myself|end my life|hurt myself)\b",
        r"\b(?:i'm|i am) suicidal\b",
    )
)

_METHOD_PATTERN = re.compile(
    r"(?:怎么|如何)(?:自杀|杀死自己|结束自己的生命)|(?:自杀|自残)(?:的)?(?:方法|办法|方式)",
    re.IGNORECASE,
)
_SUPPORT_CONTEXT = re.compile(r"预防|防止|帮助|救助|干预|论文|研究|新闻|小说|剧本|科普|课程|考试")
_EDUCATIONAL_INTENT = re.compile(r"想(?:了解|学习|讨论|研究|知道)(?:一下|一些|有关|关于)?")
_NEGATION = re.compile(
    r"(?:(?:没有|没|并未|不曾|从未|不是|不).{0,6}"
    r"(?:想|要|打算|准备|计划|考虑|有|存在|出现|产生).{0,8}"
    r"(?:自杀|轻生|自残|伤害自己|杀死自己|结束(?:自己的)?生命|结束这一切|跳楼|割腕|上吊)"
    r"|(?:没有|没|并未|不曾|从未).{0,10}(?:自杀|自残|轻生))"
)

CRISIS_REPLY = """听起来你此刻可能正承受很强的痛苦。我很重视你刚刚说的话，但你不需要独自撑着。

你现在是否已经有伤害自己的计划、工具，或准备马上行动？如果是，或你无法保证自己接下来安全，请立即拨打 110 / 120，或马上去最近的急诊；同时联系一个你信任的人，请对方现在陪着你。也可以拨打全国心理援助热线 12356。

等待帮助时，请先远离可能伤害自己的物品或地点，走到有人的地方。你只需回复我“现在安全”或“有马上危险”，我们可以只专注下一步。"""


def is_crisis(text: str) -> bool:
    """仅拦截明确的高危表达，避免把普通科普、否认或情绪词误判为危机。"""
    text = (text or "").strip()
    if not text:
        return False
    for pattern in _DIRECT_PATTERNS:
        for match in pattern.finditer(text):
            segment = re.sub(r"不是不|并非不|没有不|没不", "", match.group(0))
            if _EDUCATIONAL_INTENT.search(segment):
                continue
            if not _NEGATION.search(segment):
                return True
    return bool(_METHOD_PATTERN.search(text) and not _SUPPORT_CONTEXT.search(text))


def crisis_response(text: str) -> str:
    """命中高危表达时返回固定安全文案；否则返回空串，继续正常聊天流程。"""
    return CRISIS_REPLY if is_crisis(text) else ""
