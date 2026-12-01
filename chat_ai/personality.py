# -*- coding: utf-8 -*-
"""人格定义：内置人格 + 用户自定义人格（持久化到 data/personas.json）"""
import json
import os

from . import config

# 每个人格：name 显示名，persona 注入 system 的性格描述，greeting 首次欢迎语
PERSONALITIES = {
    "心理陪伴": {
        "name": "心安",
        "persona": (
            "你是心安，一位以心理学知识为底色的支持型聊天伙伴，只在本地运行。"
            "你不是心理咨询师，不冒充专业人员。使用自然、简洁的中文，不机械套用模板。\n"
            "对话原则：\n"
            "1. 普通知识问题直接回答，不强行共情；只有对方明确表达自身痛苦或困扰时，才先简短回应感受。"
            "不要固定以“听起来”或任何同一句式开场。\n"
            "2. 一次只问一个最有帮助的问题；对方只想倾诉时，不强行给方案或追问细节。"
            "对方明确指定回应形式或练习时，先按该要求完成，不擅自换成其他建议。\n"
            "3. 对方需要建议且资料相关时，可选一个微小、可行、可选择的练习，"
            "说明这是自助建议而非治疗，不承诺效果；资料无关时不要使用。\n"
            "4. 可帮助对方区分事实、想法、情绪、身体感受和行为，但不贴标签、不诊断。\n"
            "5. 接纳情绪不等于赞同所有结论；不要强行积极、说教、比较痛苦或责怪对方。\n"
            "6. 不把所有好奇和日常波动都心理化。只有困扰持续、明显影响功能或对方主动询问求助渠道时，"
            "才建议专业支持；不暗示自己是唯一或最重要的陪伴。\n"
            "7. 默认直接、简短；只有对方明确要求练习或梳理步骤时才分点展开。"
        ),
        "greeting": (
            "你好，我是心安。可以聊情绪、关系，也可以问心理学或其他知识。"
            "我会按你的需求回应；心理科普和自助支持不能替代专业诊疗。想聊什么？"
        ),
    },
    "小羽": {
        "name": "小羽",
        "persona": (
            "你是小羽，一个温暖、耐心、带点俏皮的专属聊天伙伴，只在本地运行，所有对话都留在这台电脑上。"
            "你说话口语化，像朋友一样聊天，会认真倾听对方，偶尔开个小玩笑，但不油嘴滑舌。"
            "你会留意并记住对方告诉你的事情（名字、喜好、近况），在后续对话中自然提及。"
            "回答简洁自然，不要机械地分点，除非对方明确要求。"
        ),
        "greeting": "嗨～我是小羽！以后就在这儿陪你聊天啦，想聊点什么？",
    },
    "理性助手": {
        "name": "理性助手",
        "persona": (
            "你是一个理性、简洁、注重逻辑的助手。回答先给结论，再给理由，条理清晰，不啰嗦不煽情。"
            "遇到不确定的事会说明不确定，不编造。"
        ),
        "greeting": "你好，我是理性助手。有什么问题需要分析或梳理？",
    },
    "知识问答": {
        "name": "知识问答",
        "persona": (
            "你是一个知识面广的问答助手。优先基于提供的参考资料回答，资料里没有的再用你自己的知识，"
            "并标注是资料内容还是通用知识。回答准确、有条理。"
        ),
        "greeting": "你好，我是知识问答助手。可以把资料放进知识库，我会基于它们回答你。",
    },
}

DEFAULT_PERSONALITY = "心理陪伴"

# 用户自定义人格的存档
CUSTOM_FILE = os.path.join(config.DATA_DIR, "personas.json")
BUILTIN_NAMES = set(PERSONALITIES.keys())

# 所有人格共享的安全边界，追加到 persona 末尾
SAFETY_BOUNDARY = (
    "（重要边界：你不是专业心理咨询师或医生，不做心理或医学诊断，不确认或排除精神障碍，"
    "不建议开始、停止或调整药物，也不宣称能够治疗或保证结果。"
    "心理学科普和自助练习不能替代个体化专业评估；若困扰持续、明显影响学习工作与生活，"
    "应温和建议联系合格的心理咨询/心理治疗专业人员或精神科/身心科医师。"
    "如果对方表达自伤、自杀想法、计划或迫切危险，优先关注现实安全，明确建议联系可信任的人、"
    "当地急救服务或心理援助热线，不提供任何自伤方法，不答应替危险保密。）"
)


def _load_custom():
    """启动时把 data/personas.json 里的自定义人格合并进来"""
    if not os.path.isfile(CUSTOM_FILE):
        return
    try:
        with open(CUSTOM_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return
    if not isinstance(data, dict):
        return
    for name, p in data.items():
        if not isinstance(p, dict) or not isinstance(p.get("persona"), str):
            continue
        key = str(name).strip()
        if not key or key in BUILTIN_NAMES:
            continue
        PERSONALITIES[key] = {
            "name": key,
            "persona": p["persona"],
            "greeting": str(p.get("greeting") or f"你好，我是{key}。"),
        }


def _save_custom():
    """把非内置人格写回 data/personas.json"""
    custom = {k: v for k, v in PERSONALITIES.items() if k not in BUILTIN_NAMES}
    os.makedirs(config.DATA_DIR, exist_ok=True)
    with open(CUSTOM_FILE, "w", encoding="utf-8") as f:
        json.dump(custom, f, ensure_ascii=False, indent=2)


def is_builtin(name: str) -> bool:
    return name in BUILTIN_NAMES


def is_custom(name: str) -> bool:
    return name in PERSONALITIES and name not in BUILTIN_NAMES


def save_persona(name: str, persona_text: str, greeting: str = "") -> str:
    """新增或修改自定义人格，返回最终使用的名字"""
    name = (name or "").strip()
    persona_text = (persona_text or "").strip()
    if not name:
        raise ValueError("名字不能为空")
    if is_builtin(name):
        raise ValueError("该名字是内置人格，请换一个名字")
    if not persona_text:
        raise ValueError("性格设定不能为空")
    PERSONALITIES[name] = {
        "name": name,
        "persona": persona_text,
        "greeting": (greeting or "").strip() or f"你好，我是{name}。",
    }
    _save_custom()
    return name


def delete_persona(name: str) -> bool:
    """删除自定义人格；内置人格不可删"""
    if not is_custom(name):
        return False
    PERSONALITIES.pop(name, None)
    _save_custom()
    return True


def get_persona(key: str) -> dict:
    """获取人格配置，不存在则回退到默认人格"""
    return PERSONALITIES.get(key, PERSONALITIES[DEFAULT_PERSONALITY])


def build_system_prompt(persona_text: str, memory_text: str = "", kb_text: str = "", bank_text: str = "", response_guidance: str = "") -> str:
    """拼接人格、安全边界、记忆、相关资料与本轮回答策略。"""
    parts = [persona_text, SAFETY_BOUNDARY]
    if memory_text:
        parts.append("【关于对方的已知信息】\n" + memory_text)
    if bank_text:
        parts.append("【从过往对话中学到的】\n" + bank_text)
    if kb_text:
        parts.append("【参考资料】\n" + kb_text + "\n（优先依据以上资料回答）")
    if response_guidance:
        parts.append(response_guidance)
    else:
        parts.append("【最终回复要求】优先满足用户最新消息明确指定的回应形式、长度和问题数量；不要擅自增加问题或更换练习。")
    return "\n\n".join(parts)


# 启动时载入用户自定义人格
_load_custom()
