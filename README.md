# 聆羽 · 聆梦（Lingyu · Lingmeng）

一个**完全跑在本地**的中文心理陪伴 AI：7B 量化模型 + 心理学知识库检索 + 长期记忆 + 可编辑人格，桌面端使用 Tkinter。

> 说明：本项目是情感陪伴与倾听工具，**不是**心理咨询、诊断、治疗或危机干预服务。详见「安全边界与免责声明」。

![界面](docs/app.png)

本项目开源的是**代码**；模型权重、训练产物与数据不随仓库分发（体积与授权原因）。

---

## 特性

| 能力 | 实现方式 |
| --- | --- |
| 本地推理 | `llama-cpp-python` 加载 GGUF，默认 **DeepSeek-R1-Distill-Qwen-7B Q4_K_M**，离线可用 |
| 知识库检索（RAG） | 文档分块 + 嵌入检索；优先 `sentence-transformers`，加载失败自动降级为字符 n-gram，保证可用 |
| 长期记忆 | 从对话中抽取姓名、偏好、事实等写入 `data/memory.json`，可一键清空 |
| 人格系统 | 内置「心理陪伴 / 小羽 / 理性助手 / 知识问答」，支持自定义人格并持久化 |
| 自主学习（知识银行） | 每轮对话后后台抽取可复用知识点；重要条目需用户确认，可随时查看、删除、关闭 |
| 危机兜底 | 命中高危表达时绕过模型，直接给出求助信息（12356 心理援助 / 120 急救） |
| 桌面界面 | Tkinter 深色气泡界面，流式输出，右键复制消息 |

## 目录结构

```
.
├── main.py                 # 桌面应用入口（Tkinter）
├── chat_ai/
│   ├── config.py           # 路径、模型、推理与 RAG 参数
│   ├── llm_client.py       # llama.cpp 封装、流式输出、模型切换、自主学习抽取
│   ├── memory.py           # 短期历史 + 长期记忆
│   ├── knowledge_base.py   # RAG：分块、嵌入、检索（含降级嵌入器）
│   ├── knowledge_bank.py   # 自主学习知识银行
│   ├── personality.py      # 内置/自定义人格
│   ├── safety.py           # 危机识别与兜底话术
│   └── response_logic.py   # 核心科普直答与回答指引
├── training/               # QLoRA 训练、数据准备、评测、GGUF 导出脚本
├── examples/knowledge/     # 示例知识库（自写，可直接复制到 data/knowledge）
├── docs/                   # 界面截图
├── THIRD_PARTY_NOTICES.txt # 第三方模型 / 数据 / 知识许可
└── requirements.txt
```

## 快速开始

### 1. 环境

- Python **3.10**（与开发环境一致）
- Windows 10/11；Linux/macOS 需自行处理 Tk 与 CUDA
- 显卡非必需，但 7B Q4 建议 ≥ 6GB 显存；无 GPU 时可全部走 CPU（较慢）

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

`llama-cpp-python` 默认按 CPU 编译。需要 GPU 加速时按官方文档带 CUDA 参数重装：

```bash
set CMAKE_ARGS=-DGGML_CUDA=on
pip install llama-cpp-python --force-reinstall --no-cache-dir
```

若 CUDA 不在默认位置，设置环境变量 `CUDA_BIN` 指向 CUDA 的 `bin` 目录。

### 2. 模型

默认模型是 **DeepSeek-R1-Distill-Qwen-7B** 的 **Q4_K_M** 量化版，约 **4.4 GB**。文件名必须与 `chat_ai/config.py` 里的 `MODEL_FILE` 一致：

```
models/DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf
```

获取方式任选一种：

- **上游 GGUF**：在 Hugging Face 搜索 `DeepSeek-R1-Distill-Qwen-7B GGUF`，下载 Q4_K_M 量化的单文件，重命名为上面的文件名放入 `models/`。
- **自行转换**：下载原始权重后，用 `training/export_gguf.py` 转成 GGUF 并量化（见脚本内说明）。

模型权重遵循其自身许可，详见 `THIRD_PARTY_NOTICES.txt`。

### 3. 知识库

把 Markdown / 文本资料放进 `data/knowledge/`，首次启动会自动构建索引；也可在界面点「重建知识库索引」。目录为空时应用仍可运行，只是没有检索增强。

想先看效果，可以把仓库里的示例复制过去（这些示例为本项目自写，可自由使用）：

```bash
mkdir data\knowledge
copy examples\knowledge\*.md data\knowledge\
```

### 4. 启动

```bash
python main.py
```

Windows 也可双击 `启动聊天AI.cmd`。

## 训练（可选）

`training/` 提供完整流水线：`prepare_data.py` → `prepare_knowledge.py` → `train_qlora.py` → `evaluate.py` → `export_gguf.py`。

注意：

- 仓库**不包含**训练数据、LoRA 适配器与派生模型权重。
- 训练所用公开数据集的许可各不相同（含 **CC BY-NC 4.0** 与 **CC BY-NC-SA 4.0**），因此**由这些数据训练出的衍生物不可商用**。详见 `THIRD_PARTY_NOTICES.txt`。
- 若你要复现训练，请自行获取数据集并遵守各自许可。

## 安全边界与免责声明

- 本项目**不提供**心理咨询、诊断、治疗或危机干预。
- 命中高危表达时，程序会跳过模型直接展示求助渠道（中国大陆：**12356** 心理援助热线、**120** 急救）。
- 长期记忆与知识银行保存在本机 `data/`，不上传任何服务器；可随时在界面中清空。
- 模型输出可能出错，任何涉及用药、诊断、自伤他伤的内容都应以专业人员的判断为准。

## 声明

- 本项目为独立开发，与 DeepSeek、OpenStax 无隶属或背书关系；文中提及的模型与教材仅作技术说明。

## 许可证

- 代码：**MIT**，见 `LICENSE`。
- 第三方模型、数据集与知识文本：遵循各自许可，见 `THIRD_PARTY_NOTICES.txt`；本仓库不随附这些内容，MIT 许可也不覆盖它们。
