# -*- coding: utf-8 -*-
"""心安 · 心理陪伴 AI —— 深色气泡界面。运行：python main.py"""
import os
import json
import queue
import re
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk, messagebox

# 确保以项目根目录为工作目录，保证相对路径正确
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from chat_ai import config, llm_client, memory, knowledge_base, knowledge_bank, safety, response_logic  # noqa: E402
from chat_ai.personality import (  # noqa: E402
    PERSONALITIES,
    DEFAULT_PERSONALITY,
    get_persona,
    build_system_prompt,
    save_persona,
    delete_persona,
    is_builtin,
    is_custom,
)

# ---------- 主题 ----------
FONT = "微软雅黑"
BG = "#15171c"          # 窗口/聊天区背景
PANEL = "#1e2027"       # 状态栏、输入框底色
BOT_BUBBLE = "#262a33"  # 助手气泡
USER_BUBBLE = "#3b6ef5"  # 用户气泡
FG = "#e8eaed"
MUTED = "#8b909a"
BUTTON_BG = "#242833"
BUTTON_HOVER = "#2f3442"

# 寒暄/极短输入不做检索，避免无关记忆被注入后答非所问
_GREETING_RE = re.compile(
    r"^(?:你好|您好|hi|hello|哈喽|嗨|在吗|在不在|早上好|中午好|下午好|晚上好|晚安|"
    r"谢谢|多谢|好的|嗯嗯|ok)[\s!！。.~～呀啊呢哦啦]*$",
    re.IGNORECASE,
)


class ChatApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("心安 · 心理陪伴 AI")
        self.root.geometry("860x680")
        self.root.minsize(600, 460)
        self.root.configure(bg=BG)

        self.queue = queue.Queue()
        self.memory = memory.MemoryManager()
        self.kb = knowledge_base.KnowledgeBase()
        # 知识银行复用知识库的嵌入器（同一进程只加载一次 sentence-transformers）
        self.bank = knowledge_bank.KnowledgeBank(embedder_getter=self.kb._ensure_embedder)
        self.settings = self._load_settings()
        self.current_personality = DEFAULT_PERSONALITY
        self.available_models = config.available_models()
        available_ids = {model["id"] for model in self.available_models}
        self.current_model_id = self.settings.get("model_id", config.DEFAULT_MODEL_ID)
        if self.current_model_id not in available_ids:
            self.current_model_id = config.DEFAULT_MODEL_ID
        self.model_ready = False
        self.model_switching = False
        self.busy = False
        self.assistant_writing = False

        # 自主学习确认队列（重要条目需要你确认）
        self._confirm_queue = []
        self._confirm_showing = False
        self.bank_win = None

        # 气泡相关状态
        self.bubble_labels = []
        self.current_bubble = None
        self.current_text = ""

        self._setup_style()
        self._build_ui()
        self._poll()  # 启动主线程轮询，处理后台线程回传

        # 后台加载模型（约 15 秒）
        self._set_status("正在加载模型（首次约 15 秒）…")
        threading.Thread(target=self._load_model, daemon=True).start()
        # 后台加载知识库索引
        threading.Thread(target=self._load_kb, daemon=True).start()

    # ---------- 样式 ----------
    def _setup_style(self):
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure(
            "Dark.TCombobox",
            fieldbackground=BUTTON_BG,
            background=BUTTON_BG,
            foreground=FG,
            arrowcolor=FG,
            bordercolor=BUTTON_BG,
            lightcolor=BUTTON_BG,
            darkcolor=BUTTON_BG,
            padding=(6, 4),
        )
        style.map(
            "Dark.TCombobox",
            fieldbackground=[("readonly", BUTTON_BG)],
            foreground=[("readonly", FG)],
            selectbackground=[("readonly", BUTTON_BG)],
            selectforeground=[("readonly", FG)],
        )
        # 下拉列表（Tk Listbox）配色
        self.root.option_add("*TCombobox*Listbox.background", BOT_BUBBLE)
        self.root.option_add("*TCombobox*Listbox.foreground", FG)
        self.root.option_add("*TCombobox*Listbox.selectBackground", USER_BUBBLE)
        self.root.option_add("*TCombobox*Listbox.selectForeground", "#ffffff")
        self.root.option_add("*TCombobox*Listbox.font", (FONT, 10))

    def _button(self, parent, text, command, accent=False, **kw):
        bg = USER_BUBBLE if accent else BUTTON_BG
        hover = "#4d7cf7" if accent else BUTTON_HOVER
        btn = tk.Button(
            parent,
            text=text,
            command=command,
            bg=bg,
            fg="#ffffff",
            activebackground=hover,
            activeforeground="#ffffff",
            disabledforeground="#5d6470",
            relief=tk.FLAT,
            bd=0,
            highlightthickness=0,
            cursor="hand2",
            font=(FONT, 10),
            padx=13,
            pady=6,
            **kw,
        )

        def on_enter(_e):
            if str(btn["state"]) != "disabled":
                btn.config(bg=hover)

        def on_leave(_e):
            if str(btn["state"]) != "disabled":
                btn.config(bg=bg)

        btn.bind("<Enter>", on_enter)
        btn.bind("<Leave>", on_leave)
        return btn

    # ---------- UI 构建 ----------
    def _build_ui(self):
        # 顶部：标题 + 人格选择
        header = tk.Frame(self.root, bg=BG, padx=18, pady=12)
        header.pack(fill=tk.X)
        tk.Label(
            header, text="心安 · 心理陪伴 AI", bg=BG, fg="#ffffff", font=(FONT, 13, "bold")
        ).pack(side=tk.LEFT)
        tk.Label(
            header, text="· 本地模型 · 心理学知识增强", bg=BG, fg=MUTED, font=(FONT, 9)
        ).pack(side=tk.LEFT, padx=(8, 0), pady=(3, 0))

        right = tk.Frame(header, bg=BG)
        right.pack(side=tk.RIGHT)
        tk.Label(right, text="模型", bg=BG, fg=MUTED, font=(FONT, 9)).pack(
            side=tk.LEFT, padx=(0, 6)
        )
        self.model_label_to_id = {}
        for model in self.available_models:
            label = model["name"]
            if label in self.model_label_to_id:
                label = f"{label} [{model['id'][:12]}]"
            self.model_label_to_id[label] = model["id"]
        self.model_box = ttk.Combobox(
            right, values=list(self.model_label_to_id), state="disabled", width=20,
            font=(FONT, 9), style="Dark.TCombobox",
        )
        current_model = config.get_model_info(self.current_model_id)
        current_label = next(label for label, model_id in self.model_label_to_id.items()
                             if model_id == current_model["id"])
        self.model_box.set(current_label)
        self.model_box.pack(side=tk.LEFT, padx=(0, 12))
        self.model_box.bind("<<ComboboxSelected>>", self._on_model_change)
        tk.Label(right, text="人格", bg=BG, fg=MUTED, font=(FONT, 9)).pack(
            side=tk.LEFT, padx=(0, 6)
        )
        self.persona_box = ttk.Combobox(
            right,
            values=list(PERSONALITIES.keys()),
            state="readonly",
            width=12,
            font=(FONT, 10),
            style="Dark.TCombobox",
        )
        self.persona_box.set(self.current_personality)
        self.persona_box.pack(side=tk.LEFT)
        self.persona_box.bind("<<ComboboxSelected>>", self._on_persona_change)

        # 工具栏
        bar = tk.Frame(self.root, bg=BG, padx=18)
        bar.pack(fill=tk.X, pady=(0, 10))
        self._button(bar, "编辑人格", self._on_edit_persona).pack(side=tk.LEFT, padx=(0, 6))
        self._button(bar, "重建知识库索引", self._on_rebuild_kb).pack(
            side=tk.LEFT, padx=(0, 6)
        )
        self._button(bar, "清空对话", self._on_clear_chat).pack(side=tk.LEFT, padx=(0, 6))
        self._button(bar, "清空长期记忆", self._on_clear_memory).pack(side=tk.LEFT, padx=(0, 6))
        self._button(bar, "我学到了什么", self._open_bank_manager).pack(side=tk.LEFT)

        # 聊天区（Canvas + 内嵌 Frame，实现左右气泡）
        mid = tk.Frame(self.root, bg=BG, padx=18)
        mid.pack(fill=tk.BOTH, expand=True)
        wrap = tk.Frame(mid, bg=BG)
        wrap.pack(fill=tk.BOTH, expand=True)

        self.canvas = tk.Canvas(wrap, bg=BG, highlightthickness=0, bd=0)
        self.scrollbar = tk.Scrollbar(
            wrap,
            orient=tk.VERTICAL,
            command=self.canvas.yview,
            bg=PANEL,
            troughcolor=BG,
            activebackground="#3a3f4a",
            bd=0,
            highlightthickness=0,
            width=10,
        )
        self.scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.canvas.configure(yscrollcommand=self.scrollbar.set)

        self.chat_frame = tk.Frame(self.canvas, bg=BG)
        self.chat_window = self.canvas.create_window(
            (0, 0), window=self.chat_frame, anchor="nw"
        )
        self.chat_frame.bind("<Configure>", self._on_frame_configure)
        self.canvas.bind("<Configure>", self._on_canvas_configure)
        self.canvas.bind_all("<MouseWheel>", self._on_mousewheel)

        # 底部输入
        bot = tk.Frame(self.root, bg=BG, padx=18, pady=10)
        bot.pack(fill=tk.X, side=tk.BOTTOM)
        self.entry = tk.Entry(
            bot,
            bg=PANEL,
            fg=FG,
            insertbackground=FG,
            relief=tk.FLAT,
            highlightthickness=1,
            highlightbackground="#2f333d",
            highlightcolor=USER_BUBBLE,
            font=(FONT, 11),
        )
        self.entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=8)
        self.entry.bind("<Return>", lambda e: self.on_send())
        self.send_btn = self._button(bot, "发送", self.on_send, accent=True, state=tk.DISABLED)
        self.send_btn.pack(side=tk.RIGHT, padx=(10, 0), fill=tk.Y)

        # 状态栏
        self.status = tk.Label(
            self.root,
            text="就绪",
            bg=PANEL,
            fg=MUTED,
            anchor=tk.W,
            padx=18,
            pady=5,
            font=(FONT, 9),
        )
        self.status.pack(fill=tk.X, side=tk.BOTTOM)

    # ---------- 滚动与尺寸 ----------
    def _on_frame_configure(self, _event=None):
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _on_canvas_configure(self, event):
        self.canvas.itemconfig(self.chat_window, width=event.width)
        wl = self._wrap_len()
        for lbl in self.bubble_labels:
            try:
                lbl.config(wraplength=wl)
            except tk.TclError:
                pass

    def _wrap_len(self) -> int:
        width = self.canvas.winfo_width() if self.canvas.winfo_width() > 1 else 720
        return max(220, int(width * 0.68))

    def _on_mousewheel(self, event):
        if event.widget.winfo_toplevel() is not self.root:
            return
        self.canvas.yview_scroll(int(-event.delta / 120), "units")

    def _scroll_bottom(self, force=False):
        try:
            near_bottom = self.canvas.yview()[1] >= 0.97
        except tk.TclError:
            near_bottom = True
        if force or near_bottom:
            self.canvas.update_idletasks()
            self.canvas.yview_moveto(1.0)

    # ---------- 消息气泡 ----------
    def _add_message(self, role: str, text: str) -> tk.Label:
        is_user = role == "user"
        row = tk.Frame(self.chat_frame, bg=BG)
        row.pack(fill=tk.X, pady=(12, 0), padx=4)
        name = "你" if is_user else get_persona(self.current_personality)["name"]
        tk.Label(
            row,
            text=f"{name} · {time.strftime('%H:%M')}",
            bg=BG,
            fg=MUTED,
            font=(FONT, 8),
        ).pack(anchor=tk.E if is_user else tk.W, padx=6)
        bubble = tk.Label(
            row,
            text=text,
            bg=USER_BUBBLE if is_user else BOT_BUBBLE,
            fg="#ffffff" if is_user else FG,
            justify=tk.LEFT,
            anchor=tk.W,
            font=(FONT, 11),
            padx=14,
            pady=10,
            wraplength=self._wrap_len(),
        )
        bubble.pack(anchor=tk.E if is_user else tk.W, pady=(3, 0))
        self.bubble_labels.append(bubble)
        self._bind_copy_menu(bubble)
        self._scroll_bottom()
        return bubble

    def _add_note(self, text: str):
        lbl = tk.Label(
            self.chat_frame,
            text=text,
            bg=BG,
            fg=MUTED,
            font=(FONT, 9),
            wraplength=self._wrap_len(),
            justify=tk.CENTER,
        )
        lbl.pack(pady=(14, 0))
        self.bubble_labels.append(lbl)
        self._scroll_bottom()

    def _bind_copy_menu(self, widget):
        menu = tk.Menu(
            self.root,
            tearoff=0,
            bg=BOT_BUBBLE,
            fg=FG,
            activebackground=USER_BUBBLE,
            activeforeground="#ffffff",
            bd=0,
            font=(FONT, 9),
        )
        menu.add_command(
            label="复制这条消息",
            command=lambda: self._copy_text(widget.cget("text")),
        )
        widget.bind("<Button-3>", lambda e: menu.tk_popup(e.x_root, e.y_root))

    def _copy_text(self, text):
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        self._set_status("已复制到剪贴板")

    # ---------- 后台初始化 ----------
    def _load_model(self):
        try:
            llm_client.get_llm(model_id=self.current_model_id)
            self.queue.put({"type": "model_ready", "model_id": llm_client.current_model_id()})
        except Exception as e:
            self.queue.put({"type": "error", "text": f"模型加载失败：{e}"})

    def _on_model_change(self, _event=None):
        selected = self.model_label_to_id.get(self.model_box.get())
        if not selected or selected == self.current_model_id:
            return
        if self.busy or self.model_switching:
            self._set_model_box(self.current_model_id)
            self._set_status("回答生成中，完成后才能切换模型")
            return
        self.model_switching = True
        self.model_ready = False
        self.send_btn.config(state=tk.DISABLED)
        self.model_box.config(state=tk.DISABLED)
        self._set_status("正在切换模型；失败时会恢复原模型…")
        threading.Thread(target=self._switch_model, args=(selected,), daemon=True).start()

    def _switch_model(self, model_id: str):
        try:
            active = llm_client.switch_model(model_id)
            self.queue.put({"type": "model_switched", "model_id": active})
        except llm_client.ModelSwitchError as e:
            self.queue.put({"type": "model_switch_failed", "text": str(e),
                            "model_id": e.rollback_model_id})
        except Exception as e:
            self.queue.put({"type": "model_switch_failed", "text": str(e),
                            "model_id": llm_client.current_model_id()})

    def _set_model_box(self, model_id: str):
        for label, registered_id in self.model_label_to_id.items():
            if registered_id == model_id:
                self.model_box.set(label)
                return
        if self.model_label_to_id:
            self.model_box.set(next(iter(self.model_label_to_id)))

    def _finish_model_switch(self):
        self.model_switching = False
        self.model_box.config(state="readonly")
        if self.model_ready:
            self.send_btn.config(state=tk.NORMAL)

    def _load_kb(self):
        try:
            if os.path.isfile(config.KB_INDEX_FILE):
                n = self.kb.load_index()
            else:
                self.queue.put({"type": "status", "text": "首次启动，正在构建心理学知识索引…"})
                n = self.kb.build_index()
            self.queue.put({"type": "kb_ready", "n": n, "embedder": self.kb.embedder_name()})
        except Exception as e:
            self.queue.put({"type": "status", "text": f"知识库加载失败：{e}"})

    # ---------- 主线程轮询 ----------
    def _poll(self):
        pending = []
        try:
            while True:
                item = self.queue.get_nowait()
                t = item.get("type")
                if t == "delta":
                    pending.append(item["text"])
                    continue
                if pending:
                    self._append_assistant("".join(pending))
                    pending = []
                if t == "model_ready":
                    self.model_ready = True
                    self.current_model_id = item.get("model_id") or config.DEFAULT_MODEL_ID
                    self._set_model_box(self.current_model_id)
                    self.model_box.config(state="readonly")
                    self.send_btn.config(state=tk.NORMAL)
                    persona = get_persona(self.current_personality)
                    model_name = config.get_model_info(self.current_model_id)["name"]
                    self._add_note(f"模型已就绪：{model_name} · 当前人格：{persona['name']}")
                    self._append_assistant(persona["greeting"])
                    self._finish_assistant()
                    self._set_status("就绪，开始聊天吧")
                elif t == "model_switched":
                    self.current_model_id = item["model_id"]
                    self.settings["model_id"] = self.current_model_id
                    self._save_settings()
                    self.model_ready = True
                    self._set_model_box(self.current_model_id)
                    self._finish_model_switch()
                    model_name = config.get_model_info(self.current_model_id)["name"]
                    self._add_note(f"已切换模型：{model_name}。实验模型不会自动成为默认模型。")
                    self._set_status("模型切换完成")
                elif t == "model_switch_failed":
                    self.model_ready = bool(item.get("model_id"))
                    if item.get("model_id"):
                        self.current_model_id = item["model_id"]
                    self._set_model_box(self.current_model_id)
                    self._finish_model_switch()
                    self._add_note(f"[模型切换失败] {item['text']}")
                    self._set_status("已恢复原模型" if self.model_ready else "模型不可用，请重启恢复默认 7B")
                elif t == "kb_ready":
                    self._set_status(
                        f"知识库就绪：{item['n']} 个文本块 · 嵌入器：{item['embedder']}"
                    )
                elif t == "status":
                    self._set_status(item["text"])
                elif t == "note":
                    self._add_note(item["text"])
                elif t == "confirm_learn":
                    self._enqueue_confirm(item["item"])
                elif t == "done":
                    self._finish_assistant()
                    self.busy = False
                    self.send_btn.config(state=tk.NORMAL)
                    self._set_status("就绪")
                elif t == "error":
                    self._add_note(f"[错误] {item['text']}")
                    self.busy = False
                    if self.model_ready:
                        self.send_btn.config(state=tk.NORMAL)
                    self._set_status("出错了")
        except queue.Empty:
            pass
        if pending:
            self._append_assistant("".join(pending))
        self.root.after(30, self._poll)

    # ---------- 发送与生成 ----------
    def on_send(self):
        if self.busy:
            return
        text = self.entry.get().strip()
        if not text:
            return

        # 高危表达最优先；审核过的宽泛科普可在模型加载期间直接回答。
        crisis_reply = safety.crisis_response(text)
        curated_reply = response_logic.curated_answer(text) if self.current_personality == "心理陪伴" else ""
        immediate_reply = crisis_reply or curated_reply
        if not self.model_ready and not immediate_reply:
            return
        self.entry.delete(0, tk.END)
        self._add_message("user", text)
        if immediate_reply:
            self.memory.add_user(text)
            self.memory.add_assistant(immediate_reply)
            self._add_message("assistant", immediate_reply)
            if crisis_reply:
                self._set_status("已提供即时求助信息 · AI 不能替代专业危机干预")
            else:
                self._set_status("核心科普 · 可继续追问具体情况")
            return

        self.busy = True
        self.assistant_writing = False
        self.send_btn.config(state=tk.DISABLED)
        self._set_status("思考中…")
        threading.Thread(target=self._generate, args=(text,), daemon=True).start()

    def _generate(self, text: str):
        self.memory.add_user(text)
        persona = get_persona(self.current_personality)
        query = text.strip()
        use_retrieval = len(query) >= 3 and not _GREETING_RE.match(query)
        kb_text = self.kb.search(query) if use_retrieval and self.kb.is_ready() else ""
        bank_text = (self.bank.search(query)
                     if use_retrieval and self.settings.get("learning_enabled", True) else "")
        guidance = response_logic.response_guidance(text) if self.current_personality == "心理陪伴" else ""
        system = build_system_prompt(
            persona["persona"], self.memory.to_text(), kb_text, bank_text, guidance
        )
        # 短期历史不含当前这条 user（chat 内部会追加）
        history = self.memory.get_history()[:-1]

        def cb(delta):
            self.queue.put({"type": "delta", "text": delta})

        try:
            full = llm_client.chat(system, history, text, cb)
        except Exception as e:
            self.queue.put({"type": "error", "text": str(e)})
            return
        if not full.strip():
            # 思考内容占满了输出上限，没有正式回答
            self.queue.put({
                "type": "note",
                "text": "这次只产出了思考过程，没有正式回答（输出被截断），换个简短问法再试试。",
            })
            self.queue.put({"type": "done"})
            return
        self.memory.add_assistant(full)
        self.queue.put({"type": "done"})
        # 后台自主学习：抽取用户画像 + 知识银行 + 纠错（失败不影响对话）
        threading.Thread(target=self._learn, args=(text, full, history), daemon=True).start()

    def _learn(self, user_msg: str, assistant_msg: str, history: list):
        """对话结束后的自主学习：后台运行，任何异常都吞掉，绝不影响主对话"""
        if not self.settings.get("learning_enabled", True):
            return
        try:
            result = llm_client.extract_learning(user_msg, assistant_msg, history)
        except Exception:
            return
        if result is None:
            self.queue.put({"type": "status", "text": "GPU 温度较高，本轮跳过自主学习"})
            return
        # 1) 用户画像写回长期记忆
        try:
            self.memory.apply_extraction(result.get("memory") or {}, user_msg, assistant_msg)
        except Exception:
            pass
        # 2) 知识银行：自动保存的入库，需要确认的进队列
        try:
            saved, to_confirm = self.bank.apply_learning(result, user_msg, assistant_msg)
        except Exception:
            saved, to_confirm = 0, []
        if saved:
            self.queue.put({"type": "status", "text": f"已自主学习 {saved} 条新知识"})
        for item in to_confirm:
            self.queue.put({"type": "confirm_learn", "item": item})

    def _append_assistant(self, text: str):
        if not self.assistant_writing:
            self.current_text = ""
            self.current_bubble = self._add_message("assistant", "")
            self.assistant_writing = True
            if self.busy:
                self._set_status("回答中…")
        self.current_text += text
        self.current_bubble.config(text=self.current_text)
        self._scroll_bottom()

    def _finish_assistant(self):
        if not self.assistant_writing:
            return
        if not self.current_text.strip() and self.current_bubble is not None:
            # 没有实际输出就把空气泡删掉
            try:
                self.bubble_labels.remove(self.current_bubble)
            except ValueError:
                pass
            self.current_bubble.master.destroy()
        self.assistant_writing = False
        self.current_bubble = None
        self.current_text = ""

    # ---------- 控件事件 ----------
    def _refresh_persona_box(self):
        self.persona_box.config(values=list(PERSONALITIES.keys()))

    def _on_persona_change(self, _event=None):
        new = self.persona_box.get()
        if self.busy:
            self.persona_box.set(self.current_personality)
            self._set_status("正在生成，请稍后再切换人格")
            return
        self._switch_persona(new)

    def _switch_persona(self, new: str, force: bool = False):
        if new == self.current_personality and not force:
            return
        if new not in PERSONALITIES:
            new = DEFAULT_PERSONALITY
        self.current_personality = new
        self.memory.clear_short_term()
        self.assistant_writing = False
        self.current_bubble = None
        self.current_text = ""
        self._add_note(f"已切换人格：{new}，对话已清空")
        persona = get_persona(new)
        self._append_assistant(persona["greeting"])
        self._finish_assistant()
        self.persona_box.set(new)

    def _on_edit_persona(self):
        if self.busy:
            self._set_status("正在生成，请稍后再编辑人格")
            return
        cur = get_persona(self.current_personality)

        dlg = tk.Toplevel(self.root)
        dlg.title("编辑人格")
        dlg.geometry("560x600")
        dlg.minsize(460, 500)
        dlg.configure(bg=BG)
        dlg.transient(self.root)
        dlg.grab_set()

        frm = tk.Frame(dlg, bg=BG, padx=16, pady=14)
        frm.pack(fill=tk.BOTH, expand=True)

        tk.Label(
            frm, text="名字（对话里显示的名字）", bg=BG, fg=MUTED, font=(FONT, 9)
        ).pack(anchor=tk.W)
        name_var = tk.StringVar(value=cur["name"])
        name_entry = tk.Entry(
            frm,
            textvariable=name_var,
            bg=PANEL,
            fg=FG,
            insertbackground=FG,
            relief=tk.FLAT,
            highlightthickness=1,
            highlightbackground="#2f333d",
            highlightcolor=USER_BUBBLE,
            font=(FONT, 10),
        )
        name_entry.pack(fill=tk.X, ipady=6, pady=(3, 12))

        tk.Label(
            frm, text="性格设定（它是谁、怎么说话、有什么习惯和边界）", bg=BG, fg=MUTED, font=(FONT, 9)
        ).pack(anchor=tk.W)
        prompt_text = tk.Text(
            frm,
            height=12,
            wrap=tk.WORD,
            bg=PANEL,
            fg=FG,
            insertbackground=FG,
            relief=tk.FLAT,
            highlightthickness=1,
            highlightbackground="#2f333d",
            highlightcolor=USER_BUBBLE,
            font=(FONT, 10),
            padx=8,
            pady=8,
        )
        prompt_text.pack(fill=tk.BOTH, expand=True, pady=(3, 12))
        prompt_text.insert("1.0", cur["persona"])

        tk.Label(frm, text="开场白（留空则自动生成一句）", bg=BG, fg=MUTED, font=(FONT, 9)).pack(
            anchor=tk.W
        )
        greet_var = tk.StringVar(value=cur["greeting"])
        greet_entry = tk.Entry(
            frm,
            textvariable=greet_var,
            bg=PANEL,
            fg=FG,
            insertbackground=FG,
            relief=tk.FLAT,
            highlightthickness=1,
            highlightbackground="#2f333d",
            highlightcolor=USER_BUBBLE,
            font=(FONT, 10),
        )
        greet_entry.pack(fill=tk.X, ipady=6, pady=(3, 10))

        tk.Label(
            frm,
            text=(
                "示例：你是阿泽，我的学长，说话直接、爱用比喻，会督促我学习。\n"
                "内置人格（心理陪伴/小羽/理性助手/知识问答）不可修改；想改就换个新名字。\n"
                "保存后存放在 data/personas.json，下次启动自动出现。"
            ),
            bg=BG,
            fg="#6f7480",
            font=(FONT, 9),
            justify=tk.LEFT,
        ).pack(anchor=tk.W, pady=(0, 12))

        btns = tk.Frame(frm, bg=BG)
        btns.pack(fill=tk.X)

        def do_save():
            try:
                saved = save_persona(
                    name_var.get(), prompt_text.get("1.0", tk.END), greet_var.get()
                )
            except ValueError as e:
                messagebox.showwarning("无法保存", str(e), parent=dlg)
                return
            self._refresh_persona_box()
            self._switch_persona(saved, force=True)
            dlg.destroy()

        def do_delete():
            name = name_var.get().strip()
            if is_builtin(name):
                messagebox.showinfo("提示", "内置人格不能删除。", parent=dlg)
                return
            if not is_custom(name):
                messagebox.showinfo("提示", "这个人格还没保存过，无需删除。", parent=dlg)
                return
            if not messagebox.askyesno("确认", f"确定删除人格「{name}」吗？", parent=dlg):
                return
            delete_persona(name)
            self._refresh_persona_box()
            if self.current_personality not in PERSONALITIES:
                self._switch_persona(DEFAULT_PERSONALITY, force=True)
            else:
                self.persona_box.set(self.current_personality)
            dlg.destroy()

        self._button(btns, "保存并使用", do_save, accent=True).pack(side=tk.RIGHT, padx=(8, 0))
        self._button(btns, "取消", dlg.destroy).pack(side=tk.RIGHT)
        self._button(btns, "删除此人格", do_delete).pack(side=tk.LEFT)

        dlg.wait_window()

    def _on_rebuild_kb(self):
        if self.busy:
            return
        self._set_status("正在重建知识库索引…")
        threading.Thread(target=self._rebuild_kb_worker, daemon=True).start()

    def _rebuild_kb_worker(self):
        def progress(done, total):
            self.queue.put({"type": "status", "text": f"索引中 {done}/{total} 文件…"})

        try:
            n = self.kb.build_index(progress_cb=progress)
            self.queue.put({"type": "kb_ready", "n": n, "embedder": self.kb.embedder_name()})
        except Exception as e:
            self.queue.put({"type": "error", "text": f"重建索引失败：{e}"})

    def _on_clear_chat(self):
        if self.busy:
            self._set_status("正在生成，请稍后再清空")
            return
        self.memory.clear_short_term()
        for child in self.chat_frame.winfo_children():
            child.destroy()
        self.bubble_labels.clear()
        self.assistant_writing = False
        self.current_bubble = None
        self.current_text = ""
        self._add_note("对话已清空")
        persona = get_persona(self.current_personality)
        self._append_assistant(persona["greeting"])
        self._finish_assistant()

    def _on_clear_memory(self):
        if messagebox.askyesno("确认", "确定清空长期记忆（名字/喜好/事实）吗？"):
            self.memory.clear_long_term()
            self._set_status("长期记忆已清空")

    # ---------- 设置持久化 ----------
    def _load_settings(self) -> dict:
        try:
            with open(config.SETTINGS_FILE, "r", encoding="utf-8") as f:
                s = json.load(f)
            if isinstance(s, dict):
                s.setdefault("learning_enabled", config.LEARNING_ENABLED_DEFAULT)
                s.setdefault("model_id", config.DEFAULT_MODEL_ID)
                return s
        except Exception:
            pass
        return {"learning_enabled": config.LEARNING_ENABLED_DEFAULT,
                "model_id": config.DEFAULT_MODEL_ID}

    def _save_settings(self):
        try:
            with open(config.SETTINGS_FILE, "w", encoding="utf-8") as f:
                json.dump(self.settings, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    # ---------- 自主学习：确认弹窗 ----------
    def _enqueue_confirm(self, item: dict):
        self._confirm_queue.append(item)
        self._process_next_confirm()

    def _process_next_confirm(self):
        if self._confirm_showing or not self._confirm_queue:
            return
        self._confirm_showing = True
        item = self._confirm_queue.pop(0)
        dlg = tk.Toplevel(self.root)
        dlg.title("它想学点新东西")
        dlg.geometry("460x240")
        dlg.minsize(380, 200)
        dlg.configure(bg=BG)
        dlg.transient(self.root)
        dlg.grab_set()

        tk.Label(dlg, text="从刚才的对话里，它提取到这条知识，要记住吗？",
                 bg=BG, fg=MUTED, font=(FONT, 9)).pack(anchor=tk.W, padx=16, pady=(14, 6))
        tk.Label(dlg, text=f"类别：{knowledge_bank.CATEGORY_LABEL.get(item.get('category'), '知识')}",
                 bg=BG, fg=USER_BUBBLE, font=(FONT, 9)).pack(anchor=tk.W, padx=16)
        body = tk.Label(dlg, text=item.get("content", ""), bg=BOT_BUBBLE, fg=FG,
                        font=(FONT, 11), wraplength=420, justify=tk.LEFT, padx=12, pady=12)
        body.pack(fill=tk.X, padx=16, pady=10)

        def close():
            self._confirm_showing = False
            try:
                dlg.destroy()
            except tk.TclError:
                pass
            self.root.after(100, self._process_next_confirm)

        def do_save():
            try:
                self.bank.add_confirmed(item)
                self._refresh_bank_win()
                self._set_status("已保存这条知识")
            except Exception:
                pass
            close()

        btns = tk.Frame(dlg, bg=BG)
        btns.pack(fill=tk.X, padx=16, pady=(0, 14))
        self._button(btns, "记住它", do_save, accent=True).pack(side=tk.RIGHT, padx=(8, 0))
        self._button(btns, "忽略", close).pack(side=tk.RIGHT)
        dlg.protocol("WM_DELETE_WINDOW", close)

    # ---------- 自主学习：管理窗口 ----------
    def _open_bank_manager(self):
        if self.bank_win is not None:
            try:
                self.bank_win.lift()
                self.bank_win.focus_force()
                return
            except tk.TclError:
                self.bank_win = None

        win = tk.Toplevel(self.root)
        win.title("我学到了什么")
        win.geometry("620x520")
        win.minsize(480, 380)
        win.configure(bg=BG)
        win.transient(self.root)
        self.bank_win = win

        top = tk.Frame(win, bg=BG, padx=14, pady=10)
        top.pack(fill=tk.X)
        self.learn_var = tk.BooleanVar(value=self.settings.get("learning_enabled", True))

        def toggle():
            self.settings["learning_enabled"] = self.learn_var.get()
            self._save_settings()
            self._set_status("自主学习已" + ("开启" if self.learn_var.get() else "关闭"))

        tk.Checkbutton(top, text="自主学习：开启后每轮对话会自动提炼新知识",
                       variable=self.learn_var, command=toggle,
                       bg=BG, fg=FG, selectcolor=BOT_BUBBLE, activebackground=BG,
                       activeforeground=FG, font=(FONT, 10), anchor=tk.W).pack(fill=tk.X)

        # 列表
        cols = ("类别", "内容", "时间")
        tree = ttk.Treeview(win, columns=cols, show="headings", height=16)
        tree.heading("类别", text="类别")
        tree.heading("内容", text="内容")
        tree.heading("时间", text="学到时间")
        tree.column("类别", width=70, anchor=tk.CENTER)
        tree.column("内容", width=400, anchor=tk.W)
        tree.column("时间", width=110, anchor=tk.CENTER)
        tree.pack(fill=tk.BOTH, expand=True, padx=14, pady=(4, 8))
        self.bank_tree = tree

        btns = tk.Frame(win, bg=BG, padx=14, pady=(0, 12))
        btns.pack(fill=tk.X)
        self._button(btns, "删除选中", self._delete_bank_item).pack(side=tk.LEFT, padx=(0, 6))
        self._button(btns, "清空全部", self._clear_bank).pack(side=tk.LEFT)
        tk.Label(win, text="数据存于 data/knowledge_bank.json，可随时删除，模型本身不会被改动。",
                 bg=BG, fg="#6f7480", font=(FONT, 8)).pack(anchor=tk.W, padx=14, pady=(0, 10))

        win.protocol("WM_DELETE_WINDOW", self._close_bank_win)
        self._refresh_bank_win()

    def _close_bank_win(self):
        if self.bank_win is not None:
            try:
                self.bank_win.destroy()
            except tk.TclError:
                pass
            self.bank_win = None

    def _refresh_bank_win(self):
        if self.bank_win is None or self.bank_tree is None:
            return
        try:
            self.bank_tree.delete(*self.bank_tree.get_children())
        except tk.TclError:
            return
        for it in self.bank.all():
            cat = knowledge_bank.CATEGORY_LABEL.get(it.get("category"), "知识")
            if it.get("superseded"):
                cat = cat + "(已过期)"
            t = time.strftime("%m-%d %H:%M", time.localtime(it.get("ts", 0)))
            content = it.get("content", "")
            self.bank_tree.insert("", tk.END, iid=it.get("id"),
                                  values=(cat, content, t))

    def _delete_bank_item(self):
        if self.bank_tree is None:
            return
        for iid in self.bank_tree.selection():
            self.bank.delete(iid)
        self._refresh_bank_win()
        self._set_status("已删除选中的知识")

    def _clear_bank(self):
        if messagebox.askyesno("确认", "确定清空所有学到的知识吗？此操作不可撤销。",
                               parent=self.bank_win or self.root):
            self.bank.clear()
            self._refresh_bank_win()
            self._set_status("知识银行已清空")

    def _set_status(self, text):
        self.status.config(text=text)


def main():
    root = tk.Tk()
    ChatApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
