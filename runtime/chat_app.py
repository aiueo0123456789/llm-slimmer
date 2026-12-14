"""Desktop chat for exported local Qwen3 models."""

from multiprocessing import get_context
from pathlib import Path
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText

if __name__ == "__main__":
    from workspace import select_before_import
    window = tk.Tk()
    if "--model" not in sys.argv:
        select_before_import(window, "chat")

from app_layout import EXPORTS_DIR


def worker(pipe, folder):
    from qwen8_chat import Chat
    try:
        chat = Chat(folder)
        pipe.send(("ready", f"{chat.backend}   ·   {len(chat.tokenizer):,} 語彙"))
        while True:
            messages, thinking = pipe.recv()
            try:
                for chunk in chat.reply(messages, thinking=thinking):
                    pipe.send(("text", chunk))
                pipe.send(("done", ""))
            except Exception as error:
                pipe.send(("error", str(error)))
    except EOFError:
        pass
    except Exception as error:
        pipe.send(("failed", str(error) or type(error).__name__))
    finally:
        pipe.close()


class ChatWindow:
    def __init__(self, root):
        self.root = root
        self.process = None
        self.folder = EXPORTS_DIR
        self.history = []
        self.thinking = tk.BooleanVar(value=False)
        self.status = tk.StringVar()
        self.title = tk.StringVar(value="Qwen3 Chat")
        root.title("Qwen3 Chat")
        root.geometry("820x660")
        root.minsize(540, 440)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(1, weight=1)
        font = "Yu Gothic UI" if sys.platform == "win32" else "Hiragino Sans"
        head = ttk.Frame(root, padding=(20, 16))
        head.grid(sticky="ew")
        head.columnconfigure(0, weight=1)
        ttk.Label(head, textvariable=self.title, font=(font, 14, "bold"), width=14).grid(
            row=0, column=0, sticky="ew")
        ttk.Button(head, text="モデルを選択", command=self.choose).grid(row=0, column=1, padx=6)
        self.clear_button = ttk.Button(head, text="新しい会話", command=self.clear)
        self.clear_button.grid(row=0, column=2)
        self.log = ScrolledText(root, wrap="char", padx=24, pady=18, relief="flat", borderwidth=0,
                                bg="#ffffff", fg="#182536", font=(font, 14), spacing2=5, state="disabled")
        self.log.grid(row=1, column=0, sticky="nsew")
        self.log.tag_configure("user", foreground="#516179", font=(font, 12, "bold"), spacing3=4)
        self.log.tag_configure("model", foreground="#00766c", font=(font, 12, "bold"), spacing3=4)
        self.log.tag_configure("notice", foreground="#64748b", font=(font, 13))
        bottom = ttk.Frame(root, padding=(18, 12))
        bottom.grid(row=2, column=0, sticky="ew")
        bottom.columnconfigure(0, weight=1)
        self.entry = tk.Text(bottom, height=4, width=20, wrap="char", undo=True, padx=10, pady=8,
                             font=(font, 14), relief="flat", bg="#ffffff", fg="#182536",
                             insertbackground="#182536", highlightthickness=1, highlightcolor="#00766c")
        self.entry.grid(row=0, column=0, columnspan=2, sticky="ew")
        self.entry.bind("<Control-Return>", self.send)
        if sys.platform == "darwin":
            self.entry.bind("<Command-Return>", self.send)
        self.button = ttk.Button(bottom, text="送信", command=self.send)
        self.button.grid(row=0, column=2, padx=(12, 0))
        ttk.Label(bottom, textvariable=self.status).grid(row=1, column=0, sticky="w", pady=(8, 0))
        self.thinking_toggle = ttk.Checkbutton(bottom, text="思考モード", variable=self.thinking)
        self.thinking_toggle.grid(row=1, column=1, sticky="e", pady=(8, 0))
        shortcut = "⌘" if sys.platform == "darwin" else "Ctrl"
        ttk.Label(bottom, text=shortcut + " + Enter").grid(row=1, column=2, pady=(8, 0))
        self.enabled(False)
        root.after(70, self.poll)

    def enabled(self, value):
        state = "normal" if value else "disabled"
        self.clear_button.configure(state=state)
        self.button.configure(state=state)
        self.thinking_toggle.configure(state=state)

    def append(self, text, style=None):
        self.log.configure(state="normal")
        self.log.insert("end", text, style or ())
        self.log.configure(state="disabled")
        self.log.see("end")

    def clear(self):
        self.history.clear()
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")
        self.entry.delete("1.0", "end")
        self.entry.focus_set()

    def choose(self):
        while True:
            path = filedialog.askdirectory(parent=self.root, title="Qwen3 のモデルフォルダを選択",
                                           initialdir=self.folder.parent if self.process else self.folder,
                                           mustexist=True)
            if not path:
                if self.process is None:
                    self.close()
                return
            folder = Path(path)
            if all((folder / name).is_file() for name in ("config.json", "tokenizer.json")) and any(
                    folder.glob("model*.safetensors")):
                self.open(folder)
                return
            messagebox.showerror("モデルを確認してください", "config.json、tokenizer.json、重みが入ったフォルダを選んでください。")

    def open(self, folder):
        self.stop()
        self.clear()
        self.folder = folder
        self.title.set(folder.name)
        self.status.set("モデルを読み込んでいます…")
        self.enabled(False)
        ctx = get_context("spawn")
        self.pipe, child = ctx.Pipe()
        self.process = ctx.Process(target=worker, args=(child, folder), daemon=True)
        self.process.start()
        child.close()

    def send(self, event=None):
        text = self.entry.get("1.0", "end").strip()
        if not text or self.button.instate(["disabled"]):
            return "break"
        thinking = self.thinking.get()
        self.enabled(False)
        self.status.set("思考中…" if thinking else "回答を生成しています…")
        self.entry.delete("1.0", "end")
        self.append("あなた\n", "user")
        self.append(text + "\n\n")
        self.append("Qwen3  ·  思考モード\n" if thinking else "Qwen3\n", "model")
        self.answer = ""
        self.history.append({"role": "user", "content": text})
        try:
            self.pipe.send((self.history[-31:], thinking))
        except OSError as error:
            self.failed(str(error))
        return "break"

    def failed(self, detail):
        self.stop()
        self.enabled(False)
        self.status.set("モデルを選び直してください")
        messagebox.showerror("モデルを利用できません", detail, parent=self.root)

    def poll(self):
        try:
            while self.process and self.pipe.poll():
                kind, value = self.pipe.recv()
                if kind == "ready":
                    self.info = value
                    self.status.set(value)
                    self.enabled(True)
                    self.entry.focus_set()
                elif kind == "text":
                    if not self.answer:
                        self.status.set("回答を生成しています…")
                    self.answer += value
                    self.append(value)
                elif kind == "failed":
                    self.failed(value)
                else:
                    if kind == "done":
                        self.history.append({"role": "assistant", "content": self.answer})
                    else:
                        self.history.pop()
                        self.append(value, "notice")
                    self.append("\n\n")
                    self.status.set(self.info)
                    self.enabled(True)
        except (EOFError, OSError):
            self.failed("推論プロセスが終了しました。メモリの空きとモデルのファイルを確認してください。")
        self.root.after(50, self.poll)

    def stop(self):
        if self.process:
            self.pipe.close()
            self.process.terminate()
            self.process.join(timeout=2)
            if self.process.is_alive():
                self.process.kill()
                self.process.join()
            self.process = None

    def close(self):
        self.stop()
        self.root.destroy()


if __name__ == "__main__":
    app = ChatWindow(window)
    if len(sys.argv) == 3 and sys.argv[1] == "--model":
        window.after(100, app.open, Path(sys.argv[2]))
    else:
        window.after(100, app.choose)
    window.mainloop()
