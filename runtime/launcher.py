"""Choose a data folder, then start isolated Qwen3 tools."""
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import messagebox, ttk
from tkinter.scrolledtext import ScrolledText

from workspace import Workspace, choose

HERE = Path(__file__).resolve().parent


def command(workspace, tool, size=None):
    workspace.check(tool)
    if tool == "export":
        if not 282 <= size < 151936:
            raise ValueError("目標語彙数を確認してください。")
        output = workspace.exports / f"Qwen3-8B-JA-EN-{size}-8bit-ranked"
        if output.exists():
            raise ValueError(f"保存先が存在します。別の語彙数を指定してください。\n{output}")
        return [sys.executable, "-u", str(HERE / "export_qwen8.py"),
                "--data-dir", str(workspace.root), "--vocab-size", str(size)]
    return [sys.executable, str(HERE / {"chat": "chat_app.py", "merge": "merge_app.py"}[tool])]


class Launcher:
    def __init__(self, root):
        self.root = root
        self.workspace = None
        self.events = Queue()
        self.exporting = False
        root.title("LLM Slimmer  ｜  Qwen3")
        root.minsize(620, 410)
        root.protocol("WM_DELETE_WINDOW", self.close)
        body = ttk.Frame(root, padding=22)
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=1)
        body.rowconfigure(6, weight=1)
        ttk.Label(body, text="データフォルダ", font=("TkDefaultFont", 15, "bold")).grid(row=0, column=0, sticky="w")
        self.pick = ttk.Button(body, text="フォルダを選択…", command=self.select)
        self.pick.grid(row=0, column=1, sticky="e")
        self.path = tk.StringVar(value="models を含むフォルダを選択してください")
        ttk.Entry(body, textvariable=self.path, state="readonly", width=70).grid(
            row=1, columnspan=2, sticky="ew", pady=(10, 6))
        self.info = ttk.Label(body, foreground="#00766c")
        self.info.grid(row=2, columnspan=2, sticky="w")
        tools = ttk.Frame(body)
        tools.grid(row=3, columnspan=2, sticky="ew", pady=14)
        for i, (name, tool) in enumerate([("チャット", "chat"), ("ブロック統合蒸留", "merge")]):
            tools.columnconfigure(i, weight=1)
            ttk.Button(tools, text=name, command=lambda t=tool: self.run(t)).grid(
                row=0, column=i, sticky="ew", padx=3, ipady=5)
        vocab = ttk.LabelFrame(body, text="語彙削減  ｜  順位 CSV を使用", padding=12)
        vocab.grid(row=4, columnspan=2, sticky="ew")
        vocab.columnconfigure(2, weight=1)
        ttk.Label(vocab, text="目標語彙数").grid(row=0, column=0)
        self.size = tk.StringVar(value="60000")
        ttk.Entry(vocab, textvariable=self.size, width=10).grid(row=0, column=1, padx=10)
        self.export = ttk.Button(vocab, text="8bit モデルを書き出す", command=lambda: self.run("export"))
        self.export.grid(row=0, column=2, sticky="e")
        ttk.Label(body, text="保存先は選択したフォルダ内の models/exports と results です。").grid(
            row=5, columnspan=2, sticky="w", pady=(14, 5))
        self.log = ScrolledText(body, state="disabled", width=66, height=7, wrap="word")
        self.log.grid(row=6, columnspan=2, sticky="nsew")
        root.after(100, self.select)
        root.after(150, self.poll)

    def select(self):
        chosen = choose(self.root, self.workspace)
        if chosen:
            self.workspace = chosen
            self.path.set(str(chosen.root))
            self.refresh()

    def refresh(self):
        w = self.workspace
        ranking = "あり" if w.ranking.is_file() else "なし"
        source = "あり" if (w.source() / "config.json").is_file() else "なし"
        training = "あり" if (w.resources / "merge-prompts-v2.jsonl").is_file() else "なし"
        self.info.configure(text=f"保存モデル {len(w.models())} 件　 元モデル {source}　 順位 CSV {ranking}　 8,000問 {training}")

    def run(self, tool):
        if not self.workspace:
            self.select()
            if not self.workspace:
                return
        try:
            if tool == "export" and not self.size.get().strip().isdecimal():
                raise ValueError("目標語彙数には整数を入力してください。")
            args = command(self.workspace, tool, int(self.size.get()) if tool == "export" else None)
            if tool != "export":
                subprocess.Popen(args, env=self.workspace.environment())
                return
            process = subprocess.Popen(args, env=self.workspace.environment(), stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, encoding="utf8", errors="replace")
        except (OSError, ValueError) as exc:
            messagebox.showerror("開始できません", str(exc), parent=self.root)
            return
        self.exporting = True
        self.export.state(["disabled"])
        self.pick.state(["disabled"])
        self.events.put("書き出しを開始しました。\n")
        threading.Thread(target=self.stream, args=(process,), daemon=True).start()

    def stream(self, process):
        with process:
            for line in process.stdout:
                self.events.put(line)
        self.events.put(process.returncode)

    def poll(self):
        try:
            while True:
                item = self.events.get_nowait()
                if isinstance(item, int):
                    self.exporting = False
                    self.export.state(["!disabled"])
                    self.pick.state(["!disabled"])
                    self.refresh()
                    item = "書き出し完了\n" if item == 0 else "書き出しに失敗しました。上のログを確認してください。\n"
                self.log.configure(state="normal")
                self.log.insert("end", item)
                self.log.see("end")
                self.log.configure(state="disabled")
        except Empty:
            self.root.after(150, self.poll)

    def close(self):
        if self.exporting:
            messagebox.showinfo("処理中", "書き出し完了後に閉じてください。", parent=self.root)
        else:
            self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    Launcher(root)
    root.mainloop()
