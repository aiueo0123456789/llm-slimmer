"""Local Tk frontend for offline block distillation and paired validation."""
from datetime import datetime
import json
import os
from pathlib import Path
from queue import Empty, Queue
import re
import shutil
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText

if __name__ == "__main__":
    from workspace import select_before_import
    window = tk.Tk()
    select_before_import(window, "merge")

from merge_blocks import (ANSWER_LIMIT, AUGMENT_DEFAULTS, EXPORTS_DIR, GIB, JOBS, PROMPTS,
                          SOURCE, STAGES, create_job, read, read_job)
from merge_validation import REPORT
from english_questions import QUESTIONS
from app_layout import WORKSPACE

HERE = Path(__file__).resolve().parent
STEPS = {"prepare": "教師データを一括作成", "baseline": "検証用の元モデル回答を保存",
         "train": "先頭層だけをFP16で学習", "export": "8bitで別モデルに保存",
         "compare": "検証用の統合モデル回答を生成・比較"}
DEFAULT_LIMIT = "0"
NEW_PRESET = dict(AUGMENT_DEFAULTS, target=16000)


def preview_plan(options, events):
    # Keep tokenizer and torch imports out of the long-lived GUI process.
    try:
        result = subprocess.run([sys.executable, "-u", str(HERE/"merge_blocks.py"), "--preview"],
                                input=json.dumps(options), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf8", errors="replace",
                                env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        events.put(("preview", (result.returncode, result.stdout.strip())))
    except Exception as err:
        events.put(("preview", (1, str(err))))


def run_steps(job, events, stages):
    try:
        with (job / "progress.log").open("a", encoding="utf8") as log:
            for stage in stages:
                if (job / "stop").exists():
                    events.put(("end", "中断"))
                    return
                events.put(("stage", stage))
                with subprocess.Popen([sys.executable, "-u", str(HERE/"merge_blocks.py"), "--job",
                                       job.name, "--stage", stage], stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, text=True, encoding="utf8", errors="replace",
                                      env={**os.environ, "PYTHONIOENCODING": "utf-8"}) as process:
                    for line in process.stdout:
                        log.write(line)
                        log.flush()
                        events.put(("log", line.rstrip()))
                    status = process.wait()
                if status:
                    events.put(("end", "中断" if status == 20 else "失敗"))
                    return
        events.put(("end", "完了"))
    except Exception as err:
        events.put(("log", str(err)))
        events.put(("end", "失敗"))


class MergeWindow:
    def __init__(self, root):
        self.root = root
        root.title(f"Qwen3 Block Merge  ｜  {WORKSPACE.root}")
        root.geometry("990x748")
        root.minsize(760, 650)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.events = Queue()
        self.running = self.closing = False
        self.editors = []
        font = "Yu Gothic UI" if sys.platform == "win32" else "Hiragino Sans"
        self.vars = {k: tk.StringVar(value=v) for k, v in dict(
            model=str(SOURCE if SOURCE.is_dir() else next(iter(WORKSPACE.models()), SOURCE)),
            data=str(QUESTIONS if QUESTIONS.is_file() else PROMPTS), first="1", last="2", epochs="1",
            batch="4", lr="1e-5", length="256", limit=DEFAULT_LIMIT, device="auto", name="",
            **NEW_PRESET).items()}
        self.status = tk.StringVar(value="準備完了")
        self.hint = tk.StringVar()
        self.result = tk.StringVar()
        panel = ttk.Frame(root, padding=(24, 16))
        panel.pack(fill="both", expand=True)
        panel.columnconfigure(0, weight=1)
        panel.rowconfigure(9, weight=1)
        header = ttk.Frame(panel)
        header.grid(row=0, column=0, sticky="ew")
        ttk.Label(header, text="Qwen3　統合蒸留", font=(font, 19, "bold")).pack(side="left")
        for text, fn in (("実験を開く", self.load), ("新規", self.new), ("1万件で新規", self.expanded),
                         ("英語8,000問で新規", self.english)):
            self.button(header, text, fn).pack(side="right", padx=3)
        ttk.Label(panel, text=f"回答比較は同じ最大{ANSWER_LIMIT}問。元モデルの回答を学習前に保存し、統合後の回答と並べます。").grid(
            row=1, column=0, sticky="w", pady=(2, 10))
        input_box = ttk.LabelFrame(panel, text="入力と保存先", padding=(12, 8))
        input_box.grid(row=2, column=0, sticky="ew")
        input_box.columnconfigure(1, weight=1)
        for i, (label, key) in enumerate((("元の8bitモデル", "model"), ("学習用 JSONL", "data"), ("保存名", "name"))):
            ttk.Label(input_box, text=label).grid(row=i, column=0, sticky="w", pady=3)
            self.entry(input_box, key, 48).grid(row=i, column=1, padx=8, sticky="ew")
            self.button(input_box, "自動" if key=="name" else "選択", lambda k=key:self.choose(k)).grid(row=i, column=2)
        ttk.Label(input_box, text="モデル本体は models/exports/、実験フォルダ（設定・中間データ・検証結果）は results/block-merge/").grid(
            row=3, column=1, columnspan=2, padx=8, sticky="w")
        region = ttk.LabelFrame(panel, text="統合範囲 ｜ 0始まり・終了層を含む", padding=(12, 8))
        region.grid(row=3, column=0, sticky="ew", pady=8)
        for label, key in (("開始", "first"), ("終了", "last")):
            ttk.Label(region, text=label).pack(side="left")
            self.entry(region, key, 4).pack(side="left", padx=(5, 12))
        for first in (1, 16):
            self.button(region, f"{first} 〜 {first+1}", lambda i=first:self.select_pair(i)).pack(side="left", padx=2)
        ttk.Label(region, textvariable=self.hint, foreground="#087168").pack(side="right")
        settings = ttk.LabelFrame(panel, text="学習設定 ｜ 検証用の質問を分けてから、訓練用の入力だけを増やします", padding=(12, 8))
        settings.grid(row=4, column=0, sticky="ew")
        for i, (label,key) in enumerate((("元件数上限 (0=全件)","limit"), ("最大長 (トークン)","length"), ("バッチ (件)","batch"),
                                         ("エポック (周回数)","epochs"), ("学習率","lr"), ("デバイス","device"))):
            settings.columnconfigure(i, weight=1)
            ttk.Label(settings, text=label).grid(row=0, column=i, sticky="w")
            if key=="device":
                widget = ttk.Combobox(settings, textvariable=self.vars[key], values=("auto","mps","cuda","cpu"),
                                      width=7, state="readonly")
                self.editors.append(widget)
            else:
                widget = self.entry(settings, key, 8)
            widget.grid(row=1, column=i, padx=(0, 8), sticky="ew")
        augment = ttk.Frame(settings)
        augment.grid(row=2, column=0, columnspan=6, sticky="ew", pady=(8,0))
        for label, key in (("訓練目標 (0=拡張なし)", "target"), ("ノイズ強度 (%)", "noise_pct"),
                           ("追加分のランダム率 (%)", "random_pct")):
            ttk.Label(augment, text=label).pack(side="left")
            self.entry(augment, key, 7).pack(side="left", padx=(5,16))
        control = ttk.Frame(panel)
        control.grid(row=5, column=0, sticky="ew", pady=(12, 6))
        self.button(control, "学習量を確認", self.preview).pack(side="left", padx=(0,5))
        self.start_btn = self.button(control, "統合蒸留を開始・再開", self.start)
        self.start_btn.pack(side="left")
        self.stop_btn = ttk.Button(control, text="保存して中断", command=self.stop, state="disabled")
        self.stop_btn.pack(side="left", padx=5)
        self.chat = ttk.Button(control, text="保存モデルと対話", command=self.open_chat, state="disabled")
        self.chat.pack(side="right")
        self.files = ttk.Button(control, text="実験フォルダ", command=self.open_folder, state="disabled")
        self.files.pack(side="right", padx=4)
        self.compare = ttk.Button(control, text="回答比較を作成", command=self.compare_answers, state="disabled")
        self.compare.pack(side="right")
        ttk.Label(panel, textvariable=self.status, font=(font, 12, "bold")).grid(row=6, column=0, sticky="w")
        self.bar = ttk.Progressbar(panel, maximum=100)
        self.bar.grid(row=7, column=0, sticky="ew", pady=5)
        ttk.Label(panel, textvariable=self.result, foreground="#087168").grid(row=8, column=0, sticky="w")
        self.log = ScrolledText(panel, height=6, font=(font, 11), wrap="char", relief="flat", padx=10, pady=6,
                                bg="#132a3a", fg="#e8f3fc", state="disabled")
        self.log.grid(row=9, column=0, sticky="nsew", pady=(5,0))
        for k in ("first", "last", "model", "name"):
            self.vars[k].trace_add("write", self.update_hint)
        self.new()
        recent = max(JOBS.glob("*/exported.json"), key=lambda p:p.stat().st_mtime, default=None)
        if recent:
            self.open_experiment(recent.parent)
        root.after(100, self.poll)

    def button(self, parent, label, action):
        btn = ttk.Button(parent, text=label, command=action)
        self.editors.append(btn)
        return btn

    def entry(self, parent, key, width):
        widget = ttk.Entry(parent, textvariable=self.vars[key], width=width)
        self.editors.append(widget)
        return widget

    def select_pair(self, first):
        self.vars["first"].set(str(first))
        self.vars["last"].set(str(first+1))
        self.new()

    def expanded(self):
        self.preset(PROMPTS, AUGMENT_DEFAULTS)

    def english(self):
        self.preset(QUESTIONS, NEW_PRESET)

    def preset(self, path, options):
        self.vars["data"].set(str(path))
        self.vars["limit"].set(DEFAULT_LIMIT)
        for key, value in options.items():
            self.vars[key].set(str(value))
        self.new()

    def new(self):
        self.vars["name"].set("Qwen3-merge-{}-{}-{}".format(
            self.vars["first"].get(), self.vars["last"].get(), datetime.now().strftime("%Y%m%d-%H%M%S")))
        self.status.set("準備完了")
        self.bar["value"] = 0
        descriptions = {QUESTIONS: "英語8,000問・21種類。訓練用7,600問、検証40問、予備360問。「学習量を確認」で設定後の内訳を表示します。",
                        PROMPTS: "旧版1,600問。追加分はノイズ付き入力とランダム入力です。「学習量を確認」で内訳を表示します。"}
        self.result.set(descriptions.get(Path(self.vars["data"].get()),
                        "JSONLには instruction と source が必要です。answer があれば回答部分も使います。"))

    def choose(self, key):
        if key == "name":
            self.new()
            return
        if key == "model":
            value = filedialog.askdirectory(initialdir=EXPORTS_DIR, mustexist=True)
        else:
            value = filedialog.askopenfilename(initialdir=Path(self.vars[key].get()).parent, filetypes=[("JSONL","*.jsonl")])
        if value:
            self.vars[key].set(value)
            self.new()

    def update_hint(self, *_):
        if self.running:
            return
        v = {k: x.get() for k,x in self.vars.items()}
        try:
            cfg = read(Path(v["model"])/"config.json")
            n = cfg["num_hidden_layers"]
            a, b = int(v["first"]), int(v["last"])
            if not 0 <= a < b < n:
                raise ValueError
            self.hint.set(f"{n} → {n-b+a} 層　｜　空き {shutil.disk_usage(EXPORTS_DIR).free/GIB:.1f} GiB")
        except (OSError, ValueError, KeyError):
            self.hint.set("モデル・範囲を確認")
        name = v["name"]
        valid = name and Path(name).name == name and not name.startswith(".")
        report = valid and (JOBS/name/REPORT).is_file()
        exported = valid and (JOBS/name/"exported.json").is_file()
        available = valid and (EXPORTS_DIR/name/"merge_info.json").is_file()
        self.compare.configure(text="回答比較を開く" if report else "回答比較を作成",
                               state="normal" if report or exported and (available or (JOBS/name/"student.safetensors").is_file()) else "disabled")
        self.files.configure(state="normal" if valid and (JOBS/name/"job.json").exists() else "disabled")
        self.chat.configure(state="normal" if available else "disabled")
        self.start_btn.configure(state="disabled" if valid and (EXPORTS_DIR/name).exists() else "normal")

    def load(self):
        path = filedialog.askdirectory(initialdir=JOBS, title="実験フォルダを選択", mustexist=True)
        if not path:
            return
        self.open_experiment(Path(path))

    def open_experiment(self, path):
        try:
            job = Path(path).resolve()
            if job.parent != JOBS.resolve():
                raise ValueError(f"{JOBS} 内の実験を選んでください。")
            cfg = read_job(job)
            for key, value in self.vars.items():
                if key in AUGMENT_DEFAULTS:
                    value.set(str(cfg.get(key, 0 if key=="target" else AUGMENT_DEFAULTS[key])))
                else:
                    value.set(job.name if key=="name" else str(cfg[key]))
            if (job/REPORT).exists():
                self.status.set("検証完了　｜　「回答比較を開く」で表示")
            elif (job/"exported.json").exists():
                self.status.set("「回答比較を作成」で再学習せずに比較できます" if (EXPORTS_DIR/job.name).exists()
                                else "モデル本体なし　｜　回答比較では一時的に8bitモデルを再構成します")
            else:
                self.status.set("再開できます")
            self.bar["value"] = 100 if (job/"exported.json").exists() else 0
            self.metrics(job)
        except Exception as err:
            messagebox.showerror("実験を開けません", str(err))

    def metrics(self, job):
        parts = []
        if (job / "ready.json").exists():
            ready = read(job / "ready.json")
            nval = len(ready["validation"])
            parts.append(f"訓練 {len(ready['train'])}件 ・ 内部検証 {nval}件 ・ 回答比較 各{min(nval, ANSWER_LIMIT)}問")
        if (job / "trained.json").exists():
            log = read(job / "trained.json")["log"]
            parts.append("検証MSE  {:.6g} → {:.6g}".format(log[0]["validation_mse"],log[-1]["validation_mse"]))
        if (job / "exported.json").exists():
            parts.append("8bit  {:.6g}".format(read(job / "exported.json")["validation_mse"]))
        self.result.set("　｜　".join(parts))

    def options(self):
        options = {k:v.get() for k,v in self.vars.items() if k != "name"}
        for k in ("first","last","limit","length","epochs","batch","target"):
            options[k] = int(options[k])
        for key in ("lr","noise_pct","random_pct"):
            options[key] = float(options[key])
        return options

    def preview(self):
        try:
            options = self.options()
        except ValueError as err:
            messagebox.showerror("設定を確認してください", str(err))
            return
        for widget in self.editors + [self.chat, self.compare]:
            widget.state(["disabled"])
        self.status.set("学習量を計算中…")
        threading.Thread(target=preview_plan, args=(options,self.events), daemon=True).start()

    def start(self):
        try:
            name = self.vars["name"].get()
            self.job = create_job(self.options(), name)
        except Exception as err:
            messagebox.showerror("設定を確認してください", str(err))
            return
        self.launch(STAGES)

    def compare_answers(self):
        self.job = JOBS / self.vars["name"].get()
        if (self.job / REPORT).exists():
            self.open_path(self.job / REPORT)
        else:
            self.launch(("baseline", "compare"))

    def launch(self, stages):
        try:
            (self.job/"stop").unlink(missing_ok=True)
        except OSError as err:
            messagebox.showerror("実験を開始できません", str(err))
            return
        self.stages = stages
        self.running = True
        for widget in self.editors + [self.chat, self.compare]:
            widget.state(["disabled"])
        self.files.state(["!disabled"])
        self.stop_btn.state(["!disabled"])
        self.append(f"実験  {self.job.name}")
        threading.Thread(target=run_steps, args=(self.job,self.events,stages), daemon=True).start()

    def append(self, line):
        self.log.configure(state="normal")
        self.log.insert("end", line + "\n")
        if int(self.log.index("end").split(".")[0]) > 600:
            self.log.delete("1.0", "101.0")
        self.log.see("end")
        self.log.configure(state="disabled")

    def poll(self):
        try:
            while True:
                kind, value = self.events.get_nowait()
                if kind=="preview":
                    code, report = value
                    for widget in self.editors:
                        widget.state(["!disabled"])
                    self.update_hint()
                    self.status.set("設定を確認してください" if code else "学習量を確認しました（学習は開始していません）")
                    self.append(report)
                elif kind=="stage":
                    self.bar["value"] = 0
                    self.step = f"{self.stages.index(value)+1} / {len(self.stages)}　{STEPS[value]}"
                    self.status.set(self.step)
                    self.metrics(self.job)
                    self.append(self.step)
                elif kind=="log":
                    self.append(value)
                    m = re.match(r"^\[.+?\] (\d+)/(\d+)", value)
                    if m:
                        self.bar["value"] = 100*int(m[1])/int(m[2])
                        self.status.set(f"{self.step}　{m[1]} / {m[2]}")
                else:
                    self.running = False
                    for widget in self.editors:
                        widget.state(["!disabled"])
                    self.stop_btn.state(["disabled"])
                    self.status.set(value)
                    if value == "完了":
                        self.bar["value"] = 100
                        self.status.set("完了　｜　「回答比較を開く」で検証データの回答を表示")
                    self.metrics(self.job)
                    self.update_hint()
                    if self.closing:
                        self.root.destroy()
                        return
                    if value == "完了" and self.stages != STAGES:
                        self.open_path(self.job / REPORT)
        except Empty:
            pass
        self.root.after(100,self.poll)

    def stop(self):
        (self.job/"stop").touch()
        self.stop_btn.state(["disabled"])
        self.status.set("処理中のバッチを終えて保存します…")

    def close(self):
        if self.running:
            self.closing = True
            self.stop()
        else:
            self.root.destroy()

    def open_chat(self):
        subprocess.Popen([sys.executable, str(HERE/"chat_app.py"), "--model", str(EXPORTS_DIR/self.vars["name"].get())])

    def open_folder(self):
        self.open_path(JOBS/self.vars["name"].get())

    def open_path(self, path):
        path = str(path)
        if sys.platform == "win32":
            os.startfile(path)
        else:
            subprocess.Popen(["open" if sys.platform=="darwin" else "xdg-open",path])


if __name__ == "__main__":
    MergeWindow(window)
    window.mainloop()
