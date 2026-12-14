"""Resolve one external data directory per process. No Tk or torch needed for CLI use."""
from dataclasses import dataclass
import os
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
ENV_KEY = "LLM_SLIMMER_DATA"
RANKING_NAME = "qwen3_en_ja_token_importance_ranked.csv"


@dataclass(frozen=True)
class Workspace:
    root: Path

    @classmethod
    def resolve(cls, path=None):
        return cls(Path(path or os.environ.get(ENV_KEY) or APP_DIR.parent / "data").expanduser().resolve())

    @property
    def exports(self):
        return self.root / "models" / "exports"

    @property
    def teacher(self):
        return self.root / "models" / "source" / "qwen3-8B"

    @property
    def ranking(self):
        return self.root / "vocabulary" / RANKING_NAME

    @property
    def resources(self):
        return self.root / "resources"

    def source(self):
        mlx = self.teacher / "mlx-8bit"
        return mlx if (mlx / "config.json").is_file() else self.teacher / "transformers"

    def validate(self):
        if self.root.is_relative_to(APP_DIR):
            raise ValueError("アプリの外にあるデータフォルダを選択してください。")
        if not (self.root / "models").is_dir():
            raise ValueError("models を含むデータフォルダを選択してください。")

    def models(self):
        return sorted(p for p in self.exports.glob("*") if (p / "config.json").is_file()
                      and (p / "tokenizer.json").is_file() and any(p.glob("model*.safetensors")))

    def check(self, tool):
        self.validate()
        if tool in ("chat", "merge"):
            if not self.models():
                raise ValueError("models/exports に書き出したモデルがありません。")
            if tool == "merge" and not (self.resources / "block_questions.jsonl").is_file():
                raise ValueError("統合蒸留には resources/block_questions.jsonl が必要です。")
        elif tool == "export":
            if not self.ranking.is_file():
                raise ValueError(f"順位 CSV がありません。\n{self.ranking}")
            if not (self.source() / "config.json").is_file() or not any(self.source().glob("model*.safetensors")):
                raise ValueError(f"元モデルがありません。\n{self.teacher}\nに mlx-8bit または transformers を配置してください。")

    def environment(self):
        return {**os.environ, ENV_KEY: str(self.root), "PYTHONIOENCODING": "utf-8"}


def choose(parent, current=None, tool=None):
    from tkinter import filedialog, messagebox
    initial = (current or Workspace.resolve()).root
    while True:
        path = filedialog.askdirectory(parent=parent, title="データフォルダを選択（models を含むフォルダ）",
                                       initialdir=initial if initial.is_dir() else Path.home(), mustexist=True)
        if not path:
            return None
        workspace = Workspace.resolve(path)
        try:
            workspace.check(tool)
            return workspace
        except ValueError as exc:
            messagebox.showerror("データフォルダを確認してください", str(exc), parent=parent)
            initial = workspace.root.parent


def select_before_import(root, tool):
    """Set the path before importing modules that bind data paths at startup."""
    if not os.environ.get(ENV_KEY):
        root.withdraw()
        selected = choose(root, tool=tool)
        if selected is None:
            root.destroy()
            raise SystemExit
        os.environ[ENV_KEY] = str(selected.root)
        root.deiconify()
