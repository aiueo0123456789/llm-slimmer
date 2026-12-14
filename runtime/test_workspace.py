"""Data-folder regression tests with no pretrained weights or private corpus."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from launcher import command
import merge_blocks as m
from workspace import Workspace, choose


class WorkspaceTest(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(TemporaryDirectory())
        self.w = Workspace.resolve(Path(tmp) / "外部 data")
        model = self.w.exports / "tiny"
        model.mkdir(parents=True)
        for name in ("config.json", "tokenizer.json", "model.safetensors"):
            (model / name).touch()

    def test_picker_and_cancel(self):
        with patch("tkinter.filedialog.askdirectory", side_effect=[str(self.w.exports), str(self.w.root), ""]), \
                patch("tkinter.messagebox.showerror") as error:
            self.assertEqual(choose(None), self.w)
            error.assert_called_once()
            self.assertIsNone(choose(None))

    def test_independent_inputs(self):
        self.assertEqual(Path(command(self.w, "chat")[-1]).name, "chat_app.py")
        with self.assertRaisesRegex(ValueError, "block_questions"):
            command(self.w, "merge")
        self.w.resources.mkdir()
        (self.w.resources / "block_questions.jsonl").touch()
        self.assertEqual(Path(command(self.w, "merge")[-1]).name, "merge_app.py")
        with self.assertRaisesRegex(ValueError, "CSV"):
            command(self.w, "export", 60000)
        self.w.ranking.parent.mkdir()
        self.w.ranking.touch()
        source = self.w.teacher / "mlx-8bit"
        source.mkdir(parents=True)
        (source / "config.json").touch()
        (source / "model.safetensors").touch()
        self.assertEqual(command(self.w, "export", 60000)[-4:],
                         ["--data-dir", str(self.w.root), "--vocab-size", "60000"])

    def test_child_paths(self):
        output = subprocess.check_output(
            [sys.executable, "-B", "-c",
             "import json, merge_blocks as m, app_layout as a; "
             "print(json.dumps(list(map(str, [m.JOBS, m.EXPORTS_DIR, m.QUESTIONS, a.RANKING_CSV]))))"],
            env=self.w.environment(), cwd=Path(__file__).parent)
        self.assertEqual(list(map(Path, json.loads(output))),
                         [self.w.root / "results/block-merge", self.w.exports,
                          self.w.resources / "merge-prompts-v2.jsonl", self.w.ranking])

    def test_existing_job_moved_between_platforms(self):
        self.w.resources.mkdir()
        prompts = self.w.resources / "prompts.jsonl"
        prompts.write_text("trial", encoding="utf8")
        cfg = dict(model=r"D:\old\models\exports\tiny", data="/old/app/resources/prompts.jsonl",
                   data_hash=m.sha(prompts))
        path = self.w.root / "job.json"
        m.write(path, cfg)
        with patch.object(m, "RESOURCES_DIR", self.w.resources), patch.object(m, "EXPORTS_DIR", self.w.exports):
            moved = m.read_job(self.w.root)
        self.assertEqual(Path(moved["data"]), prompts)
        self.assertEqual(Path(moved["model"]), self.w.exports / "tiny")
        self.assertEqual(m.read(path), cfg)


if __name__ == "__main__":
    unittest.main()
