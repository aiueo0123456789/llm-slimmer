"""CPU regression test for cached range distillation, with a tiny local Qwen3."""
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file
from transformers import Qwen3Config, Qwen3ForCausalLM

import merge_blocks as m
import merge_validation as validation
import english_questions
from merge_prompts import TASKS, examples
from compression.weights import quantize
from qwen8_chat import load_packed_torch


class Tokenizer:
    eos_token_id = 1
    pad_token_id = 0

    def apply_chat_template(self, messages, **kwargs):
        return [2, 3, 4] + [5] * int(messages[0]["content"][-1])

    def encode(self, *args, **kwargs):
        return [6, 7]

    def decode(self, ids, **kwargs):
        return "<script>test</script>" + str(ids)


class MergeTest(unittest.TestCase):
    def setUp(self):
        if not (m.RESOURCES_DIR / "block_questions.jsonl").is_file():
            tmp = self.enterContext(TemporaryDirectory())
            resources = Path(tmp)
            (resources / "block_questions.jsonl").write_text("", encoding="utf8")
            self.enterContext(patch.object(m, "RESOURCES_DIR", resources))

    def test_moved_trial_data(self):
        with TemporaryDirectory() as folder:
            job = Path(folder)
            original = job / "old" / "batch-v1.jsonl"
            resources = job / "resources"
            resources.mkdir()
            self.enterContext(patch.object(m, "RESOURCES_DIR", resources))
            moved = resources / original.name
            moved.write_text("trial", encoding="utf8")
            cfg = dict(data=str(original), data_hash=m.sha(moved))
            m.write(job / "job.json", cfg)
            self.assertEqual(m.read_job(job)["data"], str(moved))
            self.assertEqual(m.read(job / "job.json"), cfg)
            m.write(job / "job.json", dict(cfg, data_hash="mismatch"))
            self.assertEqual(m.read_job(job)["data"], str(original))

    @unittest.skipUnless(english_questions.QUESTIONS.is_file(), "Requires external English question pack")
    def test_english_question_pack(self):
        data = english_questions.QUESTIONS
        rows = [json.loads(line) for line in data.read_text(encoding="utf8").splitlines()]
        self.assertEqual(rows, list(english_questions.examples()))
        self.assertEqual(len(rows), 8000)
        self.assertEqual(len({" ".join(r["source"].split()).casefold() for r in rows}), len(rows))
        self.assertEqual(len({r["pattern"] for r in rows}), 480)
        self.assertTrue(all("answer" not in r and "{" not in r["source"] for r in rows))
        with patch.object(Tokenizer, "apply_chat_template", return_value=[2,3,4]):
            selected, nval = m.encode(dict(data=data, length=256, limit=0), Tokenizer())
            legacy, nold = m.encode(dict(data=m.PROMPTS, length=256, limit=0), Tokenizer())
        test, train = selected[:nval], selected[nval:]
        self.assertEqual((nold, nval, len(train)), (80, 40, 7600))
        patterns = lambda group: {rows[i-1]["pattern"] for i,_ in group}
        self.assertTrue(patterns(test).isdisjoint(patterns(train)))
        self.assertEqual(len(patterns(test)), 24)
        self.assertTrue(all(rows[i-1]["split"] == "train" for i,_ in train))
        self.assertEqual(len({rows[i-1]["task"] for i,_ in test}), 21)
        old = list(examples())
        self.assertTrue({old[i-1]["source"] for i,_ in legacy[:nold]}.isdisjoint(
            rows[i-1]["source"] for i,_ in train))
        extras = m.augmentation_plan(dict(m.AUGMENT_DEFAULTS, target=16000, seed=m.SEED), train)
        self.assertEqual(Counter(r["kind"] for r in extras), {"noise":7560,"random":840})
        self.assertTrue(all(rows[r["line"]-1]["split"] == "train" for r in extras))

    @unittest.skipUnless(m.PROMPTS.is_file(), "Requires external prompt library")
    def test_prompt_library(self):
        prompts = [json.loads(line) for line in m.PROMPTS.read_text(encoding="utf8").splitlines()]
        self.assertEqual(prompts, list(examples()))
        self.assertEqual(len({r["source"].casefold() for r in prompts}), 1600)
        self.assertEqual(Counter(r["task"] for r in prompts), dict.fromkeys(TASKS, 400))
        self.assertTrue(all("answer" not in r for r in prompts))
        for name in ("test", "validation"):
            held_out = (m.RESOURCES_DIR / f"{name}.jsonl").read_text(encoding="utf8").splitlines()
            self.assertTrue({json.loads(line)["source"] for line in held_out}.isdisjoint(
                r["source"] for r in prompts))
        with patch.object(Tokenizer, "apply_chat_template", return_value=[2,3,4]):
            for limit, total in ((800, 800), (0, 1600)):
                rows, nval = m.encode(dict(data=m.PROMPTS, length=256, limit=limit), Tokenizer())
                self.assertEqual((len(rows), nval), (total, total//20))
                patterns = [prompts[i-1]["pattern"] for i, ids in rows]
                self.assertEqual(len(set(patterns)), 160)
                self.assertTrue(set(patterns[:nval]).isdisjoint(patterns[nval:]))
                if limit == 0:
                    opts = dict(m.AUGMENT_DEFAULTS, seed=m.SEED)
                    extras = m.augmentation_plan(opts, rows[nval:])
                    self.assertEqual(Counter(r["kind"] for r in extras), {"noise":7632, "random":848})
                    self.assertEqual(len(rows)-nval+len(extras), 10000)
                    self.assertTrue(set(i for i,_ in rows[:nval]).isdisjoint(r["line"] for r in extras))
                    self.assertEqual(extras, m.augmentation_plan(opts, rows[nval:]))
                    self.assertFalse(m.augmentation_plan(dict(opts, target=0), rows[nval:]))

    def test_optional_answer_and_length_filter(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "custom.jsonl"
            records = [{"instruction":"translate", "source":f"sentence {i}"} for i in (1,2,3,4)]
            records[1]["answer"] = "test"
            path.write_text("".join(json.dumps(r)+"\n" for r in records), encoding="utf8")
            cfg = dict(data=path, length=8, limit=2)
            rows, _ = m.encode(cfg, Tokenizer())
            self.assertEqual(dict(rows), {1:[2,3,4,5], 2:[2,3,4,5,5,6,7,1]})
            rows, _ = m.encode(dict(cfg, length=7), Tokenizer())
            self.assertEqual(set(dict(rows)), {1,3})

    def test_resume_out_of_order_answers(self):
        with TemporaryDirectory() as tmp:
            job = Path(tmp)
            data = job / "prompts.jsonl"
            data.write_text("".join(json.dumps(dict(instruction="translate", source=str(n),
                                                   answer="secret"))+"\n" for n in range(1,5)))
            cfg = dict(model=tmp, data=str(data), data_hash=m.sha(data), hashes={}, shards={})
            m.write(job / "job.json", cfg)
            m.write(job / "ready.json", dict(train=[dict(line=2)], validation=[dict(line=n) for n in [4,1,3]]))
            calls = []

            def infer(batch, cancel, save):
                for r in reversed(batch):
                    cancel()
                    self.assertNotIn("answer", r)
                    if len(calls) == 1 and len(batch) == 3:
                        raise InterruptedError
                    calls.append(r["line"])
                    r.update(prompt_ids=[1], answer_ids=[2], answer="ok", finish="stop")
                    save(r)

            with patch.object(validation, "fingerprint", return_value=dict(model="tiny", sha256={}, shards={})), \
                    patch.object(validation, "make_generator", return_value=(infer, 24)):
                with self.assertRaises(InterruptedError):
                    validation.answer_stage(job, cfg)
                validation.answer_stage(job, cfg)
                self.assertEqual(calls, [3,1,4])
                rows = m.read(job/"validation/original.json")["answers"]
                self.assertEqual([r["line"] for r in rows], [4,1,3])

    def test_offline(self):
        with TemporaryDirectory() as tmp, patch.object(m, "EXPORTS_DIR", Path(tmp)), \
                patch.object(validation, "EXPORTS_DIR", Path(tmp)), patch.object(validation, "MAX_NEW", 4), \
                patch.object(m, "JOBS", Path(tmp)/"jobs"), \
                patch("transformers.AutoTokenizer.from_pretrained", return_value=Tokenizer()):
            torch.manual_seed(42)
            torch.set_num_threads(2)
            model = Path(tmp)/"tiny"
            model.mkdir()
            config = Qwen3Config(hidden_size=128, intermediate_size=256, head_dim=64,
                                 num_attention_heads=2, num_key_value_heads=1, num_hidden_layers=5,
                                 vocab_size=128, tie_word_embeddings=False, max_position_embeddings=128)
            original = Qwen3ForCausalLM(config)
            packed = {}
            for key, v in original.state_dict().items():
                if v.ndim == 2:
                    packed[key], packed[key[:-6]+"scales"], packed[key[:-6]+"biases"] = quantize(v.bfloat16())
                else:
                    packed[key] = v.bfloat16()
            save_file(packed, str(model / "model.safetensors"))
            cfg = config.to_dict()
            cfg["quantization"] = {"group_size":128, "bits":8}
            m.write(model / "config.json", cfg)
            m.write(model / "model.safetensors.index.json",
                    {"weight_map":dict.fromkeys(packed, "model.safetensors")})
            for name in ("tokenizer.json", "tokenizer_config.json"):
                m.write(model / name, {})
            data = Path(tmp) / "data.jsonl"
            data.write_text("".join(json.dumps(dict(instruction="translate", source=f"sentence {i}",
                                                   answer="test"))+"\n" for i in range(7)))
            options = dict(model=model, data=data, first=1, last=3, batch=2, epochs=2, device="cpu", length=64)
            job = m.create_job(options, "out")
            conf = m.read(job / "job.json")
            m.prepare(job, conf)
            ready = m.read(job / "ready.json")
            self.assertEqual((len(ready["train"]),len(ready["validation"])), (6,1))
            validation.answer_stage(job, conf)
            before = job / "validation/original.json"
            baseline = m.read(before)["answers"]
            self.assertEqual([r["line"] for r in baseline], [r["line"] for r in ready["validation"]])
            self.assertEqual(baseline[0]["prompt_ids"], [2,3,4] + [5]*(baseline[0]["line"]-1))
            self.assertNotIn(6, baseline[0]["prompt_ids"])
            with patch.object(validation, "make_generator", side_effect=AssertionError("baseline regenerated")):
                validation.answer_stage(job, conf)
            cache = load_file(str(job / "cache" / ready["train"][0]["file"]))
            net = load_packed_torch(model, cfg, torch.device("cpu"))
            with torch.no_grad():
                h = net.model(cache["ids"].long()[None], output_hidden_states=True, use_cache=False).hidden_states
            for name, ix in (("x",1),("y",4)):
                torch.testing.assert_close(cache[name], h[ix][0].half(), rtol=.02, atol=.005)
            with patch.object(m, "teacher", side_effect=AssertionError("Teacher called during training")):
                m.train(job, conf)
                self.assertEqual([x["step"] for x in m.read(job / "trained.json")["log"]], [0,3,6])
                m.export(job, conf)
            dst = Path(tmp) / "out"
            reduced = m.read(dst / "config.json")
            self.assertEqual(reduced["num_hidden_layers"], 3)
            weights = m.load_layer(dst, 2)
            for k, w in m.load_layer(model, 4).items():
                self.assertTrue(torch.equal(weights[k], w))
            chat = load_packed_torch(dst, reduced, torch.device("cpu"))
            with torch.no_grad():
                output = chat(cache["ids"].long()[None], use_cache=True)
                self.assertEqual(len(output.past_key_values), 3)
                self.assertTrue(torch.isfinite(output.logits).all())
            with self.assertRaises(FileExistsError):
                m.create_job(options, "out")
            with self.assertRaises(ValueError):
                m.settings(**dict(options, first=3))
            saved = m.sha(before)
            validation.answer_stage(job, conf, merged=True)
            merged = job / "validation/merged.json"
            rows = m.read(merged)["answers"]
            self.assertEqual(rows[0]["prompt_ids"], baseline[0]["prompt_ids"])
            report = (job / validation.REPORT).read_text(encoding="utf8")
            self.assertIn("&lt;script&gt;test&lt;/script&gt;", report)
            self.assertNotIn("<script>test</script>", report)
            self.assertEqual(report.count("<article "), 1)
            self.assertEqual(m.sha(before), saved)
            with patch.object(validation, "make_generator", side_effect=AssertionError("merged regenerated")):
                validation.answer_stage(job, conf, merged=True)
            # A previously exported model may have been removed to reclaim disk.
            dst.rename(Path(tmp)/"saved")
            merged.rename(job/"exported_answers.json")
            validation.answer_stage(job, conf, merged=True)
            self.assertEqual(rows, m.read(merged)["answers"])
            self.assertFalse(dst.exists())
            self.assertFalse(list(job.glob(".validation-*")))

            aug = m.create_job(dict(options, target=12, random_pct=50, noise_pct=5), "aug")
            aug_cfg = m.read(aug/"job.json")
            m.prepare(aug, aug_cfg)
            new = m.read(aug/"ready.json")
            self.assertEqual(ready["validation"], new["validation"])
            self.assertEqual(len(new["train"]), 12)
            added = new["train"][6:]
            self.assertEqual(Counter(r["kind"] for r in added), {"noise":3, "random":3})
            for r in added:
                x,y,pos,_ = next(m.batches(aug, [r], 1, torch.device("cpu")))
                original = load_file(str(aug/"cache"/f"{r['line']:07}.safetensors"))
                self.assertFalse(torch.equal(original["x"], x[0]))
                self.assertFalse(torch.equal(original["y"], y[0]))
                with torch.no_grad():
                    h = x.bfloat16()
                    rope = net.model.rotary_emb(h, pos)
                    for layer in net.model.layers[1:4]:
                        h = layer(h, position_ids=pos, position_embeddings=rope, use_cache=False)
                    torch.testing.assert_close(y, h.half(), rtol=.02, atol=.005)
                with self.assertRaises(ValueError):
                    next(m.batches(aug, [dict(r,seed=r["seed"]+7)], 1, torch.device("cpu")))
            with patch.object(m, "teacher", side_effect=AssertionError("teacher during training")):
                m.train(aug, aug_cfg)
                m.export(aug, aug_cfg)
            self.assertEqual(m.read(aug/"trained.json")["log"][-1]["step"], 12)
            self.assertFalse(list((aug/"cache").glob("aug-*.safetensors")))
            self.assertTrue((aug/"cache"/new["validation"][0]["file"]).exists())


if __name__ == "__main__":
    unittest.main()
