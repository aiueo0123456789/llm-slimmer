"""Remove one MLX Qwen3 block in memory and replay a saved paired evaluation."""

import argparse
import json
from pathlib import Path
from importlib.metadata import version

from block_questions import MODEL, OUTPUT, TASKS, fingerprint, generate, prepare, save_json
from measure_blocks import measure, summarize, write_csv
from qwen8_chat import MAX_NEW


def main():
    import mlx.core as mx
    from mlx_lm.utils import load_model
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--block", type=int, default=16)
    choice.add_argument("--all", action="store_true", help="Test independent single-block deletions")
    parser.add_argument("--baseline", type=Path, default=OUTPUT)
    parser.add_argument("--model", type=Path, default=MODEL)
    args = parser.parse_args()
    base = args.baseline
    meta = json.loads((base / "run.json").read_bytes())
    expected = {**fingerprint(args.model), "instructions": TASKS, "thinking": False,
                "max_new_tokens": MAX_NEW, "decoding": "greedy", "device": mx.device_info()["device_name"],
                "versions": {name: version(name) for name in ("mlx", "mlx-lm", "transformers")}}
    if any(meta[k] != value for k, value in expected.items()) or "removed_block" in meta:
        raise ValueError("Model, generation settings or environment differ from baseline.")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, fix_mistral_regex=False)
    model, config = load_model(args.model)
    if config["model_type"] != "qwen3" or len(model.layers) != 36 or not 0 <= args.block < 36:
        raise ValueError("Expected a 36-block Qwen3 and an index in [0, 35].")
    original_layers = tuple(model.layers)
    # Variable sequence lengths can otherwise leave large reusable buffers cached.
    mx.set_cache_limit(512 * 1024**2)
    blocks = list(range(36)) if args.all else [args.block]
    for stage in ("generate", "measure"):
        for block in blocks:
            retained = [i for i in range(36) if i != block]
            model.model.layers = [original_layers[i] for i in retained]
            model.args.num_hidden_layers = model.model.num_hidden_layers = len(retained)
            print(stage, "drop", block, flush=True)
            run_one(base, dict(meta), block, retained, model, tokenizer, stage)
            mx.clear_cache()
    if args.all:
        from summarize_drops import report
        report(base)


def run_one(base, meta, block, retained, model, tokenizer, stage):
    out = base.with_name(f"{base.name}-drop-{block}")
    meta.update(removed_block=block, original_block_by_index=retained,
                followup="baseline history", followup_self="regenerated history")
    out.mkdir(exist_ok=True)
    manifest = out / "run.json"
    if manifest.exists() and json.loads(manifest.read_bytes()) != meta:
        raise ValueError("Existing run has different settings.")
    if not manifest.exists():
        save_json(manifest, meta)
    if stage == "measure":
        if not all((out / f).exists() for f in ("blocks.json", "blocks.csv", "by_question.csv")):
            replay(model, out, retained)
        return
    for name in (*TASKS, "followup_self"):
        task = "followup" if name == "followup_self" else name
        if task == "followup":
            history_dir = out if name == "followup_self" else base
            history = json.loads((history_dir / "grammar.json").read_bytes())
        else:
            history = [None] * len(meta["questions"])
        rows = [prepare(q, task, tokenizer, h) for q, h in zip(meta["questions"], history, strict=True)]
        original = json.loads((base / f"{task}.json").read_bytes())
        if name != "followup_self" and [r["prompt_ids"] for r in rows] != [r["prompt_ids"] for r in original]:
            raise ValueError(f"Prompt mismatch for {name}")
        path = out / f"{name}.json"
        if path.exists():
            saved = json.loads(path.read_bytes())
            if [r["prompt_ids"] for r in saved] != [r["prompt_ids"] for r in rows]:
                raise ValueError(f"Saved prompts differ for {name}")
            rows = saved
        else:
            generate(model, tokenizer, rows, allow_empty=True)
            save_json(path, rows)
        changed = sum(r["answer"] != o["answer"] for r, o in zip(rows, original, strict=True))
        print(name, changed, "changed,", sum(r["finish"] == "length" for r in rows), "truncated", flush=True)


def replay(model, out, retained):
    import mlx.core as mx

    records = []
    for task in TASKS:
        rows = json.loads((out / f"{task}.json").read_bytes())
        for i, row in enumerate(rows):
            for record in measure(model, row, check=i == 0):
                # Preserve original IDs in comparisons across the deletion boundary.
                record["block"] = retained[record["block"]]
                records.append(record)
            if len(row["answer_ids"]) >= 256:
                mx.clear_cache()
        print(task, "measured; native forward verified on first example", flush=True)
    summary = list(summarize(records))
    write_csv(out / "by_question.csv", records)
    write_csv(out / "blocks.csv", summary)
    save_json(out / "blocks.json", summary)


if __name__ == "__main__":
    main()
