"""Replay actual Qwen3 responses with causal attention and measure every residual block."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from block_questions import MODEL, OUTPUT, TASKS, fingerprint, save_json

METRICS = ("relative_l2_pct", "cosine", "one_minus_cosine", "input_rms", "output_rms",
           "delta_rms", "mse", "norm_ratio")
SEGMENTS = ("question", "answer", "predict", "prompt")


def measure(model, row, check):
    import mlx.core as mx
    from mlx_lm.models.base import create_attention_mask

    prompt = row["prompt_ids"]
    ids = mx.array([prompt + row["answer_ids"]], dtype=mx.int32)
    backbone = model.model
    x = backbone.embed_tokens(ids)
    mask = create_attention_mask(x, None)
    layers = []
    for block in backbone.layers:
        y = block(x, mask, cache=None)
        # Save only the four sufficient statistics per token; reduce in float32.
        a, b = x[0].astype(mx.float32), y[0].astype(mx.float32)
        layers.append(mx.stack([mx.mean(v, axis=-1) for v in (a*a, b*b, (a-b)**2, a*b)], axis=-1))
        x = y
    stats = mx.stack(layers)
    mx.eval(stats, x)
    if check:
        reference = backbone(ids)
        if not mx.array_equal(backbone.norm(x), reference).item():
            raise ValueError("Manual block pass differs from the original Qwen3 model")
    xx, yy, mse, xy = np.asarray(stats).astype(np.float64).transpose(2, 0, 1)
    if not np.isfinite([xx, yy, mse, xy]).all() or min(xx.min(), yy.min()) <= 0:
        raise ValueError("Invalid hidden-state statistics")
    cosine = np.clip(xy / np.sqrt(xx * yy), -1, 1)
    metrics = np.stack([100*np.sqrt(mse/xx), cosine, 1-cosine, np.sqrt(xx), np.sqrt(yy),
                        np.sqrt(mse), mse, np.sqrt(yy/xx)], axis=-1)
    start = len(prompt)
    positions = {
        "question": row["question_positions"],  # current turn only
        "answer": slice(start, None),           # actual generated content
        "predict": slice(start - 1, -1),        # positions predicting that content
        "prompt": slice(0, start),              # includes history and chat control tokens
    }
    for segment, index in positions.items():
        selected = metrics[:, index, :]
        if not selected.shape[1]:
            continue  # An ablated model may emit EOS immediately.
        for block, values in enumerate(selected.mean(axis=1)):
            yield {"task": row["task"], "topic": row["topic"], "segment": segment,
                   "block": block, "tokens": selected.shape[1], **dict(zip(METRICS, values.tolist()))}


def write_csv(path, records):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    tmp.replace(path)


def summarize(records):
    # Equal weight per question, regardless of the generated answer length.
    block_numbers = sorted({r["block"] for r in records})
    for task in ("all", *TASKS):
        for segment in SEGMENTS:
            group = [r for r in records if r["segment"] == segment and task in ("all", r["task"])]
            for block in block_numbers:
                subset = [r for r in group if r["block"] == block]
                if not subset:
                    continue
                result = {"task": task, "segment": segment, "block": block, "examples": len(subset),
                          "tokens": sum(r["tokens"] for r in subset)}
                for key in METRICS:
                    values = [r[key] for r in subset]
                    result[key] = float(np.mean(values))
                    if key in ("relative_l2_pct", "cosine"):
                        result[key + "_sd"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.
                yield result


def main():
    from mlx_lm.utils import load_model

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    meta = json.loads((args.out / "run.json").read_bytes())
    if any(meta[k] != v for k, v in fingerprint(args.model).items()):
        raise ValueError("The model differs from the one used for generation.")
    model, config = load_model(args.model)
    if config["model_type"] != "qwen3" or len(model.layers) != 36:
        raise ValueError("Expected a 36-block Qwen3 model.")
    records = []
    for task in TASKS:
        rows = json.loads((args.out / (task + ".json")).read_bytes())
        if [r["topic"] for r in rows] != [q["topic"] for q in meta["questions"]]:
            raise ValueError(f"Incomplete responses for {task}")
        for i, row in enumerate(rows):
            records.extend(measure(model, row, check=i == 0))
        print(task, len(rows), "examples; native forward verified on first", flush=True)
    summary = list(summarize(records))
    write_csv(args.out / "by_question.csv", records)
    write_csv(args.out / "blocks.csv", summary)
    save_json(args.out / "blocks.json", summary)


if __name__ == "__main__":
    main()
