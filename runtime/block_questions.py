"""Generate paired Qwen3 chat responses for block measurements on Apple Silicon."""

import argparse
import hashlib
import json
from pathlib import Path
from importlib.metadata import version

from app_layout import EXPORTS_DIR, PROJECT_DIR, RESOURCES_DIR
from qwen8_chat import MAX_NEW

MODEL = EXPORTS_DIR / "Qwen3-8B-JA-EN-126414-8bit-ranked"
OUTPUT = PROJECT_DIR / "results" / "blocks-126414"
TASKS = {
    "grammar": "次の英文の文法の要点を、日本語で二文以内で解説してください。訳文は不要です。",
    "translation": "次の英文を自然な日本語に訳してください。訳文だけを出力してください。",
    "both": "次の英文を自然な日本語に訳し、文法の要点を日本語で一文で解説してください。「訳：」「解説：」の順で答えてください。",
    "followup": None,
}


def fingerprint(folder):
    files = ["config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors.index.json"]
    return {"model": folder.name,
            "sha256": {name: hashlib.sha256((folder / name).read_bytes()).hexdigest() for name in files},
            "shards": {p.name: [p.stat().st_size, p.stat().st_mtime_ns]
                       for p in sorted(folder.glob("model*.safetensors"))}}


def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")
    tmp.replace(path)


def generate(model, tokenizer, rows, *, allow_empty=False, check_cancel=None, on_answer=None):
    from mlx_lm.generate import BatchGenerator

    gen = BatchGenerator(model, stop_tokens={tokenizer.eos_token_id, tokenizer.pad_token_id},
                         prefill_batch_size=4, completion_batch_size=12)
    try:
        uids = gen.insert([r["prompt_ids"] for r in rows], max_tokens=MAX_NEW)
        by_uid = dict(zip(uids, rows))
        while responses := gen.next():
            if check_cancel:
                check_cancel()
            for item in responses:
                row = by_uid[item.uid]
                if item.finish_reason != "stop":
                    row["answer_ids"].append(item.token)
                if item.finish_reason:
                    row["finish"] = item.finish_reason
                    row["answer"] = tokenizer.decode(row["answer_ids"], skip_special_tokens=True,
                                                     clean_up_tokenization_spaces=False).strip()
                    if not row["answer"] and not allow_empty:
                        raise ValueError(f"empty response for {row['topic']}")
                    if on_answer:
                        on_answer(row)
    finally:
        gen.close()


def prepare(question, task, tokenizer, history):
    if task == "followup":
        messages = history["messages"] + [{"role": "assistant", "content": history["answer"]}]
        text = question["followup"]
    else:
        messages = []
        text = TASKS[task] + "\n\n" + question["sentence"]
    messages.append({"role": "user", "content": text})
    prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False,
                                           tokenize=False)
    encoded = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    start = prompt.rindex(text)
    end = start + len(text)
    positions = [i for i, (a, b) in enumerate(encoded.offset_mapping) if a < end and b > start]
    if tokenizer.decode([encoded.input_ids[i] for i in positions]) != text:
        raise ValueError("Question boundaries differ from tokenizer offsets")
    return {"topic": question["topic"], "task": task, "messages": messages,
            "prompt_ids": encoded.input_ids, "question_positions": positions, "answer_ids": []}


def main():
    from mlx_lm.utils import load_model
    from transformers import AutoTokenizer
    import mlx.core as mx

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--questions", type=Path, default=RESOURCES_DIR / "block_questions.jsonl")
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    questions = [json.loads(s) for s in args.questions.read_text(encoding="utf8").splitlines() if s.strip()]
    args.out.mkdir(parents=True, exist_ok=True)
    meta = {**fingerprint(args.model), "questions": questions, "instructions": TASKS, "thinking": False,
            "max_new_tokens": MAX_NEW, "decoding": "greedy", "device": mx.device_info()["device_name"],
            "versions": {name: version(name) for name in ("mlx", "mlx-lm", "transformers")}}
    manifest = args.out / "run.json"
    if manifest.exists() and json.loads(manifest.read_bytes()) != meta:
        raise ValueError("Settings or model changed. Use another output directory.")
    save_json(manifest, meta)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, fix_mistral_regex=False)
    model, _ = load_model(args.model)
    grammar = [None] * len(questions)
    for task in TASKS:
        output = args.out / (task + ".json")
        if output.exists():
            rows = json.loads(output.read_bytes())
        else:
            print("Generating", task, flush=True)
            rows = [prepare(q, task, tokenizer, h) for q, h in zip(questions, grammar)]
            generate(model, tokenizer, rows)
            save_json(output, rows)
        if task == "grammar":
            grammar = rows
        print(task, [len(r["answer_ids"]) for r in rows], [r["finish"] for r in rows].count("length"),
              "truncated", flush=True)


if __name__ == "__main__":
    main()
