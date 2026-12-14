"""Frequency selection for existing explicit --corpus runs."""

from collections import Counter
import hashlib
import json
import re

from build_dictionary import bytelevel_alphabet


def token_counts(corpus, tokenizer):
    counts = Counter()
    digest = hashlib.sha256()
    with corpus.open("rb") as stream:
        for line in stream:
            digest.update(line)
            if not line.strip():
                continue
            text = line.decode("utf-8").strip()
            if corpus.suffix.lower() == ".jsonl":
                row = json.loads(text)
                text = "\n".join(row.get(k, "") for k in ("instruction", "source", "answer", "text"))
            counts.update(tokenizer.encode(text.strip(), add_special_tokens=False).ids)
    if not counts:
        raise ValueError("コーパスにテキストがありません。")
    return counts, digest.hexdigest()


def select_vocab(model, *, budget, frequencies):
    vocab = model["vocab"]
    alphabet = bytelevel_alphabet()
    kept = set(alphabet)
    pairs = [p.split(" ") if isinstance(p, str) else p for p in model["merges"]]
    parents = {a + b: (a, b) for a, b in pairs}
    if (len(parents) != len(pairs) or set(parents) | kept != set(vocab)
            or not len(kept) <= budget < len(vocab)):
        raise ValueError("Qwen3のBPE構造または目標語彙数を確認してください。")

    def priority(piece):
        # Supplement the small training corpus with kana and common Japanese characters.
        rank = vocab[piece]
        text = bytes(alphabet[c] for c in piece).decode("utf-8", "replace").strip()
        if re.search(r"[ぁ-ヿ、。！？「」]", text):
            group = 0
        elif len(text) == 1 and not text.isascii() and text.encode("shift_jis", "ignore"):
            group = 1
        elif text.isascii():
            group = 2
        else:
            group = 3
        return -frequencies[rank], group, rank

    for piece in sorted(vocab, key=priority):
        missing = set()
        stack = [piece]
        while stack:
            part = stack.pop()
            if part not in kept and part not in missing:
                missing.add(part)
                stack.extend(parents[part])
        if len(kept) + len(missing) <= budget:
            kept.update(missing)
        if len(kept) == budget:
            break
    merges = [[a, b] for a, b in pairs if a + b in kept]
    return sorted(kept, key=vocab.__getitem__), merges, {"selection": "frequency-ja-en-v1"}
