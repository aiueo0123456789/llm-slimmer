"""Prune lowest-priority leaves of Qwen3's ByteLevel BPE merge graph."""

from collections import Counter
import csv
from functools import partial
import hashlib
import heapq
import io

from build_dictionary import bytelevel_alphabet


def ranked_selector(path, tokenizer, budget):
    raw = path.read_bytes()
    vocab = tokenizer.get_vocab()
    ranks = {}
    seen = set()
    with io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if not {"rank", "original_id", "token_raw"}.issubset(reader.fieldnames or []):
            raise ValueError("CSVに rank, original_id, token_raw が必要です。")
        for row in reader:
            try:
                rank = int(row["rank"])
                old_id = int(row["original_id"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"CSV {reader.line_num}行目の順位またはIDが不正です。") from exc
            if rank in seen or not 1 <= rank <= len(vocab):
                raise ValueError(f"CSVの順位が重複または範囲外です。 rank={rank}")
            if old_id in ranks or vocab.get(row["token_raw"]) != old_id:
                raise ValueError(f"CSVのIDが重複または元の語彙と不一致です。 original_id={old_id}")
            ranks[old_id] = rank
            seen.add(rank)
    if len(ranks) != len(vocab):
        raise ValueError(f"CSVに全トークンが必要です。{len(ranks):,} / {len(vocab):,} 件")
    return partial(prune_ranked, ranks=ranks, budget=budget, digest=hashlib.sha256(raw).hexdigest())


def prune_ranked(model, *, ranks, budget, digest):
    vocab = model["vocab"]
    base = set(bytelevel_alphabet())
    if not len(base) <= budget <= len(vocab):
        raise ValueError("追加トークンと基本256バイトを含む範囲で語彙数を指定してください。")
    pairs = [p.split(" ") if isinstance(p, str) else p for p in model["merges"]]
    parents = {left + right: (left, right) for left, right in pairs}
    uses = Counter(part for pair in pairs for part in pair)
    if (len(parents) != len(pairs) or set(parents) != vocab.keys() - base
            or not base <= vocab.keys() or not uses.keys() <= vocab.keys()):
        raise ValueError("Qwen3のBPE結合と語彙が一致しません。")

    # Larger ranks are less important. A parent becomes removable only after
    # every retained merge that depends on it has been removed.
    available = [(-ranks[vocab[piece]], piece) for piece in parents if not uses[piece]]
    heapq.heapify(available)
    kept = set(vocab)
    while len(kept) > budget:
        _, piece = heapq.heappop(available)
        kept.remove(piece)
        for part in parents[piece]:
            uses[part] -= 1
            if not uses[part] and part not in base:
                heapq.heappush(available, (-ranks[vocab[part]], part))

    merges = [[left, right] for left, right in pairs if left + right in kept]
    return sorted(kept, key=vocab.__getitem__), merges, {
        "selection": "csv-rank-bpe-v1",
        "ranking_sha256": digest,
    }
