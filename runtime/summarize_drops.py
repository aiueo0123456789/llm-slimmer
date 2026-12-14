"""Compare independent one-block deletions to the same 36-layer chat transcripts."""

import argparse
import json
from pathlib import Path
from statistics import mean, median, pstdev

from answer_review import PARTS, load_key, quality, review
from block_questions import OUTPUT, save_json
from measure_blocks import write_csv

LABELS = dict(translation="翻訳", grammar="解説", both="翻訳＋解説", followup="追加質問")
SELF = "followup_self"


def read(path, name):
    return json.loads((path / f"{name}.json").read_bytes())


def edit_pct(a, b):
    """Levenshtein distance per character, normalized by the longer response."""
    if a == b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    prev = list(range(len(a) + 1))
    for i, c in enumerate(b, 1):
        row = [i]
        for j, d in enumerate(a, 1):
            row.append(min(prev[j] + 1, row[-1] + 1, prev[j-1] + (c != d)))
        prev = row
    return 100 * prev[-1] / len(b)


def compare(base, folder, block):
    meta = read(base, "run")
    info = read(folder, "run")
    retained = [b for b in range(36) if b != block]
    if (any(info.get(k) != v for k, v in meta.items()) or info["removed_block"] != block
            or info["original_block_by_index"] != retained):
        raise ValueError(f"Model or settings mismatch: {folder}")
    answers = []
    grammar = read(folder, "grammar")
    for name in (*LABELS, SELF):
        task = "followup" if name == SELF else name
        rows = zip(meta["questions"], read(base, task), read(folder, name), strict=True)
        for i, (q, a, b) in enumerate(rows):
            if not (q["topic"] == a["topic"] == b["topic"] and a["task"] == b["task"] == task
                    and b["finish"] in ("stop", "length")):
                raise ValueError(f"Unexpected response: {block} {name} {i}")
            expected = [dict(m) for m in a["messages"]]
            if name == SELF:
                expected[-2]["content"] = grammar[i]["answer"]
            elif a["prompt_ids"] != b["prompt_ids"]:
                raise ValueError(f"Token mismatch: {block} {task} {i}")
            if expected != b["messages"]:
                raise ValueError(f"History mismatch: {block} {name} {i}")
            x, y = a["answer"], b["answer"]
            answers.append(dict(block=block, task=name, id=i+1, topic=q["topic"],
                                changed=int(x != y), edit_pct=round(edit_pct(x, y), 5),
                                tokens36=len(a["answer_ids"]), tokens35=len(b["answer_ids"]),
                                truncated=int(b["finish"] == "length"), empty=int(not y),
                                replacement=int("\ufffd" in y),
                                question=b["messages"][-1]["content"], answer36=x, answer35=y))
    return answers


def stats(rows):
    edits = [a["edit_pct"] for a in rows]
    totals = {k: sum(r[k] for r in rows) for k in
              ("changed", "tokens36", "tokens35", "truncated", "empty", "replacement")}
    return dict(n=len(rows), **totals, same=len(rows) - totals["changed"],
                changed_pct=round(100 * totals["changed"] / len(rows), 3),
                edit_mean_pct=round(mean(edits), 3), edit_median_pct=round(median(edits), 3),
                token_change_pct=round(100 * (totals["tokens35"] / totals["tokens36"] - 1), 3))


def layer_diffs(base, folder, block):
    old = {(r["task"], r["segment"], r["block"]): r for r in read(base, "blocks")}
    rows = read(folder, "blocks")
    keys = {(r["task"], r["segment"], r["block"]) for r in rows}
    required = {k for k in old if k[2] != block and k[1] in ("question", "prompt")}
    if len(keys) != len(rows) or not required <= keys or any(k[2] == block for k in keys):
        raise ValueError(f"Unexpected layer set: {folder}")
    for b in rows:
        task, segment, kept = b["task"], b["segment"], b["block"]
        a = old[task, segment, kept]
        if segment in ("question", "prompt") and (a["examples"], a["tokens"]) != (b["examples"], b["tokens"]):
            raise ValueError(f"Input count mismatch: {folder}")
        yield dict(removed=block, task=task, segment=segment, original_block=kept,
                   examples=b["examples"], l2_before=a["relative_l2_pct"], l2_after=b["relative_l2_pct"],
                   l2_delta_pp=b["relative_l2_pct"] - a["relative_l2_pct"],
                   cosine_before=a["cosine"], cosine_after=b["cosine"])


def report(base=OUTPUT, blocks=range(36), *, partial=False):
    out = base.with_name(base.name + ("-sweep-preview" if partial else "-sweep"))
    out.mkdir(exist_ok=True)
    baseline = {r["block"]: r for r in read(base, "blocks")
                if r["task"] == "all" and r["segment"] == "answer"}
    summary, answers, grouped, layers, reviews = [], [], [], [], []
    key = load_key(read(base, "run")["questions"])
    for block in blocks:
        folder = base.with_name(f"{base.name}-drop-{block}")
        if partial and not (folder / f"{SELF}.json").exists():
            continue
        data = compare(base, folder, block)
        for a in data:
            a["reviews"] = list(review(a, key))
            reviews.extend(a["reviews"])
        grades = [g for a in data if a["task"] != SELF for g in a["reviews"]]
        main = [a for a in data if a["task"] != SELF]
        answers.extend(data)
        groups = {t: [a for a in data if a["task"] == t] for t in (*LABELS, SELF)}
        for t, rows in groups.items():
            grouped.append(dict(block=block, task=t, **stats(rows),
                                **quality([g for a in rows for g in a["reviews"]])))
        history = sum(a["answer35"] != b["answer35"]
                      for a, b in zip(groups["followup"], groups[SELF], strict=True))
        summary.append(dict(block=block, **stats(main), **quality(grades),
                            **{k+"_correct": sum(g["part"] == label and g["grade35"] == "○"
                                                for g in grades) for k, label in PARTS.items()},
                            **{t+"_changed": sum(a["changed"] for a in rows) for t, rows in groups.items()},
                            history_changed=history, baseline_answer_l2=baseline[block]["relative_l2_pct"],
                            baseline_answer_cosine=baseline[block]["cosine"]))
        if not partial or (folder / "blocks.json").exists():
            layers.extend(layer_diffs(base, folder, block))
    if not summary:
        raise ValueError("No completed deletions")
    fixed = [a for a in answers if a["task"] != SELF]
    per_task = {t: stats([a for a in answers if a["task"] == t]) for t in (*LABELS, SELF)}
    scored = [g for g in reviews if g["task"] != SELF]
    totals = dict(overall=stats(fixed), tasks=per_task, quality=quality(scored),
                  by_part={label: quality([g for g in scored if g["part"] == label])
                           for label in PARTS.values()},
                  self_quality=quality([g for g in reviews if g["task"] == SELF]),
                  median_changed=median(r["changed"] for r in summary),
                  changes_sd=pstdev(r["changed"] for r in summary),
                  history_changed=sum(r["history_changed"] for r in summary))
    case_reviews = [a.pop("reviews") for a in answers]
    annotated = [dict(g, question=a["question"], answer36=a["answer36"], answer35=a["answer35"])
                 for a, grades in zip(answers, case_reviews, strict=True) for g in grades]
    for name, rows in (("summary", summary), ("tasks", grouped), ("answers", fixed),
                       ("quality", annotated),
                       ("followup_self", [a for a in answers if a["task"] == SELF]),
                       ("layer_diffs", layers)):
        if rows:
            write_csv(out / f"{name}.csv", rows)
    save_json(out / "stats.json", dict(**totals, blocks=summary))
    payload = dict(**totals, blocks=summary, questions=read(base, "run")["questions"], labels=LABELS,
                   instructions=read(base, "run")["instructions"], reviews=case_reviews,
                   cases=[[a[k] for k in ("block", "task", "id", "edit_pct", "answer36", "answer35",
                                          "truncated", "tokens35")] for a in answers],
                   layers=[[r["removed"], r["original_block"], round(r["l2_delta_pp"], 3)]
                           for r in layers if r["task"] == "all" and r["segment"] == "question"])
    html = Path(__file__).with_name("drop_report.html").read_text(encoding="utf8")
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    (out / "report.html").write_text(html.replace("__DATA__", encoded), encoding="utf8")
    print(out, totals["overall"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=OUTPUT)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    report(args.baseline, partial=args.partial)
