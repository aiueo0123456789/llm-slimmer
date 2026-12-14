"""Use question-specific, reviewed answer keys only for the recorded prompts and texts."""
import hashlib
import json
import re
from app_layout import RESOURCES_DIR

KEY = RESOURCES_DIR / "block_review.json"


def digest(value):
    return hashlib.sha256(value.encode("utf8")).hexdigest()


def split_parts(task, answer, truncated):
    if task == "both":
        parts = re.split(r"\n\s*解[^：\n]*：\s*", answer, maxsplit=1)
        if len(parts) != 2:
            return {"t": None, "g": None}
        translation = re.sub(r"^�?[訳译]：\s*", "", parts[0]).strip()
        return {"t": translation, "g": None if truncated else parts[1].strip()}
    part = {"translation": "t", "grammar": "g", "followup": "f", "followup_self": "f"}[task]
    return {part: None if truncated or not answer else answer}


PARTS = {"t": "翻訳", "g": "解説", "f": "追加質問"}
# Only these specific reason codes identify the same particular misconception.
SHARED = set("t1a t2a t3a t4a t6a t7a t8a g1b g3b g5c g7b g8a g9a g11a f1b f4a f5a f5b f10a f12a".split())


def load_key(questions):
    data = json.loads(KEY.read_text(encoding="utf8"))
    return data["review"] if questions == data["questions"] else {}


def grade(entry, text):
    if text is None:
        return "—空回答・上限到達・形式不備で採点不可"
    code = entry.get("ratings", {}).get(digest(text))
    if code is None:
        return "？未評価の設問または回答"
    return entry["reasons"][code]


def review(row, key):
    a = split_parts(row["task"], row["answer36"], False)
    b = split_parts(row["task"], row["answer35"], row["truncated"])
    for part in a:
        name = part + str(row["id"])
        entry = key.get(name, {})
        before, after = grade(entry, a[part]), grade(entry, b[part])
        pair = before[0] + after[0]
        if any(c in pair for c in "—？"):
            change = agreement = "判定不可"
        else:
            order = "×△○"
            delta = order.index(pair[1]) - order.index(pair[0])
            change = "改善" if delta > 0 else "悪化" if delta < 0 else "同評価"
            if a[part] == b[part]:
                agreement = "同文"
            elif pair == "○○":
                agreement = "要点一致"
            elif delta:
                agreement = "評価に差"
            elif before == after and name + entry["ratings"][digest(a[part])] in SHARED:
                agreement = "同じ論点・誤り"
            else:
                agreement = "一致は未確認"
        yield dict(block=row["block"], task=row["task"], id=row["id"], topic=row["topic"],
                   part=PARTS[part], grade36=before[0], grade35=after[0], change=change,
                   agreement=agreement, reason36=before[1:], reason35=after[1:],
                   reference=entry.get("reference", ""))


def quality(rows):
    return dict(items=len(rows),
                **{prefix+side: sum(r["grade"+side] == mark for r in rows)
                   for side in ("36", "35") for prefix, mark in
                   (("correct", "○"), ("partial", "△"), ("wrong", "×"), ("unusable", "—"), ("unknown", "？"))},
                improved=sum(r["change"] == "改善" for r in rows),
                worse=sum(r["change"] == "悪化" for r in rows),
                same_grade=sum(r["change"] == "同評価" for r in rows),
                unavailable=sum(r["change"] == "判定不可" for r in rows),
                lost_correct=sum(r["grade36"] == "○" and r["grade35"] in "△×—" for r in rows))
