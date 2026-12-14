"""Build the second, question-only block-merge corpus without changing version 1."""
from collections import Counter
import json
import random

from app_layout import RESOURCES_DIR
from merge_prompts import PROMPTS

QUESTIONS = RESOURCES_DIR / "merge-prompts-v2.jsonl"
SOURCE = RESOURCES_DIR / "english-questions.txt"
LABELS = {
    "tense": "時制・完了形", "modal": "助動詞・仮定法", "form": "不定詞・動名詞",
    "article": "冠詞・数", "clause": "関係節・複文", "scope": "否定・比較・倒置",
    "edit": "英作文の添削", "contrast": "使い分け", "register": "敬語・語調",
    "reply": "英語での返答", "idiom": "句動詞・慣用句", "sound": "発音・聞き取り",
    "dialogue": "会話の解釈", "email": "英文メール", "reading": "読解・要約",
    "followup": "追加質問", "compose": "和文英訳",
}
NAMES = "Alex Jamie Terry Morgan Robin Casey Sam Lee Taylor Jordan Kai Jun Haru Mei Riley Charlie Ren Yuki Ellis Kim".split()
DAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
TRANSLATE = (
    "直訳調にならないように日本語にして。", "自然な和訳を一つだけ。説明は不要です。",
    "Translate this into natural Japanese. Keep the original tone.",
    "和訳を先に示して、別の訳し方を一つだけ挙げてください。",
)
# Vary what is requested, while keeping intentional errors and pairs clearly identified.
EXTRA = ("", "根拠を原文から引用して。", "説明は日本語で短く。", "中学生向けにお願いします。",
         "似た例文と和訳も一組ください。", "箇条書きでお願いします。")


def examples():
    rng = random.Random(126414)
    old = [json.loads(s) for s in PROMPTS.read_text(encoding="utf8").splitlines()]
    families = sorted({r["pattern"] for r in old})
    held = set(random.Random(126414).sample(families, len(families)//20))
    for row in old:
        row["split"] = "holdout" if row["pattern"] in held else "train"
    # Each pass includes all 160 legacy patterns and two examples of each new pattern.
    passes = [old[i:i+160] for i in range(0, len(old), 160)]
    for block in SOURCE.read_text(encoding="utf8").strip().split("\n\n"):
        header, *frames = block.splitlines()
        name, slots = header.removeprefix("@").split("|")
        values = slots.split(";")
        if len(values) != 20 or len(frames) != 20:
            raise ValueError(f"Expected 20 choices and 20 frames for {name}")
        holdout = rng.randrange(len(frames))
        for i, frame in enumerate(frames):
            task, question, sentence = frame.split("|")
            if task not in LABELS:
                raise ValueError(task)
            rng.shuffle(values)
            for j, value in enumerate(values):
                parts = value.split(",")
                second = parts[-1].capitalize()
                text = sentence.replace("\\n", "\n").format(
                    *parts, upper=parts[0].capitalize(), plural=second, gerund=second,
                    name=rng.choice(NAMES), day=rng.choice(DAYS), num=rng.randrange(12, 49))
                kind, instruction = task, question
                variant = (i + j + 3 * (j // 10)) % 10
                if task in {"tense","modal","form","article","clause","scope","idiom","reading","dialogue","followup"}:
                    if variant in (0, 1):
                        kind, instruction = "translation", rng.choice(TRANSLATE)
                    elif variant in (2, 3):
                        kind, instruction = "both", "まず和訳し、次の質問に答えて。\n" + question
                    elif variant not in (4, 5) and task not in ("reading", "dialogue"):
                        instruction += rng.choice(EXTRA)
                elif task == "reply" and variant in (0, 1):
                    kind, instruction = "register", "この言い方はどんな相手に使える？もっと丁寧な英語にも直して。"
                elif task == "register" and variant in (0, 1):
                    kind, instruction = "reply", "この場面に合う英語の返事を二つ挙げ、ニュアンスを日本語で比べて。"
                passes[j % 10].append(dict(pattern=f"v2-{name}-{i+1:02}", task=kind,
                    instruction=instruction, source=text, split="holdout" if i == holdout else "train"))
    for group in passes:
        rng.shuffle(group)
        yield from group


def build():
    rows = list(examples())
    normalize = lambda s: " ".join(s.split()).casefold()
    seen = set()
    for filename, field in (("block_questions", "sentence"), ("test", "source"), ("validation", "source")):
        for line in (RESOURCES_DIR/f"{filename}.jsonl").read_text(encoding="utf8").splitlines():
            if line.strip():
                seen.add(normalize(json.loads(line)[field]))
    for row in rows:
        key = normalize(row["source"])
        if key in seen:
            raise ValueError(f"Duplicate or evaluation overlap: {row}")
        seen.add(key)
    QUESTIONS.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                         encoding="utf8", newline="\n")
    print(len(rows), "questions", len({r["pattern"] for r in rows}), "patterns")
    print(Counter(r["task"] for r in rows))
    print(Counter(r["split"] for r in rows))


if __name__ == "__main__":
    build()
