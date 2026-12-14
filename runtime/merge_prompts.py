"""Generate deterministic question-only prompts for Qwen3 block distillation."""
import json
import random
import re

from app_layout import RESOURCES_DIR

PROMPTS = RESOURCES_DIR / "merge-prompts.jsonl"

# Each sentence marks a phrase for focused questions. Slots are matched within a topic.
TOPICS = RESOURCES_DIR / "merge-topics.json"

TASKS = {
    "translation": (
        "自然な日本語に訳してください。訳文だけでお願いします。", "これ、和訳して。", "読みやすい日本語にしてください。",
        "直訳と自然な訳を一つずつ示して。", "原文のニュアンスを残して日本語に訳して。", "英語から日本語に翻訳してください。"),
    "grammar": (
        "訳は不要です。文法を日本語で説明して。", "主語と動詞を示して文の構造を説明してください。", "英文法のポイントを一つ教えて。",
        "時制とその意味を日本語で説明して。", "英語初心者にもわかるように構文を解説して。", "意味のまとまりに区切り、文法上の役割を教えて。"),
    "both": (
        "日本語訳と文法解説をお願いします。", "まず訳して、次に構文を解説して。", "和訳と、間違えやすい文法のポイントを教えて。",
        "自然な日本語にしてから、動詞の形と意味を説明してください。", "訳と解説を分けて書いて。", "英文の意味と文法を中学生向けに説明して。"),
    "focus": (
        "「{}」のところをもう少し詳しく説明して。", "ここで「{}」はどう訳せばいい？", "「{}」を使った別の例文とその和訳をください。",
        "この文の「{}」の働きがまだわかりません。", "「{}」に注目して文の意味を説明してください。", "「{}」のニュアンスを簡単に教えて。"),
}


def examples():
    rng = random.Random(126414)
    patterns = []
    for topic, (choices, lines) in json.loads(TOPICS.read_bytes()).items():
        for i, template in enumerate(lines.splitlines()):
            variants = choices.split("|")
            rng.shuffle(variants)
            patterns.append((f"{topic}-{i+1:02}", template, variants))
    # One variant of every pattern before repeating any, with balanced task counts.
    for variant in range(10):
        group = []
        for i, (pattern, template, choices) in enumerate(patterns):
            task = tuple(TASKS)[(i + variant) % len(TASKS)]
            text = template.format(choices[variant])
            focus, = re.findall(r"\[(.+?)\]", text)
            group.append(dict(pattern=pattern, task=task, instruction=rng.choice(TASKS[task]).format(focus),
                              source=text.replace("[", "").replace("]", "")))
        rng.shuffle(group)
        yield from group


if __name__ == "__main__":
    rows = list(examples())
    if len({r["source"].casefold() for r in rows}) != len(rows):
        raise ValueError("Duplicate source sentence")
    PROMPTS.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                       encoding="utf8", newline="\n")
    print(f"{len(rows)} prompts -> {PROMPTS}")
