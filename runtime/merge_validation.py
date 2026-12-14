"""Generate and retain paired answers for the exact holdout of a merge job."""
from html import escape
import json
from pathlib import Path
import platform
from string import Template
from tempfile import TemporaryDirectory

from block_questions import fingerprint, generate
from english_questions import LABELS
from merge_blocks import ANSWER_LIMIT, EXPORTS_DIR, check_stop, info, progress, read, sha, write
from qwen8_chat import MAX_NEW

REPORT = Path("validation") / "comparison.html"
OPTIONS = dict(thinking=False, decoding="greedy", max_new_tokens=MAX_NEW)
# MLX schedules up to 12 active sequences, filling completed slots as it goes.
BATCH = 24


def questions(cfg, lines):
    path = Path(cfg["data"])
    if sha(path) != cfg["data_hash"]:
        raise ValueError("元のJSONLが変更されています。実験時のファイルに戻してください。")
    wanted = set(lines)
    selected = {}
    with path.open(encoding="utf-8-sig") as stream:
        for i, text in enumerate(stream, 1):
            if i in wanted:
                row = json.loads(text)
                # Never include training answers in the generation prompt.
                selected[i] = dict(line=i, instruction=row["instruction"].strip(), source=row["source"].strip(),
                                   task=str(row.get("task") or "other"))
    return [selected[i] for i in lines]


def make_generator(folder, cfg):
    # Never hold both full models in memory. Each side runs in its own process.
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True, fix_mistral_regex=False)
    limit = read(folder / "config.json")["max_position_embeddings"]
    use_mlx = (platform.system() == "Darwin" and platform.machine() == "arm64"
               and cfg["device"] in ("auto", "mps"))
    if use_mlx:
        import mlx.core as mx
        from mlx_lm.utils import load_model
        mx.set_cache_limit(256 * 1024**2)
        model, _ = load_model(folder)
    else:
        from merge_blocks import device_for
        from qwen8_chat import load_packed_torch, torch_tokens
        device = device_for(cfg)
        model = load_packed_torch(folder, read(folder / "config.json"), device)

    def infer(batch, cancel, save):
        for row in batch:
            text = row["instruction"] + "\n\n" + row["source"]
            ids = tokenizer.apply_chat_template([dict(role="user", content=text)], tokenize=True,
                                                add_generation_prompt=True, enable_thinking=False)
            if "prompt_ids" in row and row["prompt_ids"] != ids:
                raise ValueError("元モデルと統合モデルの入力IDが異なります。")
            if len(ids) + MAX_NEW > limit:
                raise ValueError(f'{row["line"]}行目の入力と回答の合計がコンテキスト長を超えます。')
            row.update(prompt_ids=ids, answer_ids=[])
        if use_mlx:
            generate(model, tokenizer, batch, allow_empty=True, check_cancel=cancel, on_answer=save)
        else:
            for row in batch:
                row["finish"] = "length"
                for token in torch_tokens(model, row["prompt_ids"], device, max_new=MAX_NEW):
                    cancel()
                    if token in (tokenizer.eos_token_id, tokenizer.pad_token_id):
                        row["finish"] = "stop"
                        break
                    row["answer_ids"].append(token)
                row["answer"] = tokenizer.decode(row["answer_ids"], skip_special_tokens=True,
                                                 clean_up_tokenization_spaces=False).strip()
                save(row)
    return infer, BATCH if use_mlx else 1


def reconstructed_generator(job, cfg, tmp):
    """Build the same 8bit weights without restoring a deleted export."""
    from safetensors.torch import load_file
    from merge_blocks import check_space, load_layer, pack, write_model
    source = Path(cfg["model"])
    trained = job / "student.safetensors"
    if sha(trained) != read(job / "trained.json")["sha256"]:
        raise ValueError("学習済みの統合層が変更されています。")
    check_space(tmp, sum(size for size, _ in cfg["shards"].values()))
    info("保存モデルがないため、実験記録から一時的に8bitモデルを再構成します。")
    packed = pack(load_file(str(trained)), load_layer(source, cfg["first"]))
    size = write_model(source, tmp, cfg["first"], cfg["last"], packed)
    if size != read(job / "exported.json")["bytes"]:
        raise ValueError("再構成したモデルのサイズが実験記録と一致しません。")
    del packed
    check_stop(job)
    return make_generator(tmp, cfg)


def answer_stage(job, cfg, merged=False):
    ready = read(job / "ready.json")
    lines = [r["line"] for r in ready["validation"]]
    if (not lines or len(set(lines)) != len(lines)
            or not set(lines).isdisjoint(r["line"] for r in ready["train"])):
        raise ValueError("検証行の重複または訓練行との混在があります。")
    directory = job / "validation"
    directory.mkdir(exist_ok=True)
    selection = directory / "selection.json"
    if not selection.exists():
        write(selection, dict(lines=lines[:ANSWER_LIMIT]))
    selected = read(selection)["lines"]
    if (len(selected) != min(ANSWER_LIMIT, len(lines)) or len(set(selected)) != len(selected)
            or not set(selected).issubset(lines)):
        raise ValueError("回答比較の対象と検証行が一致しません。")
    lines = selected
    identity = dict(version=1, job_sha256=sha(job / "job.json"), lines=lines, options=OPTIONS)
    original = directory / "original.json"
    baseline = read(original) if original.exists() else None

    def validate_saved(records):
        # MLX can finish shorter answers first. The persisted subset stays in
        # validation order even if it has holes after an interrupted batch.
        found = {r["line"] for r in records}
        return [r["line"] for r in records] == [i for i in lines if i in found]

    if baseline is not None:
        if baseline["identity"] != identity or not validate_saved(baseline["answers"]):
            raise ValueError("保存済みの元モデル回答が検証データと一致しません。")
    reconstruct = False
    if merged:
        if not baseline or len(baseline["answers"]) != len(lines):
            raise ValueError("先に元モデルの回答を保存してください。")
        folder = EXPORTS_DIR / job.name
        if not (job / "exported.json").exists():
            raise ValueError("先に8bitモデルを書き出してください。")
        if folder.exists():
            meta = read(folder / "merge_info.json")
            if (meta["trained"] != read(job / "trained.json")
                    or any(cfg[k] != meta[k] for k in ("first", "last", "data_hash"))):
                raise ValueError("保存モデルと実験の設定が異なります。")
        else:
            reconstruct = True
            folder = Path(cfg["model"])
        path = directory / "merged.json"
        prompts = [{k: r[k] for k in ("line", "instruction", "source", "task", "prompt_ids")}
                   for r in baseline["answers"]]
        identity = dict(identity, original_sha256=sha(original))
        title = "統合モデル回答"
    else:
        if baseline and len(baseline["answers"]) == len(lines):
            info(f"保存済みの元モデル回答 {len(lines)} 件を再利用します。")
            return
        folder = Path(cfg["model"])
        path = original
        prompts = questions(cfg, lines)
        title = "元モデル回答"

    model = fingerprint(folder)
    if (not merged or reconstruct) and (model["sha256"] != cfg["hashes"] or model["shards"] != cfg["shards"]):
        raise ValueError("元モデルが実験時と異なります。")
    if reconstruct:
        model = dict(model=job.name, reconstructed_from=model, student=read(job / "trained.json")["sha256"])
    result = read(path) if path.exists() else dict(identity=identity, model=model, answers=[])
    answers = result["answers"]
    if result["identity"] != identity or result["model"] != model or not validate_saved(answers):
        raise ValueError("保存済みの回答とモデルまたは検証データが一致しません。")
    if len(answers) < len(lines):
        check_stop(job)
        info(f"{title} ｜ {model['model']} ｜ 思考オフ・貪欲法・最大{MAX_NEW}トークン")
        done = {r["line"]: r for r in answers}
        pending = [r for r in prompts if r["line"] not in done]

        def save(row):
            row["tokens"] = len(row.pop("answer_ids"))
            done[row["line"]] = row
            result["answers"] = [done[i] for i in lines if i in done]
            write(path, result)
            progress(title, len(done), len(lines))

        with TemporaryDirectory(prefix=".validation-", dir=job) as tmp:
            infer, batch_size = (reconstructed_generator(job, cfg, Path(tmp)) if reconstruct
                                 else make_generator(folder, cfg))
            try:
                for start in range(0, len(pending), batch_size):
                    check_stop(job)
                    batch = pending[start:start+batch_size]
                    infer(batch, lambda: check_stop(job), save)
            finally:
                del infer
        if len(done) != len(lines):
            raise ValueError("一部の検証回答が生成されませんでした。")
    if merged:
        render(job, cfg, baseline, result)
    info(f"保存完了 {path}")


def render(job, cfg, original, merged):
    labels = {**LABELS, "translation": "翻訳", "grammar": "文法解説", "both": "翻訳＋解説", "focus": "表現の質問",
              "other": "その他"}

    def column(row, label):
        warning = " ・ 上限で終了" if row["finish"] == "length" else ""
        answer = escape(row["answer"]) or "（空の回答）"
        return (f'<section><h3>{label}<small>{row["tokens"]} tokens{warning}</small></h3>'
                f'<div class="answer">{answer}</div></section>')

    cards, tasks = [], set()
    same = flagged = 0
    for i, (a, b) in enumerate(zip(original["answers"], merged["answers"], strict=True), 1):
        if any(a[k] != b[k] for k in ("line", "instruction", "source", "task", "prompt_ids")):
            raise ValueError("比較対象の質問が一致しません。")
        task = escape(labels.get(a["task"], a["task"]))
        tasks.add(task)
        match = a["answer"] == b["answer"]
        warn = any(r["finish"] == "length" or not r["answer"] or "�" in r["answer"] for r in (a, b))
        same += match
        flagged += warn
        kind, status = ("same", "完全一致") if match else ("diff", "差分あり")
        flag = '<span class="warn">要確認</span>' if warn else ""
        cards.append(f"""<article data-task="{task}" class="{kind} {'flag' if warn else ''}">
<div class="meta">#{i:02}　{task}　·　JSONL {a['line']} 行目 {flag}<b>{status}</b></div>
<h2>{escape(a['source'])}</h2><p>{escape(a['instruction'])}</p>
<div class="pair">{column(a, '元モデル')}{column(b, '統合後の8bitモデル')}</div></article>""")
    template = Template(Path(__file__).with_name("merge_comparison.html").read_text(encoding="utf8"))
    html = template.substitute(total=len(cards), same=same, changed=len(cards)-same, flagged=flagged,
                               first=cfg["first"], last=cfg["last"], source=escape(original["model"]["model"]),
                               dest=escape(job.name) + ("（実験記録から再構成）" if "reconstructed_from" in merged["model"] else ""),
                               max_new=original["identity"]["options"]["max_new_tokens"],
                               tasks="".join(f'<option>{t}</option>' for t in sorted(tasks)), cards="\n".join(cards))
    path = job / REPORT
    tmp = path.with_suffix(".html.tmp")
    tmp.write_text(html, encoding="utf8")
    tmp.replace(path)
    info(f"回答 {len(cards)} 件 ｜ 完全一致 {same} 件 ・ 差分あり {len(cards)-same} 件 ・ 要確認 {flagged} 件")
