"""Offline adjacent Qwen3 block distillation. Each stage runs in a fresh process."""
import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path, PureWindowsPath
import platform
import random
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from app_layout import EXPORTS_DIR, PROJECT_DIR, RESOURCES_DIR
from merge_prompts import PROMPTS
from english_questions import QUESTIONS

SOURCE = EXPORTS_DIR / "Qwen3-8B-JA-EN-126414-8bit-ranked"
JOBS = PROJECT_DIR / "results" / "block-merge"
STAGES = ("prepare", "baseline", "train", "export", "compare")
GIB = 1024 ** 3
SEED = 126414
ANSWER_LIMIT = 40
AUGMENT_DEFAULTS = dict(target=10000, noise_pct=5.0, random_pct=10.0)


def read(path):
    return json.loads(path.read_bytes())


def write(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8")
    tmp.replace(path)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def info(msg):
    print(msg, flush=True)


def progress(stage, done, total, note=""):
    info(f"[{stage}] {done}/{total} {note}")


def settings(model=SOURCE, data=PROMPTS, first=1, last=2, epochs=1, batch=4,
             lr=1e-5, length=256, limit=0, device="auto", target=0, noise_pct=5.0, random_pct=10.0):
    model = Path(model).expanduser().resolve()
    data = Path(data).expanduser().resolve()
    c = read(model / "config.json")
    q = c.get("quantization", {})
    if (c.get("model_type") != "qwen3" or q.get("bits") != 8 or q.get("group_size") != 128
            or q.get("mode", "affine") != "affine" or c.get("tie_word_embeddings")
            or c.get("attention_bias") or c.get("use_sliding_window")
            or any(x != "full_attention" for x in c.get("layer_types") or [])):
        raise ValueError("Qwen3 MLX affine 8bit（group 128、全層 full attention）を指定してください。")
    if not 0 <= first < last < c["num_hidden_layers"]:
        raise ValueError(f'0〜{c["num_hidden_layers"]-1} の範囲で、開始 < 終了にしてください。')
    if not (1 <= epochs and 1 <= batch <= 32 and 0 < lr <= .001
            and 8 <= length <= min(4096, c["max_position_embeddings"]) and limit >= 0):
        raise ValueError("件数・最大長・バッチ・学習率・エポックの値を確認してください。")
    if device not in ("auto", "cuda", "mps", "cpu"):
        raise ValueError("device must be auto, cuda, mps or cpu")
    if not isinstance(target, int) or target < 0 or not 0 <= random_pct <= 100 or not 0 < noise_pct <= 100:
        raise ValueError("訓練目標は0以上の整数、ランダム率は0〜100%、ノイズ強度は0より大きく100%以下です。")
    if not data.is_file():
        raise FileNotFoundError(data)
    files = {p.name: [p.stat().st_size, p.stat().st_mtime_ns] for p in model.glob("model*.safetensors")}
    if not files:
        raise ValueError("モデルの重みが見つかりません。")
    cfg = dict(version=1, model=str(model), data=str(data), first=first, last=last, epochs=epochs,
                batch=batch, lr=lr, length=length, limit=limit, device=device, seed=SEED, shards=files,
                data_hash=sha(data), hashes={n: sha(model/n) for n in (
                    "config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors.index.json")})
    if target:
        cfg.update(version=2, target=target, noise_pct=noise_pct, random_pct=random_pct)
    return cfg


def read_job(job):
    """Resolve moved trial data without modifying the original job or its hash."""
    cfg = read(job / "job.json")
    # Paths in earlier jobs may be absolute macOS or Windows paths.
    def parts(key):
        return PureWindowsPath(cfg[key]).parts

    data = parts("data")
    if data and (data[-1] == "batch-v1.jsonl" or data[-2:-1] == ("resources",)):
        moved = RESOURCES_DIR / data[-1]
        if moved.is_file() and sha(moved) == cfg["data_hash"]:
            cfg["data"] = str(moved)
    if "model" in cfg:
        model = parts("model")
        if model[-3:-1] == ("models", "exports"):
            moved = EXPORTS_DIR / model[-1]
            if (moved / "config.json").is_file():
                cfg["model"] = str(moved)
    return cfg


def create_job(options, name):
    if not re.fullmatch(r"[\w.-]+", name) or name.startswith(".") or name.endswith("."):
        raise ValueError("保存名には英数字・日本語・ハイフン・下線を使用してください。")
    job = JOBS / name
    cfg = settings(**options)
    if (EXPORTS_DIR / name).exists():
        raise FileExistsError("保存先が存在します。別の保存名にしてください。")
    if job.exists():
        if not (job / "job.json").is_file() or read_job(job) != cfg:
            raise ValueError("同名の実験と設定が異なります。保存名を変更してください。")
    else:
        job.mkdir(parents=True)
        write(job / "job.json", cfg)
    return job


def device_for(cfg):
    import torch
    dev = cfg["device"]
    if dev == "auto":
        dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    return torch.device(dev)


def check_stop(job):
    if (job / "stop").exists():
        info("中断しました。同じ設定・保存名で再開できます。")
        raise SystemExit(20)


def check_space(path, size):
    free = shutil.disk_usage(path).free
    if free < size + GIB:
        raise OSError(f"空き不足。{path} に約 {size/GIB+1:.1f} GiB 必要、空き {free/GIB:.1f} GiB")


def encode(cfg, tokenizer):
    # Keep the evaluation sentences out of both training and validation.
    normalize = lambda s: " ".join(s.split()).casefold()
    seen = {normalize(json.loads(line)["sentence"]) for line in
            (RESOURCES_DIR / "block_questions.jsonl").read_text(encoding="utf8").splitlines() if line.strip()}
    rows = []
    patterns = {}
    pool = {}
    is_v2 = Path(cfg["data"]) == QUESTIONS
    skipped = 0
    with open(cfg["data"], encoding="utf-8-sig") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            r = json.loads(line)
            if any(not isinstance(r.get(k), str) or not r[k].strip() for k in ("instruction", "source")):
                raise ValueError(f"{i}行目の instruction / source が不正です。")
            source = normalize(r["source"])
            if source in seen:
                skipped += 1
                continue
            text = r["instruction"].strip() + "\n\n" + r["source"].strip()
            ids = tokenizer.apply_chat_template([dict(role="user", content=text)],
                        tokenize=True, add_generation_prompt=True, enable_thinking=False)
            if r.get("answer"):
                ids += tokenizer.encode(r["answer"].strip(), add_special_tokens=False) + [tokenizer.eos_token_id]
            if len(ids) > cfg["length"]:
                skipped += 1
                continue
            rows.append((i, ids))
            if is_v2:
                if r["split"] == "holdout":
                    pool[i] = (r["pattern"], r["task"])
            elif Path(cfg["data"]) == PROMPTS:
                patterns[i] = r["pattern"]
            seen.add(source)
            if len(rows) == cfg["limit"]:
                break
    if len(rows) < 2:
        raise ValueError("利用できる別々の英文が2件以上必要です。最大長・件数を確認してください。")
    random.Random(SEED).shuffle(rows)
    info(f"採用 {len(rows)} 件、除外 {skipped} 件（評価英文・重複・長さ超過）")
    if is_v2:
        # Use the same small, diverse subset for local MSE and both generations.
        # Other variants of those templates stay out of training and augmentation.
        train_rows = [r for r in rows if r[0] not in pool]
        candidates = [r for r in rows if r[0] in pool]
        if not candidates or not train_rows:
            raise ValueError("訓練・検証の両方が必要です。元件数上限か最大長を増やしてください。")
        selected = []
        used_patterns, used_tasks = {}, {}
        while candidates and len(selected) < ANSWER_LIMIT:
            def priority(row):
                pattern, task = pool[row[0]]
                return used_patterns.get(pattern, 0), used_tasks.get(task, 0)
            pick = min(candidates, key=priority)
            candidates.remove(pick)
            selected.append(pick)
            pattern, task = pool[pick[0]]
            used_patterns[pattern] = used_patterns.get(pattern, 0) + 1
            used_tasks[task] = used_tasks.get(task, 0) + 1
        info(f"検証対象 {len(selected)} 問・{len(used_patterns)} 文型 ｜ 同じ文型の予備 {len(candidates)} 件は訓練・検証とも不使用")
        return selected + train_rows, len(selected)
    # Keep all variants of a built-in template on the same side of the split.
    # Legacy and custom files retain their original seeded row split.
    families = sorted(set(patterns.values()))
    if len(families) >= 2:
        held_out = set(random.Random(SEED).sample(families, max(1, len(families)//20)))
        rows.sort(key=lambda row: patterns[row[0]] not in held_out)
        nval = sum(p in held_out for p in patterns.values())
    else:
        nval = max(1, len(rows)//20)
    return rows, nval


@dataclass
class TrainingPlan:
    pad_token_id: int
    rows: list
    nval: int
    tokens: int
    dim: int
    required: int
    extras: list


def augmentation_plan(cfg, train_rows):
    """Cycle through shuffled training anchors, without ever using a validation line."""
    count = max(0, cfg.get("target", 0) - len(train_rows))
    if not count:
        return []
    rng = random.Random(cfg["seed"])
    nrandom = round(count * cfg["random_pct"] / 100)
    kinds = ["random"] * nrandom + ["noise"] * (count - nrandom)
    rng.shuffle(kinds)
    anchors = list(train_rows)
    extras = []
    for i, kind in enumerate(kinds):
        if i % len(anchors) == 0:
            rng.shuffle(anchors)
        line, ids = anchors[i % len(anchors)]
        extras.append(dict(line=line, tokens=len(ids), kind=kind, seed=cfg["seed"] + i,
                           file=f"aug-{i:07}.safetensors"))
    return extras


def storage_sizes(cfg, config):
    """FP16 decoder bytes and an upper estimate for the remaining packed shards."""
    dim = config["hidden_size"]
    heads = config["num_attention_heads"]
    head_dim = config.get("head_dim") or dim // heads
    params = dim * (2 * head_dim * (heads + config["num_key_value_heads"])
                    + 3 * config["intermediate_size"] + 2) + 2 * head_dim
    # Every removed 8-bit parameter saves at least one byte, excluding scales/biases.
    packed = sum(x[0] for x in cfg["shards"].values()) - params * (cfg["last"] - cfg["first"])
    return 2 * params, packed + 64 * 1024**2


def plan(cfg):
    from transformers import AutoTokenizer
    model = Path(cfg["model"])
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, fix_mistral_regex=False)
    rows, nval = encode(cfg, tokenizer)
    extras = augmentation_plan(cfg, rows[nval:])
    ntrain = len(rows) - nval + len(extras)
    if cfg.get("target"):
        nrandom = sum(r["kind"] == "random" for r in extras)
        info(f"訓練内訳　元の入力 {len(rows)-nval} ・ ノイズ付き {len(extras)-nrandom} ・ ランダム {nrandom}")
    steps = math.ceil(ntrain / cfg["batch"])
    epochs = cfg["epochs"]
    info(f"訓練 {ntrain} 件・内部出力の検証 {nval} 件 ｜ 1周 {steps} 回 × {epochs} 周 ＝ 合計 {steps*epochs} 回更新")
    count = min(nval, ANSWER_LIMIT)
    info(f"回答比較は同じ {count} 問 ｜ 元モデル {count} 回答 ＋ 統合後 {count} 回答 ＝ 計 {2*count} 回答")
    tokens = sum(len(ids) for _, ids in rows)
    config = read(model / "config.json")
    dim = config["hidden_size"]
    size = dim * 4 * tokens
    extra_tokens = sum(r["tokens"] for r in extras)
    temporary = dim * 2 * extra_tokens
    info(f"最長 {max(len(ids) for _, ids in rows)} トークン ｜ キャッシュ {tokens+extra_tokens:,} tokens / {(size+temporary)/GIB:.2f} GiB")
    layer_bytes, export_bytes = storage_sizes(cfg, config)
    statistics = max(len(ids) for _, ids in rows) * dim * 8 if extras else 0
    # Preserve a GiB of reserve via check_space, plus a margin for cache headers.
    required = size + statistics + 64 * 1024**2 + max(
        export_bytes + 2 * layer_bytes, temporary + 13 * layer_bytes)
    if extras:
        # During training two AdamW checkpoints can coexist at an atomic replace.
        # Synthetic targets are temporary and are released before model export.
        info(f"追加分の教師出力 {temporary/GIB:.2f} GiB は学習完了後に解放します。")
    return TrainingPlan(tokenizer.pad_token_id, rows, nval, tokens+extra_tokens, dim, required, extras)


def load_layer(model, index):
    from safetensors import safe_open
    prefix = f"model.layers.{index}."
    files = read(model / "model.safetensors.index.json")["weight_map"]
    tensors = {}
    for file in {v for k, v in files.items() if k.startswith(prefix)}:
        if Path(file).name != file:
            raise ValueError("Invalid shard path")
        with safe_open(str(model / file), framework="pt") as f:
            for key in f.keys():
                if key.startswith(prefix):
                    tensors[key[len(prefix):]] = f.get_tensor(key)
    return tensors


def unpack(tensors):
    import torch
    params = {}
    for key, w in tensors.items():
        if not key.endswith(".weight"):
            continue
        if w.dtype == torch.uint32:
            group = w.view(torch.uint8).unflatten(-1, (-1, 128))
            scale = tensors[key[:-6]+"scales"].float().unsqueeze(-1)
            bias = tensors[key[:-6]+"biases"].float().unsqueeze(-1)
            w = torch.addcmul(bias, scale, group.float()).flatten(1)
        params[key] = w.half().contiguous()
    return params


def save_tensors(path, tensors, metadata=None):
    from safetensors.torch import save_file
    tmp = path.with_suffix(".tmp")
    save_file(tensors, str(tmp), metadata=metadata)
    tmp.replace(path)


def teacher(cfg, device):
    import torch
    folder = Path(cfg["model"])
    first, last = cfg["first"], cfg["last"]
    if device.type == "mps" and platform.machine() == "arm64":
        import mlx.core as mx
        from mlx_lm.models.base import create_attention_mask
        from mlx_lm.utils import load_model
        import numpy as np
        model, _ = load_model(folder, lazy=True)
        net = model.model
        net.layers = net.layers[:last + 1]
        mx.set_cache_limit(512 * 1024**2)

        def capture(ids=None, *, hidden=None):
            if hidden is None:
                h = net.embed_tokens(mx.array(ids, dtype=mx.int32))
            else:
                h = mx.array(hidden.numpy()).astype(net.layers[first].input_layernorm.weight.dtype)
            mask = create_attention_mask(h, None)
            for i in range(0 if hidden is None else first, last+1):
                if i == first:
                    x = h
                h = net.layers[i](h, mask, cache=None)
            if hidden is not None:
                return torch.from_numpy(np.array(h.astype(mx.float16)))
            return tuple(torch.from_numpy(np.array(v.astype(mx.float16))) for v in (x, h))
    else:
        from qwen8_chat import load_packed_torch
        net = load_packed_torch(folder, read(folder / "config.json"), device).model
        net.layers = net.layers[:last + 1]

        @torch.inference_mode()
        def capture(ids=None, *, hidden=None):
            if hidden is None:
                h = net.embed_tokens(torch.tensor(ids, device=device))
            else:
                h = hidden.to(device=device, dtype=net.layers[first].input_layernorm.weight.dtype)
            pos = torch.arange(h.size(1), device=device)[None]
            rope = net.rotary_emb(h, pos)
            # SDPA uses the layer's causal flag with no cache or left padding.
            for i in range(0 if hidden is None else first, last+1):
                if i == first:
                    x = h
                h = net.layers[i](h, position_ids=pos, position_embeddings=rope, attention_mask=None, use_cache=False)
            if hidden is not None:
                return h.cpu().half()
            return x.cpu().half(), h.cpu().half()
    return capture


def fit_random_distribution(cache, train_rows):
    """Fit position-wise feature statistics exclusively from real training activations."""
    import torch
    from safetensors import safe_open
    length = max(r["tokens"] for r in train_rows)
    total = None
    count = torch.zeros(length, 1, dtype=torch.float64)
    for i, record in enumerate(train_rows):
        if i % 64 == 0:
            check_stop(cache.parent)
        with safe_open(str(cache / record["file"]), framework="pt") as f:
            x = f.get_tensor("x").double()
        if total is None:
            total = torch.zeros(length, x.shape[1], dtype=torch.float64)
            squares = torch.zeros_like(total)
        total[:len(x)] += x
        squares[:len(x)].addcmul_(x, x)
        count[:len(x)] += 1
    mean = total.div_(count)
    std = squares.div_(count).sub_(mean.square()).clamp_min_(0).sqrt_()
    # Give even constant chat-prefix features a small random spread.
    floor = (std.square().mean(dim=1, keepdim=True).sqrt() * .01).clamp_min_(1e-4)
    save_tensors(cache / "distribution.safetensors",
                 {"mean": mean.float(), "std": torch.maximum(std, floor).float()})


def synthetic_input(cache, record):
    """The seed, training anchor and noise level encode the entire FP16 input."""
    import torch
    from safetensors import safe_open
    generator = torch.Generator(device="cpu").manual_seed(record["seed"])
    if record["kind"] == "random":
        n = record["tokens"]
        with safe_open(str(cache / "distribution.safetensors"), framework="pt") as f:
            center = f.get_tensor("mean")[:n]
            scale = f.get_tensor("std")[:n]
    else:
        with safe_open(str(cache / f"{record['line']:07}.safetensors"), framework="pt") as f:
            center = f.get_tensor("x").float()
        scale = center.square().mean(dim=-1, keepdim=True).sqrt() * (record["noise_pct"] / 100)
    z = torch.randn(center.shape, generator=generator, dtype=torch.float32)
    x = center + z * scale * record.get("spread", 1.)
    return x.half().contiguous()


def input_hash(x):
    return hashlib.sha256(x.numpy().tobytes()).hexdigest()


def prepare_extras(job, cfg, extras, capture):
    import torch
    from torch.nn.utils.rnn import pad_sequence
    from safetensors import safe_open
    cache = job / "cache"
    for start in range(0, len(extras), cfg["batch"]):
        check_stop(job)
        chunk = extras[start:start+cfg["batch"]]
        pending = []
        for r in chunk:
            r["noise_pct"] = cfg["noise_pct"]
            x = synthetic_input(cache, r)
            if not torch.isfinite(x).all():
                raise ArithmeticError("拡張入力がFP16の範囲を超えました。")
            r["input_sha256"] = input_hash(x)
            path = cache / r["file"]
            if path.exists():
                with safe_open(str(path), framework="pt") as f:
                    if (f.metadata() or {}).get("input_sha256") == r["input_sha256"]:
                        continue
            pending.append((r, x))
        if pending:
            y = capture(hidden=pad_sequence([x for _, x in pending], batch_first=True))
            for i, (r, x) in enumerate(pending):
                target = y[i, :len(x)].clone()
                for attempt in range(1, 6):
                    if torch.isfinite(target).all():
                        break
                    check_stop(job)
                    r["spread"] = 0.5 ** attempt
                    x = synthetic_input(cache, r)
                    r["input_sha256"] = input_hash(x)
                    target = capture(hidden=x[None])[0].clone()
                if not torch.isfinite(target).all() or not torch.isfinite(x).all():
                    raise ArithmeticError("拡張入力に対する教師出力がFP16の範囲を超えました。")
                save_tensors(cache/r["file"], {"y": target}, metadata={"input_sha256": r["input_sha256"]})
        for r in chunk:
            r["sha256"] = sha(cache / r["file"])
        progress("拡張教師データ", start+len(chunk), len(extras))


def prepare(job, cfg):
    import torch
    model = Path(cfg["model"])
    cache = job / "cache"
    cache.mkdir(exist_ok=True)
    if (job / "ready.json").exists():
        info("教師データ作成済み")
        return
    schedule = plan(cfg)
    rows, nval = schedule.rows, schedule.nval
    # Weights and checkpoints peak during training, not during the export.
    reusable = sum(p.stat().st_size for p in cache.glob("*.safetensors"))
    check_space(job, schedule.required - reusable)
    save_tensors(job / "initial.safetensors", unpack(load_layer(model, cfg["first"])))
    device = device_for(cfg)
    info(f"教師 {device} ・ Block {cfg['first']} 入力 → Block {cfg['last']} 出力")
    capture = teacher(cfg, device)
    entries = []
    for start in range(0, len(rows), cfg["batch"]):
        check_stop(job)
        chunk = rows[start:start+cfg["batch"]]
        length = max(len(ids) for _, ids in chunk)
        # Right padding cannot affect any earlier real token in causal attention.
        padded = [ids + [schedule.pad_token_id] * (length - len(ids)) for _, ids in chunk]
        paths = [cache / f"{i:07}.safetensors" for i, _ in chunk]
        if not all(p.exists() for p in paths):
            x, y = capture(padded)
            for j, ((_, ids), path) in enumerate(zip(chunk, paths)):
                a, b = x[j,:len(ids)].clone(), y[j,:len(ids)].clone()
                if not torch.isfinite(a).all() or not torch.isfinite(b).all():
                    raise ArithmeticError("FP16の範囲を超えた教師データがあります。")
                save_tensors(path, {"x": a, "y": b, "ids": torch.tensor(ids, dtype=torch.int32)})
        for path, (i, ids) in zip(paths, chunk):
            entries.append(dict(file=path.name, line=i, tokens=len(ids), sha256=sha(path)))
        progress("教師データ", len(entries), len(rows))
    if any(r["kind"] == "random" for r in schedule.extras):
        info("訓練用入力からランダム生成用の平均と標準偏差を計算します。")
        fit_random_distribution(cache, entries[nval:])
    prepare_extras(job, cfg, schedule.extras, capture)
    train_rows = entries[nval:] + schedule.extras
    write(job / "ready.json", dict(train=train_rows, validation=entries[:nval],
                                   tokens=schedule.tokens, hidden_size=schedule.dim, initial=sha(job/"initial.safetensors")))
    info(f"教師データを保存。訓練 {len(train_rows)} 件、検証 {nval} 件")


def student(cfg, device, weights):
    import torch
    from transformers import Qwen3Config
    from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3RotaryEmbedding
    c = read(Path(cfg["model"]) / "config.json")
    for k in ("quantization", "quantization_config"):
        c.pop(k, None)
    c = Qwen3Config.from_dict(c, attn_implementation="sdpa")
    with torch.device("meta"):
        layer = Qwen3DecoderLayer(c, cfg["first"])
    layer.load_state_dict(weights, assign=True, strict=True)
    layer.to(device=device, dtype=torch.float16)
    return layer, Qwen3RotaryEmbedding(c, device=device)


def batches(job, records, batch, device):
    import torch
    from safetensors.torch import load_file
    from torch.nn.utils.rnn import pad_sequence
    for i in range(0, len(records), batch):
        parts = records[i:i+batch]
        tensors = [load_file(str(job / "cache" / r["file"])) for r in parts]
        for data, record in zip(tensors, parts):
            if "input_sha256" in record:
                data["x"] = synthetic_input(job / "cache", record)
                if input_hash(data["x"]) != record["input_sha256"]:
                    raise ValueError("拡張入力が教師データ作成時と一致しません。実行環境を確認してください。")
        sizes = torch.tensor([r["tokens"] for r in parts], device=device)
        x, y = (pad_sequence([r[k] for r in tensors], batch_first=True).to(device) for k in ("x", "y"))
        positions = torch.arange(x.shape[1], device=device)[None]
        valid = positions < sizes[:, None]
        yield x, y, positions, valid


def loss_for(layer, rotary, batch):
    import torch
    x, y, pos, valid = batch
    # Right padding is strictly in the future for every scored token.
    length = x.shape[1]
    mask = torch.full((length, length), -math.inf, dtype=x.dtype, device=x.device).triu_(1)[None, None]
    pred = layer(x, attention_mask=mask, position_ids=pos, position_embeddings=rotary(x, pos),
                 use_cache=False)
    mse = (pred.float() - y.float()).square().mean(dim=-1)
    return mse.masked_fill(~valid, 0).sum() / valid.sum()


def validate(job, cfg, ready, device, layer, rotary):
    import torch
    layer.eval()
    total, count = 0., 0
    with torch.no_grad():
        for batch in batches(job, ready["validation"], cfg["batch"], device):
            size = batch[-1].sum().item()
            total += loss_for(layer, rotary, batch).item() * size
            count += size
    result = total / count
    if not math.isfinite(result):
        raise ArithmeticError("検証で非有限値が発生しました。学習率を下げてください。")
    return result


def release_temporary_targets(job, ready):
    if not any("input_sha256" in r for r in ready["train"]):
        return
    if sha(job / "student.safetensors") != read(job / "trained.json")["sha256"]:
        raise ValueError("学習済み重みのハッシュが一致しません。")
    for r in ready["train"]:
        if "input_sha256" in r and re.fullmatch(r"aug-[0-9]+\.safetensors", r["file"]):
            (job / "cache" / r["file"]).unlink(missing_ok=True)
    info("学習済み重みを確認し、追加分の一時キャッシュを解放しました。")


def train(job, cfg):
    import torch
    from safetensors.torch import load_file
    ready = read(job / "ready.json")
    if (job / "trained.json").exists():
        release_temporary_targets(job, ready)
        info("FP16学習済み")
        return
    initial = job / "initial.safetensors"
    if sha(initial) != ready["initial"]:
        raise ValueError("初期重みが一致しません。")
    info("キャッシュの完全性を確認しています。")
    for r in ready["train"] + ready["validation"]:
        if sha(job / "cache" / r["file"]) != r["sha256"]:
            raise ValueError(f"キャッシュが破損しています。{r['file']}")
    device = device_for(cfg)
    check_stop(job)
    layer, rotary = student(cfg, device, load_file(str(initial)))
    # FP16 network and gradients, FP32 optimizer states and master weights.
    params = list(layer.parameters())
    master = [p.detach().float().requires_grad_() for p in params]
    optim = torch.optim.AdamW(master, lr=cfg["lr"], weight_decay=0, foreach=False)
    nsteps = math.ceil(len(ready["train"]) / cfg["batch"])
    ckpt = job / "resume.pt"
    info(f"学生のみ {device} / FP16 / {sum(p.numel() for p in params):,} パラメーター")
    step, scale = 0, 128.
    if ckpt.exists():
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        with torch.no_grad():
            for p, m, w in zip(params, master, state["weights"], strict=True):
                m.copy_(w)
                p.copy_(m)
        optim.load_state_dict(state["optimizer"])
        step, scale, log = state["step"], state["scale"], state["log"]
        del state
    else:
        log = [{"step": 0, "validation_mse": validate(job, cfg, ready, device, layer, rotary)}]
    info(f"開始ステップ {step} / 初期検証 MSE {log[0]['validation_mse']:.8g}")

    def checkpoint():
        tmp = ckpt.with_suffix(".tmp")
        torch.save(dict(weights=[p.detach() for p in master], optimizer=optim.state_dict(),
                        step=step, scale=scale, log=log), tmp)
        tmp.replace(ckpt)

    for epoch in range(step // nsteps, cfg["epochs"]):
        order = ready["train"].copy()
        random.Random(cfg["seed"] + epoch).shuffle(order)
        layer.train()
        start = step % nsteps * cfg["batch"]
        for batch in batches(job, order[start:], cfg["batch"], device):
            if (job / "stop").exists():
                checkpoint()
                check_stop(job)
            while True:
                layer.zero_grad(set_to_none=True)
                optim.zero_grad(set_to_none=True)
                loss = loss_for(layer, rotary, batch)
                if not torch.isfinite(loss).item():
                    raise ArithmeticError("MSEが非有限です。学習率を下げてください。")
                (loss * scale).backward()
                for p, m in zip(params, master):
                    m.grad = p.grad.float().div_(scale)
                    p.grad = None
                norm = torch.nn.utils.clip_grad_norm_(master, 1., foreach=False)
                if torch.isfinite(norm).item():
                    break
                scale /= 2
                if scale < 1 / 128:
                    raise ArithmeticError("FP16勾配が非有限です。")
            optim.step()
            with torch.no_grad():
                for p, m in zip(params, master):
                    p.copy_(m)
            step += 1
            progress("FP16学習", step, nsteps*cfg["epochs"], f"MSE {loss.item():.7g}")
            if step % 100 == 0 and step % nsteps:
                checkpoint()
        val = validate(job, cfg, ready, device, layer, rotary)
        log.append(dict(step=step, validation_mse=val))
        info(f"Epoch {epoch+1} / 検証 MSE {val:.8g}")
        if epoch+1 < cfg["epochs"]:
            checkpoint()
    path = job / "student.safetensors"
    save_tensors(path, {k: v.cpu().contiguous() for k, v in layer.state_dict().items()})
    write(job / "trained.json", dict(log=log, sha256=sha(path), device=str(device)))
    if ckpt.exists():
        ckpt.unlink()
    release_temporary_targets(job, ready)
    info("FP16学習を完了しました。")



def pack(weights, original):
    import torch
    from compression.weights import quantize
    packed = {}
    for name, w in weights.items():
        if not torch.isfinite(w).all():
            raise ArithmeticError(f"{name} に非有限値があります。")
        if w.ndim == 1:
            packed[name] = w.to(original[name].dtype)
        else:
            codes, scales, biases = quantize(w.float())
            packed[name] = codes
            for suffix, v in (("scales", scales), ("biases", biases)):
                k = name[:-6] + suffix
                packed[k] = v.to(original[k].dtype)
    if packed.keys() != original.keys() or any(
            packed[k].shape != w.shape or packed[k].dtype != w.dtype for k, w in original.items()):
        raise ValueError("再量子化後のパラメーター形式に不整合があります。")
    return packed


def merged_config(config, first, last):
    cfg = dict(config)
    count = cfg["num_hidden_layers"] - (last - first)
    cfg["num_hidden_layers"] = count
    if "max_window_layers" in cfg:
        cfg["max_window_layers"] = min(count, cfg["max_window_layers"])
    if cfg.get("layer_types"):
        cfg["layer_types"] = cfg["layer_types"][:first+1] + cfg["layer_types"][last+1:]
    return cfg


def mapped_key(key, first, last):
    m = re.match(r"model\.layers\.(\d+)\.(.+)", key)
    if not m:
        return key
    index = int(m[1])
    if first < index <= last:
        return None
    index = index if index <= first else index - (last-first)
    return f"model.layers.{index}.{m[2]}"


def write_model(folder, stage, first, last, packed):
    from safetensors import safe_open
    from safetensors.torch import save_file
    config = merged_config(read(folder / "config.json"), first, last)
    index = read(folder / "model.safetensors.index.json")["weight_map"]
    output = {}
    prefix = f"model.layers.{first}."
    total = 0
    shards = sorted(folder.glob("model*.safetensors"))
    for i, path in enumerate(shards, 1):
        with safe_open(str(path), framework="pt") as src:
            chunk = {}
            for k in src.keys():
                if index.get(k) != path.name:
                    raise ValueError(f"重みインデックスの不一致 {k}")
                key = mapped_key(k, first, last)
                if key is None:
                    continue
                if key in output:
                    raise ValueError(f"重複した重み {key}")
                value = packed[k[len(prefix):]] if k.startswith(prefix) else src.get_tensor(k)
                chunk[key] = value
                total += value.nbytes
                output[key] = path.name
            if chunk:
                save_file(chunk, str(stage / path.name), metadata={"format": "mlx"})
            del chunk
        progress("8bit保存", i, len(shards))
    expected = set(mapped_key(k, first, last) for k in index) - {None}
    suffixes = {k[len(prefix):] for k in index if k.startswith(prefix)}
    actual = {k for k in output if k.startswith("model.layers.")}
    if set(output) != expected or actual != {f"model.layers.{i}.{s}" for s in suffixes
                                             for i in range(config["num_hidden_layers"])}:
        raise ValueError("統合後の層番号または重みが不完全です。")
    for path in folder.iterdir():
        if path.is_file() and (path.name in ("LICENSE", "merges.txt", "chat_template.jinja")
                               or path.suffix == ".json" and path.name not in (
                                   "config.json", "model.safetensors.index.json", "merge_info.json")):
            shutil.copyfile(path, stage / path.name)
    write(stage / "config.json", config)
    write(stage / "model.safetensors.index.json", dict(metadata={"total_size":total}, weight_map=output))
    return total


def export(job, cfg):
    import torch
    from safetensors.torch import load_file
    folder = Path(cfg["model"])
    path = job / "student.safetensors"
    trained = read(job / "trained.json")
    if trained["sha256"] != sha(path):
        raise ValueError("学習済み重みのハッシュが一致しません。")
    first, last = cfg["first"], cfg["last"]
    dest = EXPORTS_DIR / job.name
    check_space(EXPORTS_DIR, storage_sizes(cfg, read(folder / "config.json"))[1])
    info("学習済みBlockを affine 8bit に再量子化しています。")
    packed = pack(load_file(str(path)), load_layer(folder, first))
    check_stop(job)
    with TemporaryDirectory(prefix=".merge-", dir=EXPORTS_DIR) as tmp:
        stage = Path(tmp) / "model"
        stage.mkdir()
        total = write_model(folder, stage, first, last, packed)
        check_stop(job)
        # Re-read from the actual output so the metric includes on-disk quantization.
        saved = load_layer(stage, first)
        if any(not torch.equal(v, saved[k]) for k, v in packed.items()):
            raise ValueError("保存した統合層が一致しません。")
        cpu = torch.device("cpu")
        layer, rotary = student(cfg, cpu, unpack(saved))
        mse = validate(job, cfg, read(job / "ready.json"), cpu, layer, rotary)
        info(f"8bit検証 MSE {mse:.8g}")
        write(stage / "merge_info.json", dict(source=folder.name, first=first, last=last,
              trained=trained, quantized_validation_mse=mse, data_hash=cfg["data_hash"],
              augmentation={k: cfg[k] for k in AUGMENT_DEFAULTS if k in cfg},
              batch=cfg["batch"], epochs=cfg["epochs"], lr=cfg["lr"], seed=cfg["seed"]))
        if dest.exists():
            raise FileExistsError(dest)
        stage.rename(dest)
    write(job / "exported.json", dict(folder=str(dest), bytes=total, validation_mse=mse))
    info(f"保存完了 {dest}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--job", type=Path)
    mode.add_argument("--preview", action="store_true", help="Read options from stdin and estimate training without loading weights")
    p.add_argument("--stage", choices=(*STAGES, "all"), default="all")
    args = p.parse_args()
    if args.preview:
        try:
            required = plan(settings(**json.load(sys.stdin))).required
            free = shutil.disk_usage(PROJECT_DIR).free
            info(f"新規実験の必要空き容量 約 {required/GIB+1:.2f} GiB ｜ 現在 {free/GIB:.2f} GiB"
                 + ("（空き不足）" if free < required + GIB else ""))
        except Exception as err:
            sys.exit(str(err))
        return
    job = JOBS / args.job.name
    cfg = read_job(job)
    if args.stage == "all":
        for stage in STAGES:
            check_stop(job)
            subprocess.run([sys.executable, "-u", __file__, "--job", job.name, "--stage", stage], check=True)
        return
    import torch
    torch.set_num_threads(min(6, torch.get_num_threads()))
    check_stop(job)
    if args.stage in ("baseline", "compare"):
        from merge_validation import answer_stage
        answer_stage(job, cfg, merged=args.stage == "compare")
        return
    current = settings(**{k: cfg[k] for k in ("model", "data", "first", "last", "epochs",
                                            "batch", "lr", "length", "limit", "device", *AUGMENT_DEFAULTS) if k in cfg})
    if current != cfg:
        raise ValueError("入力データまたはモデルが変更されました。新しい実験名で開始してください。")
    if (EXPORTS_DIR / job.name).exists():
        raise FileExistsError("出力先がすでにあります。")
    if args.stage == "prepare":
        prepare(job, cfg)
    elif args.stage == "train":
        train(job, cfg)
    else:
        export(job, cfg)


if __name__ == "__main__":
    main()
