"""Prune Qwen3-8B vocabulary and write a standalone affine 8-bit MLX checkpoint."""

import argparse
import csv
from functools import partial
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
import unicodedata

from tokenizers import Tokenizer
import torch

from app_layout import RANKING_CSV
from workspace import Workspace
from build_dictionary import build, write_json
from compression import corpus as corpus_selection
from compression.ranking import ranked_selector
from compression.weights import GROUP, write_weights


def read_json(path):
    return json.loads(path.read_bytes())


def write_tokenizer(source, stage, corpus, size, rows, *, ranking=None):
    original = Tokenizer.from_file(str(source / "tokenizer.json"))
    extra = original.get_vocab_size() - original.get_vocab_size(with_added_tokens=False)
    if corpus is not None:
        if ranking is not None:
            raise ValueError("ranking と corpus は同時に指定できません。")
        frequencies, digest = corpus_selection.token_counts(corpus, original)
        selector = partial(corpus_selection.select_vocab, budget=size - extra, frequencies=frequencies)
    else:
        selector = ranked_selector(ranking or RANKING_CSV, original, size - extra)
    build(source, stage, select_vocab=selector, model_rows=rows)
    mapping = read_json(stage / "token_id_map.json")
    reduced = Tokenizer.from_file(str(stage / "tokenizer.json"))
    if len(mapping["b_to_a"]) != size or reduced.get_vocab_size() != size:
        raise ValueError("出力語彙数が指定値と一致しません。")
    for old, token in original.get_added_tokens_decoder().items():
        new = reduced.token_to_id(token.content)
        if new is None or mapping["b_to_a"][new] != old:
            raise ValueError(f"追加トークンの変換に失敗しました。 {token.content}")
    for text in ("I’ve been here.\n日本語・英語　𠮷 👩‍💻", "cafe\u0301\t123.45%", "<|im_start|>user\n訳して<|im_end|>"):
        encoded = reduced.encode(text, add_special_tokens=False)
        if reduced.decode(encoded.ids, skip_special_tokens=False) != unicodedata.normalize("NFC", text):
            raise ValueError(f"Tokenizerの復元に失敗しました。 {text}")
    if corpus is not None:
        mapping["corpus_sha256"] = digest
        write_json(stage / "token_id_map.json", mapping)
    return mapping, reduced


def write_configs(source, stage, config, mapping, tokenizer):
    generation_path = source / "generation_config.json"
    generation = read_json(generation_path) if generation_path.exists() else {}
    ids = mapping["a_to_b"]

    def convert(old):
        if isinstance(old, list):
            return [convert(i) for i in old]
        if not 0 <= old < len(ids) or ids[old] is None:
            raise ValueError(f"特殊トークン {old} を変換できません。")
        return ids[old]

    for settings in (config, generation):
        for key, value in settings.items():
            if value is not None and (key.endswith("_token_id") or key in (
                    "suppress_tokens", "begin_suppress_tokens", "bad_words_ids")):
                settings[key] = convert(value)
    pad = tokenizer.token_to_id("<|endoftext|>")
    stop = tokenizer.token_to_id("<|im_end|>")
    if None in (pad, stop) or config["eos_token_id"] != stop:
        raise ValueError("Qwen3の終了トークンを確認してください。")
    config["pad_token_id"] = pad
    generation.update(bos_token_id=config["bos_token_id"], pad_token_id=pad, eos_token_id=[stop, pad])
    config["vocab_size"] = len(mapping["b_to_a"])
    quant = {"bits": 8, "group_size": GROUP}
    config.update(quantization=quant, quantization_config=quant)
    write_json(stage / "config.json", config)
    write_json(stage / "generation_config.json", generation)


def export(source, destination, corpus, size, *, ranking=None):
    if destination.exists() or destination.is_symlink() or source.resolve() in destination.resolve().parents:
        raise ValueError("元モデルの外にある新しい出力先を指定してください。")
    config = read_json(source / "config.json")
    if (config["model_type"] != "qwen3" or config["hidden_size"] != 4096
            or config["num_hidden_layers"] != 36 or config["tie_word_embeddings"]):
        raise ValueError("Qwen3-8Bを指定してください。")
    quant = config.get("quantization") or config.get("quantization_config")
    if quant and quant not in ({"bits": 8, "group_size": GROUP},
                               {"bits": 8, "group_size": GROUP, "mode": "affine"}):
        raise ValueError("MLX affine 8bit・group 128 またはHF非量子化版を指定してください。")
    rows = config["vocab_size"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp) / "model"
        mapping, tokenizer = write_tokenizer(source, stage, corpus, size, rows, ranking=ranking)
        write_configs(source, stage, config, mapping, tokenizer)
        print(f"語彙 {mapping['token_count_a']:,} → {size:,} / 削減パラメータ {(rows-size)*8192:,}", flush=True)
        total = write_weights(source, stage, torch.tensor(mapping["b_to_a"]), rows, bool(quant))
        if (source / "LICENSE").is_file():
            copyfile(source / "LICENSE", stage / "LICENSE")
        stage.rename(destination)
    print(f"{total / 2**30:.3f} GiB  {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="JSON settings (relative paths resolve beside the JSON)")
    parser.add_argument("--data-dir", type=Path, help="Folder containing models and vocabulary")
    parser.add_argument("--source", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--ranking", type=Path, help="Token ranking CSV (default: data/vocabulary)")
    mode.add_argument("--corpus", type=Path, help="Use legacy corpus frequency selection")
    parser.add_argument("--vocab-size", type=int)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    try:
        settings = read_json(args.config) if args.config else {}
        if not isinstance(settings, dict) or settings.keys() - {"source", "out", "ranking", "corpus", "vocab_size"}:
            parser.error("設定できる項目は source, out, ranking, corpus, vocab_size です。")
        if args.ranking or args.corpus:
            settings.pop("ranking", None)
            settings.pop("corpus", None)
        for name in ("source", "out", "ranking", "corpus"):
            if getattr(args, name) is None and name in settings:
                if not isinstance(settings[name], str) or not settings[name].strip():
                    parser.error(f"{name} にパスを指定してください。")
                setattr(args, name, args.config.parent / settings[name])
        size = args.vocab_size if args.vocab_size is not None else settings.get("vocab_size", 50000)
        if type(size) is not int:
            parser.error("vocab_size は整数で指定してください。")
        workspace = Workspace.resolve(args.data_dir)
        if args.data_dir:
            workspace.validate()
        source = args.source or workspace.source()
        if not args.corpus and not args.ranking:
            args.ranking = workspace.ranking
        suffix = "" if args.corpus else "-ranked"
        target = args.out or workspace.exports / f"Qwen3-8B-JA-EN-{size}-8bit{suffix}"
        print(f"語彙選定  {args.corpus or args.ranking or RANKING_CSV}", flush=True)
        export(source, target, args.corpus, size, ranking=args.ranking)
    except (OSError, ValueError, RuntimeError, csv.Error) as error:
        parser.exit(1, f"{error}\n")
