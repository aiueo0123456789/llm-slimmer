"""Build a reduced Qwen3 ByteLevel BPE tokenizer and its ID maps."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import regex
from tokenizers import Tokenizer


EXCLUDED_SCRIPTS = (
    "Hangul", "Arabic", "Cyrillic", "Hebrew", "Thai", "Lao", "Khmer", "Myanmar",
    "Devanagari", "Bengali", "Tamil", "Telugu", "Kannada", "Malayalam",
    "Sinhala", "Georgian", "Armenian", "Ethiopic", "Greek", "Tibetan",
)
EXCLUDED_CHARS = regex.compile("|".join(
    rf"(?P<{script}>\p{{Script={script}}})" for script in EXCLUDED_SCRIPTS
))


def bytelevel_alphabet():
    # GPT-2/Qwen ByteLevel maps bytes to printable characters before applying BPE.
    visible = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    alphabet = {chr(byte): byte for byte in visible}
    for index, byte in enumerate(sorted(set(range(256)) - visible)):
        alphabet[chr(256 + index)] = byte
    return alphabet


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n",
                    encoding="utf-8")


def validate_format(tokenizer):
    model = tokenizer["model"]
    pre_tokenizer = tokenizer.get("pre_tokenizer") or {}
    if pre_tokenizer.get("type") == "Sequence":
        pre_tokenizer = pre_tokenizer["pretokenizers"][-1]
    if (
        model["type"] != "BPE"
        or model.get("continuing_subword_prefix")
        or model.get("end_of_word_suffix")
        or model.get("unk_token")
        or model.get("ignore_merges")
        or pre_tokenizer.get("type") != "ByteLevel"
        or (tokenizer.get("decoder") or {}).get("type") != "ByteLevel"
        or (tokenizer.get("post_processor") or {}).get("type") not in (None, "ByteLevel")
    ):
        raise ValueError("Qwen3のByteLevel BPE形式のtokenizer.jsonを指定してください。")


def prune_model(model):
    vocab = model["vocab"]
    alphabet = bytelevel_alphabet()
    if not alphabet.keys() <= vocab.keys():
        raise ValueError("辞書AにByteLevelの基本256バイトが揃っていません。")

    removed = set()
    counts = Counter(dict.fromkeys(EXCLUDED_SCRIPTS, 0))
    for token in vocab:
        # A vocabulary entry can begin or end inside a UTF-8 character.
        # Inspect any complete characters in the entry and keep byte fragments.
        decoded = bytes(alphabet[char] for char in token).decode("utf-8", errors="ignore")
        scripts = {match.lastgroup for match in EXCLUDED_CHARS.finditer(decoded)}
        if scripts:
            removed.add(token)
            counts.update(scripts)

    candidates = []
    for merge in model["merges"]:
        left, right = merge.split(" ") if isinstance(merge, str) else merge
        combined = left + right
        if combined in vocab and combined not in removed:
            candidates.append((left, right, combined))

    # Every merge depends on two shorter entries. Find the entries constructible
    # from bytes, then emit their merges in the original priority order.
    reachable = set(alphabet)
    for left, right, combined in sorted(candidates, key=lambda merge: len(merge[2])):
        if left in reachable and right in reachable:
            reachable.add(combined)
    kept = [token for token in sorted(vocab, key=vocab.__getitem__) if token in reachable]
    merges = [[left, right] for left, right, _ in candidates
              if left in reachable and right in reachable]
    return kept, merges, {
        "removed_by_script": len(removed),
        "removed_unreachable": len(vocab) - len(removed) - len(kept),
        "removed_by_script_counts": dict(counts),
    }


def build(source, destination, *, select_vocab=prune_model, model_rows=None):
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"出力先が既に存在します。別のパスを指定してください。 {destination}")

    source_bytes = (source / "tokenizer.json").read_bytes()
    tokenizer = json.loads(source_bytes)
    config = json.loads((source / "tokenizer_config.json").read_bytes())
    validate_format(tokenizer)
    model = tokenizer["model"]
    added = sorted(tokenizer["added_tokens"], key=lambda item: item["id"])
    original_vocab = model["vocab"]
    vocab_a = original_vocab | {entry["content"]: entry["id"] for entry in added}
    if len(set(vocab_a.values())) != len(vocab_a):
        raise ValueError("辞書Aに重複するトークンIDがあります。")

    kept, merges, counts = select_vocab(model)
    vocab_b = {token: new_id for new_id, token in enumerate(kept)}
    model["vocab"] = vocab_b.copy()
    model["merges"] = merges
    for entry in added:
        content = entry["content"]
        if EXCLUDED_CHARS.search(content) or (content in original_vocab and content not in vocab_b):
            raise ValueError(f"追加トークンに削除対象が含まれます。 {content!r}")
        entry["id"] = vocab_b.setdefault(content, len(vocab_b))
    tokenizer["added_tokens"] = added
    config["added_tokens_decoder"] = {
        str(entry["id"]): {key: value for key, value in entry.items() if key != "id"}
        for entry in added
    }

    if model_rows is not None and model_rows <= max(vocab_a.values()):
        raise ValueError("モデルの行数が元のTokenizerのID範囲と一致しません。")
    a_to_b = [None] * (model_rows or max(vocab_a.values()) + 1)
    b_to_a = [0] * len(vocab_b)
    for token, new_id in vocab_b.items():
        old_id = vocab_a[token]
        a_to_b[old_id] = new_id
        b_to_a[new_id] = old_id
    if tokenizer.get("padding") is not None:
        padding = tokenizer["padding"]
        padding["pad_id"] = vocab_b[padding["pad_token"]]

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp) / "tokenizer"
        stage.mkdir()
        tokenizer_file = stage / "tokenizer.json"
        write_json(tokenizer_file, tokenizer)
        write_json(stage / "tokenizer_config.json", config)
        write_json(stage / "vocab.json", model["vocab"])
        with (stage / "merges.txt").open("w", encoding="utf-8", newline="\n") as file:
            file.write("#version: 0.2\n")
            file.writelines(f"{left} {right}\n" for left, right in merges)
        for filename in ("special_tokens_map.json", "chat_template.jinja"):
            if (source / filename).is_file():
                copyfile(source / filename, stage / filename)

        if Tokenizer.from_file(str(tokenizer_file)).get_vocab() != vocab_b:
            raise ValueError("再読み込みした辞書BのIDが対応表と一致しません。")
        write_json(stage / "token_id_map.json", {
            "version": 1,
            "tokenizer_a_sha256": hashlib.sha256(source_bytes).hexdigest(),
            "tokenizer_b_sha256": hashlib.sha256(tokenizer_file.read_bytes()).hexdigest(),
            "token_count_a": len(vocab_a),
            "token_count_b": len(vocab_b),
            **counts,
            "a_to_b": a_to_b,
            "b_to_a": b_to_a,
        })
        stage.rename(destination)
    return len(vocab_a), len(vocab_b), counts


def main():
    parser = argparse.ArgumentParser(description="Qwen3から指定の文字体系を除いた辞書Bを作ります。")
    parser.add_argument("--source", required=True, type=Path,
                        help="辞書Aのtokenizer.jsonとtokenizer_config.jsonがあるディレクトリ")
    parser.add_argument("--out", required=True, type=Path, help="辞書Bの新規出力ディレクトリ")
    args = parser.parse_args()
    try:
        size_a, size_b, counts = build(args.source, args.out)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"辞書A {size_a:,} → 辞書B {size_b:,} トークン")
    print(f"除外文字を含む語彙 {counts['removed_by_script']:,} 件、"
          f"削除後に構成できない語彙 {counts['removed_unreachable']:,} 件")
    print(f"保存先 {args.out}")


if __name__ == "__main__":
    main()
