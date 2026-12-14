# Qwen3の専門辞書を作成する

Qwen3の元のトークナイザーを辞書Aとし、指定された20文字体系に属する文字を含む語彙を取り除いて辞書Bを作ります。判定には、ByteLevel BPEの語彙をUTF-8に戻した文字のUnicode `Script` を使います。削除された語彙を使うBPE結合も除外し、残った結合の優先順位を維持します。

基本の256バイトとチャット用の追加トークンを保持します。削除対象の文字もバイトに分割して入力・復号できるため、日本語・英語専用の文字制限にはなりません。日本語と他言語で共有される漢字やラテン文字も語彙に残ります。

## 作成方法

[8bit モデルの書き出し](../README.md#8bitモデルの書き出し) では、既定で CSV の順位に沿って語彙を選びます。上記の文字体系に基づく方法を単独で試す場合は、プロジェクト直下で次を実行します。出力は辞書と対応表のみです。

```bash
.venv/bin/python runtime/build_dictionary.py --source ../data/models/source/qwen3-8B/mlx-8bit --out ../data/vocabulary/script-filtered
```

## 出力

| ファイル | 内容 |
| --- | --- |
| `tokenizer.json`、`tokenizer_config.json` | BPE結合ルールと追加トークンのIDを更新した辞書B。Transformersの `AutoTokenizer.from_pretrained()` に出力フォルダを渡して使えます。 |
| `vocab.json`、`merges.txt` | 基本語彙のIDとBPE結合ルール。 |
| `token_id_map.json` | 双方向のID対応表、辞書A・BのSHA-256、削除件数。複数の除外対象文字体系を含むトークンは、文字体系別の件数でそれぞれに数えます。 |

辞書Aに `chat_template.jinja` や `special_tokens_map.json` があれば、辞書Bにもコピーします。

## モデルの行との対応

`a_to_b[旧ID]` は新IDを表し、削除した行は `null` です。`b_to_a[新ID]` は元モデルから選ぶ行番号です。[書き出し処理](../runtime/export_qwen8.py) はこの順序で Embedding と LM Head を縮小し、モデル設定の語彙数と特殊トークン ID も更新します。統合蒸留では選択したモデルの辞書をそのまま使います。
