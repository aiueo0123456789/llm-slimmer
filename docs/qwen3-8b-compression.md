# Qwen3-8B 英日翻訳・英文法解説モデルの圧縮設計

2026年12月13日

最初の実験は、元の語彙を維持したまま **36 → 35 Block** にする。同じ位置の単純削除と比べ、蒸留したBlockがモデル全体の品質をどこまで回復するかを測る。16 GiBのCUDA環境では、固定教師からの活性収集、単一Blockの学習、モデル評価を別プロセスにすればメモリ予算に収まる見込みがある。Windowsの対象GPUではまだ実測していない。

## 現在の実装とデータ

- 語彙削減前の重みは `models/source/qwen3-8B/mlx-8bit/` に保存しています。MLX affine 8bit でグループサイズは 128 です。書き出したモデルは `models/exports/` にあります。
- [辞書生成](../runtime/build_dictionary.py) と [語彙の順位付け](../runtime/compression/ranking.py) で ByteLevel BPE の結合を維持し、[重みの変換](../runtime/compression/weights.py) で入力・出力の行を選びます。
- [統合蒸留](../runtime/merge_blocks.py) と [回答比較](../runtime/merge_validation.py) は `resources/` のデータを使います。初回の回答付き 404 件は `batch-v1.jsonl`、質問のみの 1,600 件と 8,000 件は `merge-prompts.jsonl` と `merge-prompts-v2.jsonl` です。
- 以下は初期設計時の検討と試験結果です。現行の設定と実行方法は [操作ガイド](../README.md) を参照してください。

## 構造と圧縮量

固定revision `b968826d9c46dd6066d109eabc6255188de91218` の `Qwen/Qwen3-8B` はDenseのCausal LM。36層、Hidden Size 4,096、MLP中間次元12,288、GQAのQ 32ヘッドとKV 8ヘッド、head dim 128。SiLUゲートMLP、RMSNorm、Q/KのRMSNorm、RoPE（θ=1,000,000）を使う。すべてFull Attentionで、EmbeddingとLM Headは別重み。設定の `max_position_embeddings` は40,960で、公式モデルカードは標準のコンテキストを32,768と記載する。実験は128〜512トークンから始める。[固定revisionのモデル設定](https://huggingface.co/Qwen/Qwen3-8B/blob/b968826d9c46dd6066d109eabc6255188de91218/config.json) · [公式モデルカード](https://huggingface.co/Qwen/Qwen3-8B#model-overview) · [Transformers 4.57.6のQwen3実装](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/qwen3/modeling_qwen3.py)

構成からの計算とPyTorchの `meta` デバイスでの検算が一致した。Blockあたり192,946,432（Attentionの射影41,943,040、MLP 150,994,944、Norm 8,448）。EmbeddingとLM Headは各622,329,856、最終Normは4,096で、合計**8,190,735,360**。実際のTokenizerは151,669 ID（BPE基礎語彙151,643と追加26）。モデルの151,936行との差にあたる267行にはTokenizerのIDが割り当てられていない。公式BF16チェックポイントのインデックスにある16,381,470,720 bytesはこのパラメータ数の2倍と一致する。[公式safetensorsインデックス](https://huggingface.co/Qwen/Qwen3-8B/blob/main/model.safetensors.index.json)

| 構成 | パラメータ数 | BF16テンソル容量 |
| --- | ---: | ---: |
| 36層・151,936行 | 8,190,735,360 | 15.26 GiB |
| 35層・151,936行 | 7,997,788,928 | 14.90 GiB |
| 32層・151,936行 | 7,418,949,632 | 13.82 GiB |
| 28層・151,936行 | 6,647,163,904 | 12.38 GiB |
| 24層・151,936行 | 5,875,378,176 | 10.94 GiB |
| 36層・40,000〜60,000行 | 7,273,755,648〜7,437,595,648 | 13.55〜13.85 GiB |
| 32層・50,000行 | 6,583,889,920 | 12.26 GiB |
| 28層・50,000行 | 5,812,104,192 | 10.83 GiB |
| 24層・50,000行 | 5,040,318,464 | 9.39 GiB |

32層・50,000行で元モデルから約19.6%のパラメータを削減する。同じトークン長なら深さ削減はTransformerの演算とKV Cacheを減らし、語彙削減は主に出力射影とその重みを縮小する。分割が細かくなると処理トークン数が増えるため、実時間の短縮は別途測る。

## 16 GiBでの実行計画

| プロセス | 最初の構成とメモリの根拠 |
| --- | --- |
| 活性収集 | 固定HF教師をNF4でロードし、`eval()`・勾配無効・`use_cache=False`、バッチ1・128/256トークンから開始。Transformer線形層の4-bit本体とBF16のEmbedding/LM Headだけで約5.55 GiB。メタデータ、ロード時の作業領域、CUDAコンテキストは別途必要。INT8は既存経路で計測し、差を品質比較に混ぜないよう採用精度を固定する。通常のBF16教師は重みだけで15.26 GiBなので、全GPU常駐の前提から外す。高精度の参照が必要な場合はCPU実行またはCPUオフロードを測る。 |
| 単一Block学習 | 教師を終了してから、1 BlockをFP32パラメータ、BF16 autocast、FP32 MSE、AdamW（`foreach=False`）で更新。BF16に非対応のGPUではFP16 autocastとGradScalerを候補にする。FP32の重み・勾配・Adamの2モーメントが合計2.88 GiBで、低精度コピー・活性・一時領域が加わる。microbatch 1、128/256トークン、勾配蓄積4〜8を初期値とし、実測後に512へ拡張する。 |
| 書き出しと評価 | 元のBF16 safetensorsから必要な重みを取り出し、レイヤーキーの再採番と差し替えをCPU上で行う。GPU上に元モデルと新モデルを同時に展開する必要はない。新しいHFチェックポイントは別出力先に分割保存し、評価でモデルを1つずつ同じ量子化条件でロードする。 |

NF4/INT8は固定教師の保存・読込精度で、Studentの学習精度は別設定とする。CUDAではGPU名・ドライバ・`torch.version.cuda`・実利用可能なBF16・bitsandbytesの読込を確認し、教師forward、単一Blockの `optimizer.step()`、評価生成でそれぞれピーク確保量、予約量、GPU全体の使用量を記録する。Windows x86-64ではPyTorch 2.9.1のCUDA wheelとbitsandbytes 0.48.2のWindows wheelを利用できる。wheelとGPU/ドライバの組み合わせは対象機で確認する。[PyTorchの公開wheel](https://pytorch.org/get-started/previous-versions/#v291) · [bitsandbytes 0.48.2配布ファイル](https://pypi.org/project/bitsandbytes/0.48.2/#files) · [Transformersの量子化仕様](https://huggingface.co/docs/transformers/en/quantization/bitsandbytes)

`x` と `y` をBF16で保存すると、4,096次元 × 2テンソル × 2 bytesで **16 KiB/トークン**。10万トークンで1.53 GiB、1,000系列 × 256トークンで3.91 GiB。候補選定は集約統計だけを保存し、本学習は選んだ1組の可変長Shardsに限定する。元のBF16重み15.26 GiB、35層の出力14.90 GiB、キャッシュと一時領域が別途必要。このホストで観測した空き容量は約33 GiBなので、全量を一度に作る場合は出力先の空きを確認する。

## 2 Blocks → 1 Block

1. **候補を測る。** 独立した検証セットで全36層のToken単位の入力・出力コサイン類似度を、paddingを除いて翻訳と文法ごとに集計する。35組の隣接境界から数組を絞り、各組で前側と後側を個別にidentityへ置換したときの応答CE増分を測る。この測定は `use_cache=False`。続いて上位2〜3組を同じデータと更新予算で短く蒸留し、未学習の系列でMSEとモデル全体のCEを比較して最初の1組を選ぶ。層番号は0始まりで記録する。[Block Influenceの原論文](https://aclanthology.org/2025.findings-acl.1035/)
2. **教師信号を収集する。** 既存JSONLの指示・英文・参照和文をQwen3のテンプレートで連結する。固定教師のBlock `i` への入力 `x` と `i+1` の直後の出力 `y` を保存する。最初は同じ固定量子化教師から両方を取得し、Block `i` のStudent初期値は元のBF16重みから取る。量子化差が大きければ、同じ `x` を元BF16の固定2 Blockに通して `y` を再生成し、交絡の影響を測る。収集時の教師logitsは不要。既存のTop-K教師ログは活性の代用にならない。
3. **位置とマスクを再現する。** 最初はpaddingなし・packingなしの系列を1件ずつ処理する。`position_ids`、`cache_position`、RoPEのcos/sin、因果マスクをTransformers 4.57.6の親モデルと同じ規則で作る。`past_key_values=None`、`use_cache=False`。メタデータには実トークン長、非連続位置を導入した場合は位置IDも記録する。活性テンソルの収集hookが受け取った引数で未更新Studentを再実行し、教師前側Blockとの同精度再現テストを用意する。NF4教師とBF16 Studentを比較する場合は演算精度による差を別に測る。[Qwen3のDecoderと親モデル](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/qwen3/modeling_qwen3.py)
4. **1 Blockだけを学習する。** 損失は有効位置の `(student(x).float() - y.float()).square().mean()`。学習時は参照回答に加えプロンプト位置も含め、回答位置のMSE・cosineを別集計する。初期の短い試行は `lr=1e-5`、100〜300 optimizer stepsを目安にし、検証MSEと組み込み後のCEを確認する。MSEで回復しない場合に相対MSEやCosine Lossを1条件ずつ比較する。通常のQwen3 Blockに重みを保存し、学習時以外のアダプタ依存を増やさない。
5. **新しいモデルに組み込む。** `i` と `i+1` をStudentで置き換える。続く層のstate_dictキーを詰め、更新済み `num_hidden_layers`、`layer_types`、`max_window_layers` から通常のQwen3を再構築する。Attentionの `layer_idx` が0〜34になること、RoPE設定が元と等しいこと、再読み込み後のprefill/1トークンdecodeでKV Cacheあり・なしのlogitsが許容誤差内で一致することを確認する。旧モデルのKV Cacheは持ち越さない。比較対象は両方向の単純削除と蒸留置換を同じ35層で作る。合格したモデルから重要度を再測定し、32層、その後28層・24層を1組ずつ検証する。[DynamicCacheとレイヤー設定の実装](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/cache_utils.py)

## 40,000〜60,000語彙への削減

1. **元の分割規則を維持する。** 固定revisionのNFC、Split正規表現、ByteLevelの前処理・復号、追加トークンのフラグとチャットテンプレートを引き継ぐ。Qwen3は `byte_fallback=false` のByteLevel BPEで、256個の基本バイトが任意のUTF-8文字列を表す経路になる。256バイトと26追加トークンはすべて保持する。追加トークンには `special=false` の `<think>` なども含まれる。[Hugging Face TokenizersのByteLevel仕様](https://huggingface.co/docs/tokenizers/main/api/python/pre-tokenizers#tokenizers.pre_tokenizers.ByteLevel)
2. **語彙を選定する。** 学習用の英日対訳、英文法解説、技術語や固有名詞を含む日本語テキストから頻度を集計する。英語・日本語・タスクの偏りを重み付けで制御する。候補トークンの生成に必要なBPE mergeの親を再帰的に辿り、依存トークンを語彙予算に数える。保持したmergeは元の優先順位で並べる。60k、50k、40kを試し、言語・タスク別のトークン増加率、長文の尾部、文字・数字・記号の復元率を比較する。CJKを文字体系だけで選別すると、日本語の漢字と中国語の共有部分を扱えない。
3. **IDと重みを一致させる。** `b_to_a[new_id] = old_id` と、旧モデルの全151,936行を範囲にした `a_to_b` を保存し、削除行・未割当行を `null` にする。元Tokenizer、テンプレート、新Tokenizer、コーパスのハッシュと選定設定も保存する。非量子化のEmbeddingとLM Headの行を個別に `b_to_a` 順で選び、設定の語彙サイズと特殊IDを一緒に変更する。公式生成設定のEOS `[151645, 151643]`、BOS、PAD、および存在する追加のID参照設定も変換する。現行の対応表は最大Tokenizer IDまでなので、全行を範囲とする場合はスキーマを更新し既存辞書を読めるようにする。[Qwen3-8Bの生成設定](https://huggingface.co/Qwen/Qwen3-8B/raw/main/generation_config.json)
4. **品質を確認する。** `AutoTokenizer` で保存・再読込し、NFC後の往復、日英混在、改行・空白、結合文字、絵文字、異体字、チャット区切り、全IDの範囲、EOS停止を確認する。元のトークン境界は語彙削減で変わり得るため、教師との位置別KLを使う場合は既存のUTF-8境界照合を活用する。品質補正の初手は新Tokenizerでエンコードした参照回答のCEで、必要に応じてEmbedding/LM Headや少数の層だけを調整する。

## 評価と再開

| 比較・指標 | 実験条件 |
| --- | --- |
| モデルの比較 | 元8B、語彙のみ、Block統合のみ、両方の4条件を同じデータで比較する。Phase 3は前側・後側の単純削除も追加する。量子化ありの比較は全条件で同一設定に揃え、非量子化の元8Bを測れた場合は別に記録する。 |
| データ | 既存5件で動作確認し、品質判定用にタスク・難易度を分けた検証とテストを追加する。各タスクの検証・テストをまず各64〜128件程度から見積もる。学習・頻度集計・候補選定・最終試験を記録し、元英文・言い換え・テンプレート系列で分割する。最終テストは候補確定後に使う。 |
| 応答Loss | 参照回答だけのNLL合計、トークン数、CEをタスク別に集計し、EOSは別項目として記録する。語彙間の比較には同じNFC済み回答のUTF-8バイト数で正規化した `-log2 p / byte` を併記する。モデルの標準分割での測定値なので、生成品質と併せて判断する。応答開始境界・長さ超過・採点できなかったIDを記録し、同じ例で比較する。 |
| 生成品質 | 同じテンプレート、`enable_thinking=False`、停止条件、シード付きデコード設定を使用。翻訳はchrFと原文に対する意味、数字、固有名詞の確認。文法は構文・用法の説明、例の整合性、重大な誤説明を設問別の採点基準で評価する。出力打ち切りと誤り区分を保存する。初回の高速な回帰確認には既存のgreedy評価を使える。[Qwenの生成モード](https://huggingface.co/Qwen/Qwen3-8B#switching-between-thinking-and-non-thinking-mode) · [SacreBLEUのchrF](https://github.com/mjpost/sacreBLEU#chrf--chrf) |
| 速度・容量 | 同じ機器・backend・バッチと固定のウォームアップで、モデルファイルのbytes、CUDAのpeak allocated/reserved、prefill時間、初回トークンまでの時間、decode tokens/sec、文字/sec、応答全体の時間を採る。同一入力テキストでの計測と、入力トークン長を固定した計測の両方を行う。 |
| 採用条件 | 35層モデルが同じ組の単純削除より下流品質を回復し、元8Bからの許容差を翻訳・文法それぞれで満たすことを確認してから次の統合に進む。許容差は検証用ベースラインと必要な品質から事前に決め、差とサンプル数を報告する。 |

設定は外部JSONに置き、モデルとrevision、Tokenizer、データ分割、候補番号、精度、最大長、学習率、seed、出力先を記述する。実験ディレクトリに設定のスナップショット、環境とデータの識別情報、活性shardと完了manifest、Student/optimizerのcheckpointと学習位置、`metrics.json`、`predictions.jsonl`、新旧層の対応表を残す。同じ設定と入力の組み合わせだけを再開対象にして、未完のshardは再生成できるようにする。

## 今回のローカル検証と実装順

- ランダム重みの小型Qwen3でpaddingを含む入力から活性を取得し、SDPAで教師2層の再現、Studentだけの勾配更新、4 → 3層の保存・再読込・生成をCPUで確認した。40ステップ後の学習MSEは `3.49e-4 → 3.05e-6`、保持系列は `3.40e-4 → 3.16e-4`。再読込後のキャッシュあり・なしの末尾logitsの最大絶対差は `2.68e-7`。ランダム重みのため、この数値は実モデルの品質予測に使わない。
- 8Bと同じ寸法のランダム重み1 Blockで、128トークンのBF16 autocast、FP32 MSE、FP32勾配、AdamW更新1回をCPUで確認した。AdamWのモーメント2個の実測は1,543,571,456 bytes。実8B教師からの活性収集、CUDAのピークVRAM、翻訳・文法品質は今後測定する。
- 実際のQwen3 Tokenizerをメモリ内で50,000 IDに再構成する試行を行った。404件から頻度を数え、merge依存を保持して選んだ。未学習の和英混在・複合Unicodeなど9件で元Tokenizerと同じNFC後の文字列に復元できた。計579トークンが660（約14%増）になり、既存の133,287語彙では598だった。少数例の結果なので、採用語彙数の決定には使わない。
- 151,936行の非共有Embedding/LM Headを持つ小型Qwen3で、既存の辞書Bと `reduce_model()` を使った行の切り出しを確認した。両行列の対応と2つのEOS IDの変換を照合し、Transformersで保存・再読込してforwardを実行できた。
- 実装の初手は **Phase 2の共通評価とBlock候補測定**。次に独立した実験用CLIで、1組の活性収集・単一Block学習・書き出しを実装する。対象Windows機で短いCUDA試行を通してから、35層の単純削除と蒸留を比較する。比較が回った段階でPhase 4の60k/50k/40kを実測し、Phase 5の組み合わせに進む。
