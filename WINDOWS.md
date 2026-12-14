# Windows での起動

1. GitHub からこのリポジトリを取得し、書き込み可能な場所に置きます。ZIP で取得した場合は「すべて展開」します。
2. Mac から必要なデータをコピーします。例えば `D:\QwenData` の直下に `models`、`resources`、`vocabulary` を配置します。アプリとデータは別のドライブにも置けます。
3. Python 3.12 の64ビット版を Tcl/Tk と Python Launcher 込みでインストールします。GPU 利用時は NVIDIA ドライバーも確認してください。
4. リポジトリ直下の `setup-windows.cmd` を実行します。初回はネット接続が必要です。アプリ内の `.venv` に [PyTorch 2.9.1 の CUDA 12.8 版](https://pytorch.org/get-started/previous-versions/) と必要なライブラリを入れます。最後の GPU 名を確認します。CUDA が使えない場合はドライバーと PyTorch の組み合わせを確認してください。
5. `start.cmd` を実行して、手順2の例なら `D:\QwenData` を選択します。「チャット」「ブロック統合蒸留」「8bit モデルを書き出す」から操作を選びます。

## 転送するデータ

| 目的 | 選択するフォルダからの相対パス |
| --- | --- |
| チャット | `models\exports\モデル名\` を丸ごとコピー |
| 統合蒸留 | 対象の `models\exports\モデル名\` と `resources\` |
| 語彙削減 | `models\source\qwen3-8B\mlx-8bit\` または `transformers\` と `vocabulary\qwen3_en_ja_token_importance_ranked.csv` |
| 保存済みの比較結果 | 任意で `results\`。HTML はブラウザで閲覧可能 |

学習には新しいモデル本体とキャッシュの空き容量が必要です。「学習量を確認」で見積もりを表示できます。再開時には入力のハッシュ、重みのサイズと更新日時などを検査します。別の PC へのコピーで更新日時が変わった場合は新しい保存名で実験を開始してください。

## コマンドから語彙を削減する

リポジトリ直下の PowerShell で以下を実行します。

```powershell
.\.venv\Scripts\python.exe runtime\export_qwen8.py --data-dir "D:\QwenData" --vocab-size 60000
```
