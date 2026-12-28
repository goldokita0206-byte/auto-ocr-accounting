# AutoOCR Accounting Pipeline

ローカルの OCR バックエンド（RapidOCR / ONNX Runtime、および Umi-OCR v2.1.5 連携）をベースに、レシート・帳票の読み取りから明細検算、ガードレール処理、仕訳 CSV 出力までを行うプロトタイプです。

## 特徴
- **ローカル完結志向**：外部送信を抑えつつ、OCR 結果の誤字補正（`ocr_typo_dict.json`）や検算・ガードレール（`guardrails.py`）を組み合わせています。
- **Web UI 連携**：ブラウザから確認・操作できる画面（`ai_ocr.html` / `index.html`）を用意しています。
- **バッチ／起動スクリプト同梱**：Windows 環境向けの起動用 `.bat` ファイルから立ち上げられます。

## リポジトリ構成
- `main.py` — エントリポイント／API・サーバ起動処理
- `accounting_pipeline.py` — OCR 結果の整形、検算、会計仕訳パイプライン
- `guardrails.py` — 金額・税区分・欠損などのバリデーション／ガードレール
- `ocr_hybrid.py` — OCR 処理のハイブリッド／フォールバック制御
- `ocr_typo_dict.json` — OCR 誤字補正用の辞書データ
- `ai_ocr.html` — メインの Web UI
- `index.html` — 補助／エントリ用 HTML
- `requirements.txt` — Python 依存パッケージ一覧
- `start.bat` — 基本起動スクリプト（Windows）
- `start_auto_office.bat` — 業務環境向けの起動スクリプト（Windows）
- `AutoOCR_Specification.md` — システム仕様メモ
- `.gitignore` — 仮想環境・バックアップ・出力 CSV 等の除外設定

## セットアップ手順（Windows / PowerShell）

### 1. リポジトリの取得
```powershell
git clone [https://github.com/goldokita0206-byte/auto-ocr-accounting.git](https://github.com/goldokita0206-byte/auto-ocr-accounting.git)
cd auto-ocr-accounting
