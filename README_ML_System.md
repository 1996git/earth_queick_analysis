# 機械学習予測システム

## 概要
過去データから将来の値/カテゴリを予測する機械学習システムです。
学習部分と推論部分を分離し、保守性と再現性を確保しています。

## システム構成

### モジュール構成
- **data_preprocessor.py**: データ読み込み、前処理（欠損値処理、スケーリング、データ分割）
- **model_trainer.py**: モデル学習、評価、保存
- **model_predictor.py**: 学習済みモデルを使用した予測実行
- **convert_data_to_csv.py**: 地震データをCSV形式に変換
- **practice4.py**: メイン実行スクリプト

## 機能

### 必須機能
✅ データ読み込み機能（CSV形式）
✅ 前処理機能（欠損値処理、スケーリング）
✅ 学習データ/検証データ分割
✅ モデル学習機能
✅ モデル評価機能
✅ 予測実行機能

### 対応モデル
- **ランダムフォレスト**（推奨）
  - 非線形な関係性を捉えやすい
  - 特徴量の重要度を取得可能
  - 過学習に比較的強い
  - 分類・回帰の両方に対応

- **決定木**
  - 解釈が容易（可視化可能）
  - 非線形な関係性を捉えられる
  - 計算コストが低い

- **ロジスティック回帰**（分類専用）
  - 線形関係を捉えるのに適している
  - 解釈が容易
  - 計算が高速
  - 確率的な予測が可能

## フォルダ構造
```
ml_system/
├── data_preprocessor.py      # データ前処理モジュール
├── model_trainer.py          # モデル学習モジュール
├── model_predictor.py         # 推論モジュール
├── convert_data_to_csv.py    # データ変換スクリプト
├── practice4.py              # メイン実行スクリプト
└── README_ML_System.md        # このファイル

../2025_1.txt                 # 元のデータファイル（親ディレクトリ）
```

## 使用方法

### 1. 学習モード
```bash
cd ml_system
python practice4.py
```

### 2. 推論モード（学習済みモデルを使用）
```bash
cd ml_system
python practice4.py predict
```

### 3. データ変換のみ実行
```bash
cd ml_system
python convert_data_to_csv.py
```

## Web アプリ (Flask) の起動
ローカル上で Web インターフェースを起動して、
時系列予測・クラスタリング・回帰の実行結果を確認できます。

推奨（仮想環境を使う）: PowerShell の例
```powershell
cd ml_system
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
# Flask を直接起動
python webapp.py
# もしくは FLASK_APP を指定して起動
$env:FLASK_APP="webapp.py"; flask run --port 5000
```

注意: `prophet`, `lightgbm`, `xgboost` は環境によってはビルドが必要で、`pip install` で失敗する場合があります。
その場合は `conda` を使うと簡単です（例）:
```bash
conda create -n earth python=3.10
conda activate earth
conda install -c conda-forge prophet lightgbm xgboost
pip install -r requirements.txt
```

本番配備の簡易例（Windows、軽負荷）:
```powershell
pip install waitress
python -m waitress --listen=*:5000 webapp:app
```

### 利用可能なエンドポイント
- `/` : トップページ（各機能へのリンク）
- `/forecast` : Prophet + XGBoost による時系列予測（CSV とプロットを出力）
- `/clustering` : PCA + 階層クラスタリング（散布図・デンドログラム）
- `/regression` : LightGBM による数値予測（モデル・特徴量重要度を出力）

## データ形式

### 入力CSV形式
- 行: 1サンプル
- 列: 説明変数（数値特徴量）+ 目的変数（回帰 or 分類）
- 欠損値・外れ値が含まれる可能性あり

### 現在の実装例（地震データ）
- **説明変数**: latitude, longitude, depth, hour, day_of_week
- **目的変数**: magnitude（マグニチュード）

## 再現性の確保
- 乱数シードを固定（RANDOM_SEED = 42）
- 同じデータで学習すると同じ結果が得られます

## 保守性
- 学習部分と推論部分を完全に分離
- 各処理単位で関数を分離
- 意味のある変数名を使用

## 出力ファイル
- `earthquake_data.csv`: 変換されたCSVデータ
- `trained_model.pkl`: 学習済みモデル（モデル、スケーラー、特徴量名を含む）

## カスタマイズ方法

### 異なるデータセットを使用する場合
1. CSVファイルを準備（説明変数 + 目的変数）
2. `practice4.py`の`train_earthquake_model()`関数内で以下を変更:
   - `target_column`: 目的変数の列名
   - `feature_columns`: 使用する特徴量の列名リスト

### 異なるモデルを使用する場合
`model_trainer.py`の関数を使用:
- `train_random_forest()`: ランダムフォレスト
- `train_decision_tree()`: 決定木
- `train_logistic_regression()`: ロジスティック回帰（分類のみ）

## 必要なライブラリ
```
pandas
numpy
scikit-learn
joblib
```

## 注意事項
- 分類問題か回帰問題かは自動判定されます
- 欠損値は平均値で補完されます
- 特徴量は標準化（StandardScaler）されます

