"""
機械学習システム - メイン実行スクリプト
学習部分と推論部分を分離した保守性の高いシステム
"""

import pandas as pd
import numpy as np
from data_preprocessor import prepare_data_for_training
from model_trainer import (
    train_random_forest, train_decision_tree, train_logistic_regression,
    evaluate_model, save_model, is_classification_problem
)
from model_predictor import predict, predict_single, load_model
from typing import Union
from convert_data_to_csv import convert_earthquake_data_to_csv
import os

# 再現性のための乱数シード
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)


def train_earthquake_model():
    """
    地震データを用いてモデルを学習する
    """
    print("=" * 60)
    print("機械学習モデル学習プロセス")
    print("=" * 60)
    
    # 1. データ変換（テキスト→CSV）
    # 親ディレクトリのデータファイルを参照
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    input_data_file = os.path.join(base_dir, '2025_1.txt')
    csv_output_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'earthquake_data.csv')
    
    if not os.path.exists(csv_output_file):
        print("\n[ステップ1] データ変換")
        convert_earthquake_data_to_csv(input_data_file, csv_output_file)
    else:
        print("\n[ステップ1] CSVファイルは既に存在します")
    
    # 2. データ準備
    print("\n[ステップ2] データ準備")
    csv_file = csv_output_file
    
    # 目的変数の選択（例: マグニチュードを予測）
    target_column = 'magnitude'
    
    # 特徴量の選択（目的変数以外の数値特徴量）
    X_train, X_test, y_train, y_test, scaler, feature_names = prepare_data_for_training(
        file_path=csv_file,
        target_column=target_column,
        feature_columns=['latitude', 'longitude', 'depth', 'hour', 'day_of_week'],
        handle_missing=True,
        scale_features_flag=True,
        scaler_type='standard',
        test_size=0.2
    )
    
    # 3. モデル学習
    print("\n[ステップ3] モデル学習")
    
    # 問題タイプの判定
    is_classification = is_classification_problem(y_train)
    problem_type = "分類" if is_classification else "回帰"
    print(f"問題タイプ: {problem_type}")
    
    # ランダムフォレストモデルの学習（推奨）
    print("\n--- ランダムフォレストモデル ---")
    model, model_type = train_random_forest(
        X_train, y_train,
        is_classification=is_classification,
        n_estimators=100,
        max_depth=10
    )
    
    # 4. モデル評価
    print("\n[ステップ4] モデル評価")
    metrics = evaluate_model(model, X_test, y_test, model_type, verbose=True)
    
    # 5. モデル保存
    print("\n[ステップ5] モデル保存")
    save_model(
        model=model,
        scaler=scaler,
        feature_names=feature_names,
        model_type=model_type,
        filepath=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'trained_model.pkl')
    )
    
    print("\n" + "=" * 60)
    print("学習プロセス完了")
    print("=" * 60)
    
    return model, scaler, feature_names, model_type


def predict_with_trained_model():
    """
    学習済みモデルを使用して予測を実行する
    """
    print("\n" + "=" * 60)
    print("予測実行プロセス")
    print("=" * 60)
    
    # モデル読み込み
    print("\n[ステップ1] モデル読み込み")
    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'trained_model.pkl')
    model_data = load_model(model_path)
    
    # 予測用データの準備（例）
    print("\n[ステップ2] 予測実行")
    
    # 例1: 単一サンプルの予測
    print("\n--- 単一サンプル予測例 ---")
    sample_features = {
        'latitude': 35.0,
        'longitude': 140.0,
        'depth': 30.0,
        'hour': 12,
        'day_of_week': 3
    }
    
    prediction = predict_single(model_data, sample_features)
    print(f"入力特徴量: {sample_features}")
    print(f"予測結果: {prediction}")
    
    # 例2: 複数サンプルの予測
    print("\n--- 複数サンプル予測例 ---")
    test_data = pd.DataFrame({
        'latitude': [35.0, 36.0, 37.0],
        'longitude': [140.0, 141.0, 142.0],
        'depth': [30.0, 50.0, 20.0],
        'hour': [12, 15, 18],
        'day_of_week': [3, 4, 5]
    })
    
    predictions = predict(model_data, test_data)
    print(f"予測結果: {predictions}")
    
    print("\n" + "=" * 60)
    print("予測プロセス完了")
    print("=" * 60)


def main():
    """
    メイン実行関数
    """
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == 'predict':
        # 推論モード
        model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'trained_model.pkl')
        if not os.path.exists(model_path):
            print("エラー: 学習済みモデルが見つかりません。先に学習を実行してください。")
            return
        predict_with_trained_model()
    else:
        # 学習モード
        train_earthquake_model()
        
        # 学習後、予測も実行
        print("\n")
        predict_with_trained_model()


if __name__ == '__main__':
    main()

