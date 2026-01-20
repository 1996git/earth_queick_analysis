"""
モデル学習モジュール
各種機械学習モデルの学習、評価、保存を担当
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    mean_squared_error, mean_absolute_error, r2_score,
    classification_report, confusion_matrix
)
import joblib
import os
from typing import Union

# 再現性のための乱数シード
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)


def is_classification_problem(y: pd.Series) -> bool:
    """
    分類問題か回帰問題かを判定する
    
    Args:
        y: 目的変数
        
    Returns:
        True: 分類問題, False: 回帰問題
    """
    # データ型とユニーク値の数で判定
    if y.dtype == 'object' or y.dtype.name == 'category':
        return True
    
    unique_values = y.nunique()
    total_values = len(y)
    
    # ユニーク値が少ない、または整数値のみの場合は分類と判定
    if unique_values <= 20 or (y.dtype in ['int64', 'int32'] and unique_values / total_values < 0.1):
        return True
    
    return False


def train_random_forest(X_train: pd.DataFrame, y_train: pd.Series, 
                       is_classification: bool = None, **kwargs) -> tuple:
    """
    ランダムフォレストモデルを学習する
    
    モデル選定理由:
    - 非線形な関係性を捉えやすい
    - 特徴量の重要度を取得可能
    - 過学習に比較的強い
    - 分類・回帰の両方に対応
    
    Args:
        X_train: 学習用特徴量
        y_train: 学習用目的変数
        is_classification: 分類問題かどうか（Noneの場合は自動判定）
        **kwargs: モデルのハイパーパラメータ
        
    Returns:
        (学習済みモデル, モデルタイプ)
    """
    if is_classification is None:
        is_classification = is_classification_problem(y_train)
    
    default_params = {
        'n_estimators': 100,
        'max_depth': 10,
        'min_samples_split': 5,
        'min_samples_leaf': 2,
        'random_state': RANDOM_SEED
    }
    default_params.update(kwargs)
    
    if is_classification:
        model = RandomForestClassifier(**default_params)
    else:
        model = RandomForestRegressor(**default_params)
    
    model.fit(X_train, y_train)
    model_type = 'classification' if is_classification else 'regression'
    
    print(f"ランダムフォレストモデル学習完了 ({model_type})")
    return model, model_type


def train_decision_tree(X_train: pd.DataFrame, y_train: pd.Series,
                        is_classification: bool = None, **kwargs) -> tuple:
    """
    決定木モデルを学習する
    
    モデル選定理由:
    - 解釈が容易（可視化可能）
    - 非線形な関係性を捉えられる
    - 計算コストが低い
    
    Args:
        X_train: 学習用特徴量
        y_train: 学習用目的変数
        is_classification: 分類問題かどうか（Noneの場合は自動判定）
        **kwargs: モデルのハイパーパラメータ
        
    Returns:
        (学習済みモデル, モデルタイプ)
    """
    if is_classification is None:
        is_classification = is_classification_problem(y_train)
    
    default_params = {
        'max_depth': 10,
        'min_samples_split': 5,
        'min_samples_leaf': 2,
        'random_state': RANDOM_SEED
    }
    default_params.update(kwargs)
    
    if is_classification:
        model = DecisionTreeClassifier(**default_params)
    else:
        model = DecisionTreeRegressor(**default_params)
    
    model.fit(X_train, y_train)
    model_type = 'classification' if is_classification else 'regression'
    
    print(f"決定木モデル学習完了 ({model_type})")
    return model, model_type


def train_logistic_regression(X_train: pd.DataFrame, y_train: pd.Series, **kwargs) -> tuple:
    """
    ロジスティック回帰モデルを学習する（分類問題専用）
    
    モデル選定理由:
    - 線形関係を捉えるのに適している
    - 解釈が容易（係数の意味が明確）
    - 計算が高速
    - 確率的な予測が可能
    
    Args:
        X_train: 学習用特徴量
        y_train: 学習用目的変数
        **kwargs: モデルのハイパーパラメータ
        
    Returns:
        (学習済みモデル, モデルタイプ)
    """
    default_params = {
        'max_iter': 1000,
        'random_state': RANDOM_SEED,
        'solver': 'lbfgs'
    }
    default_params.update(kwargs)
    
    model = LogisticRegression(**default_params)
    model.fit(X_train, y_train)
    
    print("ロジスティック回帰モデル学習完了 (classification)")
    return model, 'classification'


def evaluate_model(model, X_test: pd.DataFrame, y_test: pd.Series, 
                  model_type: str, verbose: bool = True) -> dict:
    """
    モデルの評価を行う
    
    Args:
        model: 学習済みモデル
        X_test: テスト用特徴量
        y_test: テスト用目的変数
        model_type: モデルタイプ ('classification' or 'regression')
        verbose: 詳細な結果を表示するか
        
    Returns:
        評価指標の辞書
    """
    y_pred = model.predict(X_test)
    
    if model_type == 'classification':
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1
        }
        
        if verbose:
            print("\n=== 分類モデル評価結果 ===")
            print(f"正解率 (Accuracy): {accuracy:.4f}")
            print(f"適合率 (Precision): {precision:.4f}")
            print(f"再現率 (Recall): {recall:.4f}")
            print(f"F1スコア: {f1:.4f}")
            print("\n分類レポート:")
            print(classification_report(y_test, y_pred, zero_division=0))
    
    else:  # regression
        mse = mean_squared_error(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)
        
        metrics = {
            'mse': mse,
            'mae': mae,
            'rmse': rmse,
            'r2_score': r2
        }
        
        if verbose:
            print("\n=== 回帰モデル評価結果 ===")
            print(f"平均二乗誤差 (MSE): {mse:.4f}")
            print(f"平均絶対誤差 (MAE): {mae:.4f}")
            print(f"RMSE: {rmse:.4f}")
            print(f"決定係数 (R²): {r2:.4f}")
    
    return metrics


def save_model(model, scaler, feature_names: list, model_type: str, 
              filepath: str = 'trained_model.pkl'):
    """
    学習済みモデルと前処理情報を保存する
    
    Args:
        model: 学習済みモデル
        scaler: スケーラー
        feature_names: 特徴量名のリスト
        model_type: モデルタイプ
        filepath: 保存先ファイルパス
    """
    model_data = {
        'model': model,
        'scaler': scaler,
        'feature_names': feature_names,
        'model_type': model_type
    }
    
    joblib.dump(model_data, filepath)
    print(f"モデルを保存しました: {filepath}")


def load_model(filepath: str = 'trained_model.pkl') -> dict:
    """
    保存されたモデルを読み込む
    
    Args:
        filepath: モデルファイルのパス
        
    Returns:
        モデルデータの辞書
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"モデルファイルが見つかりません: {filepath}")
    
    model_data = joblib.load(filepath)
    print(f"モデルを読み込みました: {filepath}")
    return model_data

