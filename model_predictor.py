"""
推論モジュール
学習済みモデルを使用して予測を実行する
"""

import pandas as pd
import numpy as np
from typing import Union
from data_preprocessor import scale_features
from model_trainer import load_model
import warnings
warnings.filterwarnings('ignore')


def predict(model_data: dict, X: pd.DataFrame) -> np.ndarray:
    """
    学習済みモデルを使用して予測を実行する
    
    Args:
        model_data: モデルデータ（load_modelで読み込んだ辞書）
        X: 予測用特徴量データフレーム
        
    Returns:
        予測結果の配列
    """
    model = model_data['model']
    scaler = model_data['scaler']
    feature_names = model_data['feature_names']
    model_type = model_data['model_type']
    
    # 特徴量の順序を確認
    if list(X.columns) != feature_names:
        # 特徴量の順序を揃える
        X = X[feature_names]
        print("特徴量の順序を調整しました")
    
    # スケーリング
    if scaler is not None:
        X_scaled, _ = scale_features(X, scaler_type='standard', fit=False, scaler=scaler)
    else:
        X_scaled = X
    
    # 予測実行
    predictions = model.predict(X_scaled)
    
    return predictions


def predict_proba(model_data: dict, X: pd.DataFrame) -> np.ndarray:
    """
    分類問題の場合、各クラスの確率を予測する
    
    Args:
        model_data: モデルデータ
        X: 予測用特徴量データフレーム
        
    Returns:
        各クラスの確率配列
    """
    if model_data['model_type'] != 'classification':
        raise ValueError("確率予測は分類問題のみ対応しています")
    
    model = model_data['model']
    scaler = model_data['scaler']
    feature_names = model_data['feature_names']
    
    # 特徴量の順序を確認
    if list(X.columns) != feature_names:
        X = X[feature_names]
    
    # スケーリング
    if scaler is not None:
        X_scaled, _ = scale_features(X, scaler_type='standard', fit=False, scaler=scaler)
    else:
        X_scaled = X
    
    # 確率予測
    probabilities = model.predict_proba(X_scaled)
    
    return probabilities


def predict_single(model_data: dict, feature_dict: dict) -> Union[int, float, np.ndarray]:
    """
    単一サンプルの予測を実行する
    
    Args:
        model_data: モデルデータ
        feature_dict: 特徴量の辞書 {特徴量名: 値}
        
    Returns:
        予測結果
    """
    feature_names = model_data['feature_names']
    
    # 辞書からデータフレームを作成
    X = pd.DataFrame([feature_dict])
    
    # 特徴量の順序を揃える
    X = X[feature_names]
    
    # 予測実行
    prediction = predict(model_data, X)
    
    return prediction[0]

