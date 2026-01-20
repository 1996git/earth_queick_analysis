"""
データ前処理モジュール
データ読み込み、欠損値処理、スケーリング、データ分割を担当
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings('ignore')

# 再現性のための乱数シード
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)


def load_data(file_path: str) -> pd.DataFrame:
    """
    CSVファイルからデータを読み込む
    
    Args:
        file_path: CSVファイルのパス
        
    Returns:
        読み込んだデータフレーム
    """
    try:
        df = pd.read_csv(file_path, encoding='utf-8')
        print(f"データ読み込み完了: {len(df)}行, {len(df.columns)}列")
        return df
    except Exception as e:
        print(f"データ読み込みエラー: {e}")
        raise


def handle_missing_values(df: pd.DataFrame, strategy: str = 'mean') -> pd.DataFrame:
    """
    欠損値を処理する
    
    Args:
        df: データフレーム
        strategy: 欠損値処理戦略 ('mean', 'median', 'most_frequent', 'constant')
        
    Returns:
        欠損値処理後のデータフレーム
    """
    df_processed = df.copy()
    
    # 数値列の欠損値を処理
    numeric_columns = df_processed.select_dtypes(include=[np.number]).columns
    
    if len(numeric_columns) > 0:
        imputer = SimpleImputer(strategy=strategy)
        df_processed[numeric_columns] = imputer.fit_transform(df_processed[numeric_columns])
        print(f"欠損値処理完了: {strategy}戦略を使用")
    
    return df_processed


def scale_features(X: pd.DataFrame, scaler_type: str = 'standard', fit: bool = True, scaler=None):
    """
    特徴量をスケーリングする
    
    Args:
        X: 特徴量データフレーム
        scaler_type: スケーリングタイプ ('standard', 'minmax')
        fit: スケーラーを学習するかどうか
        scaler: 既存のスケーラー（fit=Falseの場合に使用）
        
    Returns:
        スケーリング後のデータとスケーラー
    """
    if scaler_type == 'standard':
        if fit or scaler is None:
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
        else:
            X_scaled = scaler.transform(X)
    elif scaler_type == 'minmax':
        if fit or scaler is None:
            scaler = MinMaxScaler()
            X_scaled = scaler.fit_transform(X)
        else:
            X_scaled = scaler.transform(X)
    else:
        raise ValueError(f"不明なスケーラータイプ: {scaler_type}")
    
    X_scaled_df = pd.DataFrame(X_scaled, columns=X.columns, index=X.index)
    return X_scaled_df, scaler


def split_data(X: pd.DataFrame, y: pd.Series, test_size: float = 0.2, random_state: int = RANDOM_SEED):
    """
    データを学習用と検証用に分割する
    
    Args:
        X: 特徴量データフレーム
        y: 目的変数シリーズ
        test_size: テストデータの割合
        random_state: 乱数シード
        
    Returns:
        X_train, X_test, y_train, y_test
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=None
    )
    print(f"データ分割完了: 学習データ {len(X_train)}件, 検証データ {len(X_test)}件")
    return X_train, X_test, y_train, y_test


def prepare_data_for_training(
    file_path: str,
    target_column: str,
    feature_columns: list = None,
    handle_missing: bool = True,
    scale_features_flag: bool = True,
    scaler_type: str = 'standard',
    test_size: float = 0.2
):
    """
    学習用データの準備を一括で行う
    
    Args:
        file_path: CSVファイルのパス
        target_column: 目的変数の列名
        feature_columns: 使用する特徴量の列名リスト（Noneの場合は目的変数以外を全て使用）
        handle_missing: 欠損値処理を行うか
        scale_features_flag: スケーリングを行うか
        scaler_type: スケーリングタイプ
        test_size: テストデータの割合
        
    Returns:
        X_train, X_test, y_train, y_test, scaler, feature_names
    """
    # データ読み込み
    df = load_data(file_path)
    
    # 特徴量と目的変数の分離
    if feature_columns is None:
        feature_columns = [col for col in df.columns if col != target_column]
    
    X = df[feature_columns].copy()
    y = df[target_column].copy()
    
    # 欠損値処理
    if handle_missing:
        X = handle_missing_values(X, strategy='mean')
    
    # スケーリング
    scaler = None
    if scale_features_flag:
        X, scaler = scale_features(X, scaler_type=scaler_type, fit=True)
    
    # データ分割
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=test_size)
    
    return X_train, X_test, y_train, y_test, scaler, feature_columns

