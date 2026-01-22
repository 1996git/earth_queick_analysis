"""
LightGBM による数値予測（例: magnitude を予測）
 - 学習後にモデルと特徴量重要度プロットを保存
"""
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder
import lightgbm as lgb

from .utils import load_earthquake_data, basic_preprocess


def train_regressor(out_dir: Path = Path('static/plots'), data_path: str = None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # デバッグログファイル
    debug_log = Path(__file__).parent.parent / 'regressor_debug.log'
    
    def log_debug(msg):
        print(msg)
        with open(debug_log, 'a', encoding='utf-8') as f:
            f.write(msg + '\n')

    log_debug(f"\n=== 回帰学習開始 (data_path={data_path}) ===")
    
    df = load_earthquake_data(data_path)
    log_debug(f"[DEBUG] load_earthquake_data 後のカラム: {df.columns.tolist()}")
    
    df = basic_preprocess(df)
    log_debug(f"[DEBUG] basic_preprocess 後のカラム: {df.columns.tolist()}")

    # 目標: magnitude の予測（サンプル）
    use_cols = ['latitude','longitude','depth','hour','day_of_week','region']
    log_debug(f"[DEBUG] 期待カラム: {use_cols}")
    log_debug(f"[DEBUG] 実際のカラム: {df.columns.tolist()}")
    
    # 不足しているカラムを確認
    missing_cols = [c for c in use_cols if c not in df.columns]
    if missing_cols:
        log_debug(f"[DEBUG] 不足カラム: {missing_cols}")
    
    df = df.dropna(subset=['magnitude'])
    
    # 利用可能なカラムだけを使用
    available_cols = [c for c in use_cols if c in df.columns]
    log_debug(f"[DEBUG] 利用可能カラム: {available_cols}")
    
    if not available_cols:
        raise ValueError(f"利用可能な特徴量カラムがありません。期待: {use_cols}, 実際: {df.columns.tolist()}")
    
    df = df[available_cols + ['magnitude']].copy()
    log_debug(f"[DEBUG] データ行数: {len(df)}")

    # 前処理
    if 'depth' in df.columns:
        df['depth'] = df['depth'].fillna(df['depth'].median())
    if 'region' in df.columns:
        df['region'] = df['region'].fillna('')
        le = LabelEncoder()
        df['region_enc'] = le.fit_transform(df['region'].astype(str))
    else:
        le = None

    # 最終的な特徴量カラムを構築
    feature_cols = available_cols.copy()
    if 'region' in feature_cols:
        feature_cols.remove('region')
        feature_cols.append('region_enc')
    
    log_debug(f"[DEBUG] 最終特徴量カラム: {feature_cols}")
    
    X = df[feature_cols]
    y = df['magnitude']
    log_debug(f"[DEBUG] X shape: {X.shape}, y shape: {y.shape}")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

    model = lgb.LGBMRegressor(n_estimators=200)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    log_debug(f"[DEBUG] RMSE: {rmse:.4f}, R2: {r2:.4f}")

    # モデル保存
    model_file = out_dir / 'lgbm_regressor.joblib'
    joblib.dump({'model': model, 'le_region': le}, model_file)
    log_debug(f"[DEBUG] モデル保存完了: {model_file}")

    # 特徴量重要度プロット
    fi = model.feature_importances_
    feat = X.columns
    plt.figure(figsize=(8,4))
    plt.barh(feat, fi)
    plt.title('Feature importance')
    plot_file = out_dir / 'lgbm_feature_importance.png'
    plt.savefig(plot_file, bbox_inches='tight')
    plt.close()
    log_debug(f"[DEBUG] プロット保存完了: {plot_file}")

    metrics = {'rmse': float(rmse), 'r2': float(r2), 'n_train': len(X_train), 'n_test': len(X_test)}
    return metrics, model_file, plot_file
