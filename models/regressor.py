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

    df = load_earthquake_data(data_path)
    df = basic_preprocess(df)

    # 目標: magnitude の予測（サンプル）
    use_cols = ['latitude','longitude','depth','hour','day_of_week','region']
    df = df.dropna(subset=['magnitude'])
    df = df[use_cols + ['magnitude']].copy()

    # 前処理
    df['depth'] = df['depth'].fillna(df['depth'].median())
    df['region'] = df['region'].fillna('')
    le = LabelEncoder()
    df['region_enc'] = le.fit_transform(df['region'].astype(str))

    X = df[['latitude','longitude','depth','hour','day_of_week','region_enc']]
    y = df['magnitude']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

    model = lgb.LGBMRegressor(n_estimators=200)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    # モデル保存
    model_file = out_dir / 'lgbm_regressor.joblib'
    joblib.dump({'model': model, 'le_region': le}, model_file)

    # 特徴量重要度プロット
    fi = model.feature_importances_
    feat = X.columns
    plt.figure(figsize=(8,4))
    plt.barh(feat, fi)
    plt.title('Feature importance')
    plot_file = out_dir / 'lgbm_feature_importance.png'
    plt.savefig(plot_file, bbox_inches='tight')
    plt.close()

    metrics = {'rmse': float(rmse), 'r2': float(r2), 'n_train': len(X_train), 'n_test': len(X_test)}
    return metrics, model_file, plot_file
