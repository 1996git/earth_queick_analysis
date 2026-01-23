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


def train_regressor(out_dir: Path = Path('static/plots'), data_path: str = None, target: str = 'magnitude', n_estimators: int = 200, test_size: float = 0.2):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # デバッグログファイル
    debug_log = Path(__file__).parent.parent / 'regressor_debug.log'
    
    def log_debug(msg):
        print(msg)
        with open(debug_log, 'a', encoding='utf-8') as f:
            f.write(msg + '\n')

    log_debug(f"\n=== 回帰学習開始 (data_path={data_path}, target={target}, n_estimators={n_estimators}, test_size={test_size}) ===")
    
    df = load_earthquake_data(data_path)
    log_debug(f"[DEBUG] load_earthquake_data 後のカラム: {df.columns.tolist()}")
    
    df = basic_preprocess(df)
    log_debug(f"[DEBUG] basic_preprocess 後のカラム: {df.columns.tolist()}")

    # 目標変数の検証
    if target not in df.columns:
        raise ValueError(f"目的変数 '{target}' がデータに存在しません。利用可能なカラム: {df.columns.tolist()}")
    
    # 目標変数に応じた特徴量の選択
    if target == 'magnitude':
        use_cols = ['latitude','longitude','depth','hour','day_of_week','region']
    elif target == 'depth':
        use_cols = ['latitude','longitude','magnitude','hour','day_of_week','region']
    else:
        # デフォルトの特徴量
        use_cols = ['latitude','longitude','depth','hour','day_of_week','region']
    log_debug(f"[DEBUG] 期待カラム: {use_cols}")
    log_debug(f"[DEBUG] 実際のカラム: {df.columns.tolist()}")
    
    # 不足しているカラムを確認
    missing_cols = [c for c in use_cols if c not in df.columns]
    if missing_cols:
        log_debug(f"[DEBUG] 不足カラム: {missing_cols}")
    
    df = df.dropna(subset=[target])
    
    # 利用可能なカラムだけを使用
    available_cols = [c for c in use_cols if c in df.columns]
    log_debug(f"[DEBUG] 利用可能カラム: {available_cols}")
    
    if not available_cols:
        raise ValueError(f"利用可能な特徴量カラムがありません。期待: {use_cols}, 実際: {df.columns.tolist()}")
    
    df = df[available_cols + [target]].copy()
    log_debug(f"[DEBUG] データ行数: {len(df)}")

    # 前処理
    # depth が目的変数でない場合のみ欠損値補完を行う
    if 'depth' in df.columns and target != 'depth':
        df['depth'] = df['depth'].fillna(df['depth'].median())
        log_debug(f"[DEBUG] depth の欠損値を補完しました")
    # magnitude が目的変数でない場合のみ欠損値補完を行う
    if 'magnitude' in df.columns and target != 'magnitude':
        df['magnitude'] = df['magnitude'].fillna(df['magnitude'].median())
        log_debug(f"[DEBUG] magnitude の欠損値を補完しました")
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
    y = df[target]
    log_debug(f"[DEBUG] X shape: {X.shape}, y shape: {y.shape}")
    log_debug(f"[DEBUG] target '{target}' の統計: mean={y.mean():.4f}, std={y.std():.4f}, min={y.min():.4f}, max={y.max():.4f}")

    # データ分割（test_sizeの変更を反映させるため、random_stateをNoneに）
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=None)
    log_debug(f"[DEBUG] データ分割完了: train={len(X_train)}, test={len(X_test)}")

    # モデル学習
    model = lgb.LGBMRegressor(n_estimators=n_estimators, random_state=42, verbose=-1)
    log_debug(f"[DEBUG] モデル学習開始: n_estimators={n_estimators}")
    model.fit(X_train, y_train)

    # 予測と評価
    y_pred = model.predict(X_test)
    log_debug(f"[DEBUG] y_test の統計: mean={y_test.mean():.4f}, std={y_test.std():.4f}")
    log_debug(f"[DEBUG] y_pred の統計: mean={y_pred.mean():.4f}, std={y_pred.std():.4f}")
    
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    mae = np.mean(np.abs(y_test - y_pred))
    log_debug(f"[DEBUG] 評価指標 - RMSE: {rmse:.4f}, R2: {r2:.4f}, MAE: {mae:.4f}")
    log_debug(f"[DEBUG] 使用された決定木の数: {model.n_estimators}")

    # モデル保存（パラメータを含むファイル名で保存）
    model_filename = f'lgbm_{target}_n{n_estimators}_ts{int(test_size*100)}.joblib'
    model_file = out_dir / model_filename
    joblib.dump({'model': model, 'le_region': le, 'target': target, 'n_estimators': n_estimators, 'test_size': test_size}, model_file)
    log_debug(f"[DEBUG] モデル保存完了: {model_file}")

    # 特徴量重要度プロット
    fi = model.feature_importances_
    feat = X.columns
    plt.figure(figsize=(8,4))
    plt.barh(feat, fi)
    plt.title(f'Feature importance (target={target}, n_estimators={n_estimators})')
    plt.xlabel('Importance')
    plot_filename = f'lgbm_importance_{target}_n{n_estimators}_ts{int(test_size*100)}.png'
    plot_file = out_dir / plot_filename
    plt.savefig(plot_file, bbox_inches='tight')
    plt.close()
    log_debug(f"[DEBUG] プロット保存完了: {plot_file}")

    metrics = {
        'rmse': float(rmse), 
        'r2': float(r2), 
        'mae': float(mae),
        'n_train': len(X_train), 
        'n_test': len(X_test),
        'target': target,
        'n_estimators': n_estimators,
        'test_size': test_size,
        'y_test_mean': float(y_test.mean()),
        'y_pred_mean': float(y_pred.mean())
    }
    log_debug(f"[DEBUG] 学習完了: {metrics}")
    return metrics, model_file, plot_file
