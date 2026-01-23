"""
PCA + 階層クラスタリングの実行と可視化
 - 出力: PCA散布図とデンドログラムをPNGで保存
"""
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster

from .utils import load_earthquake_data, basic_preprocess


def run_clustering(out_dir: Path = Path('static/plots'), data_path: str = None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # デバッグログファイル
    debug_log = Path(__file__).parent.parent / 'clustering_debug.log'
    
    def log_debug(msg):
        print(msg)
        with open(debug_log, 'a', encoding='utf-8') as f:
            f.write(msg + '\n')

    log_debug(f"\n=== クラスタリング開始 (data_path={data_path}) ===")
    
    df = load_earthquake_data(data_path)
    log_debug(f"[DEBUG] load_earthquake_data 後のカラム: {df.columns.tolist()}")
    log_debug(f"[DEBUG] データ行数: {len(df)}")
    log_debug(f"[DEBUG] データ型: {df.dtypes.to_dict()}")
    
    df = basic_preprocess(df)
    log_debug(f"[DEBUG] basic_preprocess 後のカラム: {df.columns.tolist()}")

    # カラム名の統一（日本語→英語）
    if '深さ' in df.columns:
        # '1 km' → 1, '11 km' → 11 に変換
        df['depth'] = df['深さ'].str.replace(' km', '').str.replace('km', '').str.strip()
        df['depth'] = pd.to_numeric(df['depth'], errors='coerce')
        log_debug(f"[DEBUG] depth 変換完了: {df['depth'].dtype}, NaN数: {df['depth'].isna().sum()}, 有効数: {df['depth'].notna().sum()}")
    else:
        log_debug(f"[DEBUG] '深さ' カラムが見つかりません")
        df['depth'] = pd.NA
        
    if '最大震度' in df.columns:
        # '震度１' → 1, '震度５弱' → 5 などに変換
        df['intensity'] = df['最大震度'].str.replace('深度', '').str.replace('震度', '').str.strip()
        log_debug(f"[DEBUG] intensity 変換 step1（'深度'/'震度'削除後）: {df['intensity'].unique()[:10]}")
        
        # 全角数字を半角数字に変換
        zenkaku_digits = '０１２３４５６７８９'
        hankaku_digits = '0123456789'
        trans_table = str.maketrans(zenkaku_digits, hankaku_digits)
        df['intensity'] = df['intensity'].str.translate(trans_table)
        log_debug(f"[DEBUG] intensity 変換 step2（全角→半角後）: {df['intensity'].unique()[:10]}")
        
        def to_float_intensity(raw):
            if pd.isna(raw):
                return np.nan
            s = str(raw)
            is_weak = '弱' in s
            is_strong = '強' in s
            # 修飾語を外してベースの整数部だけを抽出
            s = s.replace('弱', '').replace('強', '').strip()
            try:
                base = float(s)
            except ValueError:
                return np.nan
            # 弱/強を ±0.5 で表現し、float 型で保持
            if is_weak:
                return base - 0.5
            if is_strong:
                return base + 0.5
            return base

        df['intensity'] = df['intensity'].apply(to_float_intensity)
        log_debug(f"[DEBUG] intensity 変換完了: {df['intensity'].dtype}, サンプル: {df['intensity'].dropna().unique()[:10]}")
        log_debug(f"[DEBUG] intensity NaN数: {df['intensity'].isna().sum()}, 有効数: {df['intensity'].notna().sum()}")
    else:
        log_debug(f"[DEBUG] '最大震度' カラムが見つかりません")
        df['intensity'] = pd.NA

    if 'magnitude' in df.columns:
        log_debug(f"[DEBUG] magnitude: 存在, dtype: {df['magnitude'].dtype}, NaN数: {df['magnitude'].isna().sum()}, 有効数: {df['magnitude'].notna().sum()}")
    else:
        log_debug(f"[DEBUG] magnitude: NOT FOUND")
        df['magnitude'] = pd.NA

    # 数値特徴を選択
    features = df[['magnitude','depth','intensity']].copy()
    log_debug(f"[DEBUG] 処理前: {len(df)} 行")
    log_debug(f"[DEBUG] 各カラムのNaN数:")
    log_debug(f"  - depth: {df['depth'].isna().sum()}")
    log_debug(f"  - intensity: {df['intensity'].isna().sum()}")
    log_debug(f"  - magnitude: {df['magnitude'].isna().sum()}")
    features = features.dropna()
    log_debug(f"[DEBUG] NaN 削除後: {len(features)} 行")
    if features.shape[0] < 10:
        raise ValueError(f'十分な数の数値データがありません。(現在: {features.shape[0]} 行)')

    scaler = StandardScaler()
    X = scaler.fit_transform(features)

    pca = PCA(n_components=2)
    Xp = pca.fit_transform(X)

    # 階層クラスタリング
    Z = linkage(Xp, method='ward')
    clusters = fcluster(Z, t=3, criterion='maxclust')

    # 散布図
    plt.figure(figsize=(8,6))
    for c in np.unique(clusters):
        mask = clusters == c
        plt.scatter(Xp[mask,0], Xp[mask,1], label=f'cluster {c}')
    plt.xlabel('PC1')
    plt.ylabel('PC2')
    plt.legend()
    plt.grid()
    scatter_fn = out_dir / 'pca_clusters.png'
    plt.title('PCA clusters')
    plt.savefig(scatter_fn, bbox_inches='tight')
    plt.close()

    # デンドログラム
    plt.figure(figsize=(10,6))
    dendrogram(Z, truncate_mode='level', p=12)
    dendro_fn = out_dir / 'dendrogram.png'
    plt.title('Hierarchical clustering dendrogram')
    plt.savefig(dendro_fn, bbox_inches='tight')
    plt.grid()
    plt.close()

    return scatter_fn, dendro_fn
