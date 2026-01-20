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

    df = load_earthquake_data(data_path)
    df = basic_preprocess(df)

    # 数値特徴を選択
    features = df[['magnitude','depth','intensity']].copy()
    features = features.dropna()
    if features.shape[0] < 10:
        raise ValueError('十分な数の数値データがありません。')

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
