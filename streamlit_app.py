"""
Streamlit地震データ分析アプリケーション
 - データアップロードと可視化
 - 時系列予測（Prophet + XGBoost）
 - クラスタリング（PCA + 階層クラスタリング）
 - 回帰分析（LightGBM）

実行方法:
    streamlit run streamlit_app.py
"""
import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
import shutil
from datetime import datetime
import sys

# プロジェクトのモジュールをインポート
from models.forecast import run_forecast
from models.clustering import run_clustering
from models.regressor import train_regressor

# ページ設定
st.set_page_config(
    page_title="地震データ分析システム",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# アップロードディレクトリの設定
BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / 'uploads'
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR = BASE_DIR / 'static' / 'plots'
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

# セッションステート初期化
if 'uploaded_files' not in st.session_state:
    st.session_state.uploaded_files = []

def load_earthquake_data(file_path):
    """CSVファイルを読み込み、基本的な前処理を行う"""
    df = pd.read_csv(file_path, dtype=str)
    df.columns = [c.strip() for c in df.columns]
    
    # 日時列の作成
    if 'datetime' in df.columns:
        df['datetime'] = pd.to_datetime(df['datetime'], errors='coerce')
    elif '地震の発生日' in df.columns and '地震の発生時刻' in df.columns:
        df['datetime'] = pd.to_datetime(
            df['地震の発生日'].str.strip().fillna('') + ' ' + 
            df['地震の発生時刻'].str.strip().fillna(''),
            errors='coerce'
        )
    elif '地震の発生日' in df.columns:
        df['datetime'] = pd.to_datetime(df['地震の発生日'].str.strip(), errors='coerce')
    
    # マグニチュード列の推測
    mag_col = None
    for cand in ['M', 'Ｍ', 'magnitude', 'mag']:
        if cand in df.columns:
            mag_col = cand
            break
    
    if mag_col:
        df['magnitude'] = pd.to_numeric(
            df[mag_col].str.replace('不明', '').replace('', pd.NA), 
            errors='coerce'
        )
    
    return df

def main():
    st.title("🌍 地震データ分析システム")
    st.markdown("---")
    
    # サイドバー
    st.sidebar.title("📋 メニュー")
    page = st.sidebar.radio(
        "分析タイプを選択",
        ["ホーム", "時系列予測", "クラスタリング分析", "回帰分析", "データ管理"]
    )
    
    if page == "ホーム":
        show_home()
    elif page == "時系列予測":
        show_forecast()
    elif page == "クラスタリング分析":
        show_clustering()
    elif page == "回帰分析":
        show_regression()
    elif page == "データ管理":
        show_data_management()

def show_home():
    """ホーム画面"""
    st.header("👋 ようこそ")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.subheader("📊 時系列予測")
        st.write("Prophet + XGBoostを使用して将来の地震発生傾向を予測します。")
        st.info("震度や頻度の時系列パターンを学習し、将来予測を行います。")
    
    with col2:
        st.subheader("🔍 クラスタリング分析")
        st.write("PCAと階層クラスタリングで地震データをグループ化します。")
        st.info("マグニチュード、震度、深さなどの特徴からパターンを発見します。")
    
    with col3:
        st.subheader("📈 回帰分析")
        st.write("LightGBMを使用してマグニチュードなどを予測します。")
        st.info("深さや震度などの特徴量から目的変数を予測します。")
    
    st.markdown("---")
    
    # 利用可能なデータファイル表示
    st.subheader("📁 利用可能なデータファイル")
    csv_files = list(UPLOAD_DIR.glob('*.csv'))
    
    if csv_files:
        for i, file in enumerate(csv_files):
            with st.expander(f"📄 {file.name}"):
                try:
                    df = pd.read_csv(file, nrows=5)
                    st.write(f"**行数**: {len(pd.read_csv(file))} 行")
                    st.write(f"**列数**: {len(df.columns)} 列")
                    st.write("**プレビュー（最初の5行）**:")
                    st.dataframe(df)
                except Exception as e:
                    st.error(f"ファイル読み込みエラー: {e}")
    else:
        st.warning("アップロードされたデータファイルがありません。「データ管理」ページからファイルをアップロードしてください。")

def show_forecast():
    """時系列予測画面"""
    st.header("📊 時系列予測")
    st.write("Prophet + XGBoostを使用した地震発生の時系列予測")
    
    # データファイル選択
    csv_files = list(UPLOAD_DIR.glob('*.csv'))
    if not csv_files:
        st.warning("データファイルがありません。先に「データ管理」ページからファイルをアップロードしてください。")
        return
    
    selected_file = st.selectbox(
        "分析するデータファイルを選択",
        options=[f.name for f in csv_files]
    )
    
    # パラメータ設定
    col1, col2 = st.columns(2)
    
    with col1:
        horizon = st.number_input(
            "予測日数",
            min_value=1,
            max_value=1095,
            value=30,
            help="将来何日分を予測するか指定します"
        )
    
    with col2:
        method = st.selectbox(
            "予測方法",
            options=["Prophet + XGBoost", "Prophet のみ"],
            index=0
        )
    
    # 実行ボタン
    if st.button("🚀 予測を実行", type="primary"):
        with st.spinner("予測を実行中..."):
            try:
                data_path = UPLOAD_DIR / selected_file
                
                # 予測実行（タプルで返される: csv_path, plot_path, freq）
                out_csv, plot_path, freq = run_forecast(
                    data_path=str(data_path),
                    horizon=int(horizon),
                    out_dir=PLOTS_DIR
                )
                
                st.success("✅ 予測が完了しました！")
                
                # 予測グラフ
                if plot_path and Path(plot_path).exists():
                    st.subheader("📈 予測結果")
                    st.image(str(plot_path), use_column_width=True)
                else:
                    st.warning("予測グラフが生成されませんでした")
                
                # 予測データ
                if out_csv and Path(out_csv).exists():
                    st.subheader("📋 予測データ")
                    forecast_df = pd.read_csv(out_csv)
                    st.dataframe(forecast_df)
                    
                    # ダウンロードボタン
                    csv = forecast_df.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="📥 予測データをダウンロード",
                        data=csv,
                        file_name=f"forecast_{horizon}days.csv",
                        mime="text/csv"
                    )
                else:
                    st.warning("予測データが生成されませんでした")
                
            except Exception as e:
                st.error(f"❌ エラーが発生しました: {str(e)}")
                st.exception(e)

def show_clustering():
    """クラスタリング分析画面"""
    st.header("🔍 クラスタリング分析")
    st.write("PCAと階層クラスタリングによる地震データの分類")
    
    # データファイル選択
    csv_files = list(UPLOAD_DIR.glob('*.csv'))
    if not csv_files:
        st.warning("データファイルがありません。先に「データ管理」ページからファイルをアップロードしてください。")
        return
    
    selected_file = st.selectbox(
        "分析するデータファイルを選択",
        options=[f.name for f in csv_files],
        key="clustering_file"
    )
    
    # 実行ボタン
    if st.button("🚀 クラスタリングを実行", type="primary"):
        with st.spinner("クラスタリングを実行中..."):
            try:
                data_path = UPLOAD_DIR / selected_file
                
                # クラスタリング実行
                scatter_fn, dendro_fn = run_clustering(
                    data_path=str(data_path),
                    out_dir=PLOTS_DIR
                )
                
                st.success("✅ クラスタリングが完了しました！")
                
                # 結果の表示
                col1, col2 = st.columns(2)
                
                with col1:
                    st.subheader("📊 PCAクラスタ散布図")
                    if scatter_fn and Path(scatter_fn).exists():
                        st.image(str(scatter_fn), use_column_width=True)
                    else:
                        st.warning("散布図が生成されませんでした")
                
                with col2:
                    st.subheader("🌳 デンドログラム")
                    if dendro_fn and Path(dendro_fn).exists():
                        st.image(str(dendro_fn), use_column_width=True)
                    else:
                        st.warning("デンドログラムが生成されませんでした")
                
            except Exception as e:
                st.error(f"❌ エラーが発生しました: {str(e)}")
                st.exception(e)

def show_regression():
    """回帰分析画面"""
    st.header("📈 回帰分析")
    st.write("LightGBMによるマグニチュード予測")
    
    # データファイル選択
    csv_files = list(UPLOAD_DIR.glob('*.csv'))
    if not csv_files:
        st.warning("データファイルがありません。先に「データ管理」ページからファイルをアップロードしてください。")
        return
    
    selected_file = st.selectbox(
        "分析するデータファイルを選択",
        options=[f.name for f in csv_files],
        key="regression_file"
    )
    
    # パラメータ設定
    col1, col2 = st.columns(2)
    
    with col1:
        target = st.selectbox(
            "予測対象（目的変数）",
            options=["magnitude", "depth", "intensity"],
            index=0,
            help="予測したい変数を選択します"
        )
    
    with col2:
        n_estimators = st.number_input(
            "決定木の数",
            min_value=10,
            max_value=500,
            value=100,
            step=10,
            help="モデルの複雑さを調整します"
        )
    
    # 実行ボタン
    if st.button("🚀 回帰分析を実行", type="primary"):
        with st.spinner("回帰分析を実行中..."):
            try:
                data_path = UPLOAD_DIR / selected_file
                
                # 回帰分析実行
                metrics, model_file, plot_file = train_regressor(
                    data_path=str(data_path),
                    out_dir=PLOTS_DIR
                )
                
                st.success("✅ 回帰分析が完了しました！")
                
                # メトリクス表示
                st.subheader("📊 モデル評価指標")
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("RMSE（平均二乗誤差）", f"{metrics.get('rmse', 0):.4f}")
                with col2:
                    st.metric("R²スコア", f"{metrics.get('r2', 0):.4f}")
                with col3:
                    st.metric("テストデータ数", metrics.get('n_test', 0))
                
                # 特徴量重要度
                if plot_file and Path(plot_file).exists():
                    st.subheader("🎯 特徴量重要度")
                    st.image(str(plot_file), use_column_width=True)
                
            except Exception as e:
                st.error(f"❌ エラーが発生しました: {str(e)}")
                st.exception(e)

def show_data_management():
    """データ管理画面"""
    st.header("📁 データ管理")
    
    # ファイルアップロード
    st.subheader("📤 ファイルをアップロード")
    uploaded_file = st.file_uploader(
        "CSVファイルを選択",
        type=['csv'],
        help="地震データのCSVファイルをアップロードしてください"
    )
    
    if uploaded_file is not None:
        # ファイル保存
        file_path = UPLOAD_DIR / uploaded_file.name
        
        with open(file_path, 'wb') as f:
            f.write(uploaded_file.getbuffer())
        
        st.success(f"✅ {uploaded_file.name} をアップロードしました！")
        
        # プレビュー
        try:
            df = pd.read_csv(file_path)
            st.write(f"**行数**: {len(df)} 行")
            st.write(f"**列数**: {len(df.columns)} 列")
            st.write("**プレビュー（最初の10行）**:")
            st.dataframe(df.head(10))
            
            st.write("**列情報**:")
            st.dataframe(df.dtypes.to_frame(name='データ型'))
            
        except Exception as e:
            st.error(f"ファイル読み込みエラー: {e}")
    
    # アップロード済みファイル一覧
    st.subheader("📋 アップロード済みファイル")
    csv_files = list(UPLOAD_DIR.glob('*.csv'))
    
    if csv_files:
        for file in csv_files:
            col1, col2, col3 = st.columns([3, 1, 1])
            
            with col1:
                st.write(f"📄 **{file.name}**")
                st.caption(f"サイズ: {file.stat().st_size / 1024:.2f} KB")
            
            with col2:
                # プレビューボタン
                if st.button("👁️ プレビュー", key=f"preview_{file.name}"):
                    try:
                        df = pd.read_csv(file, nrows=10)
                        st.dataframe(df)
                    except Exception as e:
                        st.error(f"エラー: {e}")
            
            with col3:
                # 削除ボタン
                if st.button("🗑️ 削除", key=f"delete_{file.name}"):
                    try:
                        file.unlink()
                        st.success(f"{file.name} を削除しました")
                        st.rerun()
                    except Exception as e:
                        st.error(f"削除エラー: {e}")
            
            st.markdown("---")
    else:
        st.info("まだファイルがアップロードされていません。")

if __name__ == "__main__":
    main()
