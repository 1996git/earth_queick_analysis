"""
Prophet + XGBoost による簡易時系列予測パイプライン
 - Prophet でベース予測を行い、その残差を XGBoost で補正する
 - 入力: earthquake_data.csv（datetime, magnitude など）
 - 出力: 予測CSV と プロット画像
"""
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from prophet import Prophet
from xgboost import XGBRegressor

from .utils import load_earthquake_data, basic_preprocess
"""
Prophet + XGBoost による簡易時系列予測パイプライン
 - Prophet でベース予測を行い、その残差を XGBoost で補正する
 - 入力: earthquake_data.csv（datetime, magnitude など）
 - 出力: 予測CSV と プロット画像
"""
import matplotlib
matplotlib.use('Agg')  # GUI以外のバックエンドを使用

# ...existing code...
def run_forecast(horizon: int = 7, out_dir: Path = Path('static/plots'), data_path: str = None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # prepare outputs
    out_csv = None
    plot_path = None

    df = load_earthquake_data(data_path)
    df = basic_preprocess(df)

    if 'magnitude' not in df.columns:
        raise ValueError("データに 'magnitude' 列が存在しません。列一覧: " + ', '.join(df.columns.tolist()))

    agg = df.set_index('datetime').resample('D')['magnitude'].mean().reset_index()
    agg = agg.rename(columns={'datetime':'ds','magnitude':'y'}).dropna()

    freq = 'D'
    if len(agg) < 2:
        hourly = df.set_index('datetime').resample('H')['magnitude'].mean().reset_index()
        hourly = hourly.rename(columns={'datetime':'ds','magnitude':'y'}).dropna()
        if len(hourly) >= 2:
            agg = hourly
            freq = 'H'
        else:
            raise ValueError('Not enough data for forecasting: at least 2 aggregated rows required')

    train = agg.copy()

    # Prophet model
    m = Prophet(daily_seasonality=True)
    m.fit(train)
    periods = horizon if freq == 'D' else horizon * 24
    future = m.make_future_dataframe(periods=periods, freq=freq)
    fcst = m.predict(future)
    fcst['ds'] = pd.to_datetime(fcst['ds'])

    # compute residuals and optionally train XGB
    merged = pd.merge(train, fcst[['ds','yhat']], on='ds', how='left')
    merged['resid'] = merged['y'] - merged['yhat']
    for l in [1,2,3,7]:
        merged[f'resid_lag_{l}'] = merged['resid'].shift(l)

    ml_train = merged.dropna()
    xgb = None
    xgb_used = False

    if len(ml_train) >= 20:
        feat_cols = ['yhat', 'resid_lag_1', 'resid_lag_2', 'resid_lag_3', 'resid_lag_7']
        X = ml_train[feat_cols]
        y = ml_train['resid']
        xgb = XGBRegressor(n_estimators=100, random_state=0, max_depth=3)
        xgb.fit(X, y)
        xgb_used = True

    # build yhat_corrected: preserve historical corrections and iteratively predict future residuals when XGB is available
    fcst = fcst.sort_values('ds').reset_index(drop=True)
    last_obs = train['ds'].max()
    fcst['yhat_corrected'] = np.nan

    # initialize recent residuals with the last available residuals from the training merge
    recent_resids = list(merged['resid'].dropna().tail(7).values)

    for idx, row in fcst.iterrows():
        ds = row['ds']
        yhat = row['yhat']
        if ds <= last_obs:
            # historical: if we have a residual, use it to correct the yhat (this preserves fit on training period)
            r = merged.loc[merged['ds'] == ds, 'resid']
            if not r.empty and pd.notna(r.iloc[0]):
                fcst.at[idx, 'yhat_corrected'] = yhat + r.iloc[0]
                recent_resids.append(r.iloc[0])
                if len(recent_resids) > 7:
                    recent_resids.pop(0)
            else:
                fcst.at[idx, 'yhat_corrected'] = yhat
        else:
            # future: use XGB to predict next residual based on rolling recent_resids if available
            if xgb_used:
                feat = {
                    'yhat': yhat,
                    'resid_lag_1': recent_resids[-1] if len(recent_resids) >= 1 else 0.0,
                    'resid_lag_2': recent_resids[-2] if len(recent_resids) >= 2 else 0.0,
                    'resid_lag_3': recent_resids[-3] if len(recent_resids) >= 3 else 0.0,
                    'resid_lag_7': recent_resids[-7] if len(recent_resids) >= 7 else 0.0,
                }
                resid_pred = float(xgb.predict(pd.DataFrame([feat]))[0])
                fcst.at[idx, 'yhat_corrected'] = yhat + resid_pred
                recent_resids.append(resid_pred)
                if len(recent_resids) > 7:
                    recent_resids.pop(0)
            else:
                # no XGB model: leave corrected equal to prophet forecast
                fcst.at[idx, 'yhat_corrected'] = yhat

    # save outputs (ensure variables are set)
    out_csv = out_dir / f'forecast_h{horizon}.csv'
    output_df = fcst[['ds','yhat','yhat_corrected']].copy()
    output_df['ds'] = pd.to_datetime(output_df['ds']).dt.strftime('%Y-%m-%d %H:%M:%S')
    output_df.to_csv(out_csv, index=False)

    plt.figure(figsize=(12,6))
    ax = plt.gca()

    # prepare plotting series (visual only; do NOT modify saved CSV values)
    yhat_plot = fcst['yhat'].copy()
    yhat_corr_plot = fcst['yhat_corrected'].copy()

    if not xgb_used:
        # small visual offset for untrained case so the two lines don't perfectly overlap (0.01 magnitude)
        yhat_corr_plot = yhat_corr_plot + 0.01

    # plot prophet baseline (drawn beneath corrected to show differences)
    ax.plot(fcst['ds'], yhat_plot, label='prophet', linewidth=2, linestyle='--', color='orange', zorder=3)

    # plot corrected line (always visible). Use a dotted lighter style when not trained to communicate state.
    if xgb_used:
        ax.plot(fcst['ds'], yhat_corr_plot, label='prophet+xgb', linewidth=2.5, color='green', zorder=4)
    else:
        ax.plot(fcst['ds'], yhat_corr_plot, label='prophet+xgb (not trained)', linewidth=1.8, color='green', linestyle=':', alpha=0.95, zorder=4)

    # highlight historical points where correction actually differed from prophet (helps visual debugging)
    hist_mask = fcst['ds'] <= last_obs
    diff_mask = (np.abs(fcst['yhat_corrected'] - fcst['yhat']) > 1e-6) & hist_mask
    if diff_mask.any():
        # draw these points beneath the observed markers so they don't fully obscure real observations
        ax.scatter(fcst.loc[diff_mask, 'ds'], fcst.loc[diff_mask, 'yhat_corrected'] + (0.01 if not xgb_used else 0.0), color='green', s=30, zorder=6)

    # plot observed on top so it's always visible even if model lines overlap
    ax.plot(agg['ds'], agg['y'], label='observed', linewidth=2.5, color='blue', marker='o', markersize=6, markeredgecolor='black', markeredgewidth=0.8, markerfacecolor='white', zorder=10)

    last_obs = agg['ds'].max()
    forecast_end = fcst['ds'].max()
    ax.axvspan(last_obs, forecast_end, color='gray', alpha=0.12)
    ax.axvline(last_obs, color='black', linestyle=':', alpha=0.7, linewidth=1.2)
    ax.legend()
    ax.set_title(f'Forecast (mean magnitude) - horizon={horizon} days (agg={"daily" if freq=="D" else "hourly"})')
    ax.set_xlabel('Year-Month-Day'); ax.set_ylabel('Magnitude')
    plt.xticks(rotation=30); plt.tight_layout()
    plt.grid()
    plot_path = out_dir / f'forecast_h{horizon}.png'
    plt.savefig(plot_path, bbox_inches='tight', dpi=150)
    plt.close()

    joblib.dump(m, out_dir / 'prophet_model.joblib')
    if xgb is not None:
        joblib.dump(xgb, out_dir / 'xgb_resid.joblib')

    # 最終的に必ず 3 個返す (Path, Path, str)
    return out_csv, plot_path, freq