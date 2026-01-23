"""
簡易Flaskアプリケーション
 - /      : インデックス
 - /forecast : Prophet + XGBoost による時系列予測の実行と結果表示
 - /clustering: PCA + 階層クラスタリングの可視化
 - /regression: LightGBM による数値予測（例: magnitude）

実行方法 (PowerShell):
    $env:FLASK_APP="webapp.py"; flask run
または
    python webapp.py
"""
from flask import Flask, render_template, request, redirect, url_for, send_file, flash
import os
from pathlib import Path
from werkzeug.utils import secure_filename
import pandas as pd
import time

# アップロード用ディレクトリ
BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / 'uploads'
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
app.secret_key = "change-me-for-production"
BASE_DIR = Path(__file__).resolve().parent
STATIC_PLOTS = BASE_DIR / "static" / "plots"
STATIC_PLOTS.mkdir(parents=True, exist_ok=True)

# 最大予測日数（サーバ側で制限）
MAX_HORIZON = 1095  # 3年分（必要に応じて調整）




@app.route('/')
def index():
    # アップロード済みファイル一覧を渡す
    files = [p.name for p in sorted(UPLOAD_DIR.glob('*.csv'))]
    return render_template('index.html', uploads=files)

def _load_source_df(path):
    df = pd.read_csv(path, dtype=str)
    df.columns = [c.strip() for c in df.columns]
    # 日時列の作成
    if 'datetime' in df.columns:
        df['datetime'] = pd.to_datetime(df['datetime'], errors='coerce')
    elif '地震の発生日' in df.columns and '地震の発生時刻' in df.columns:
        df['datetime'] = pd.to_datetime(
            df['地震の発生日'].str.strip().fillna('') + ' ' + df['地震の発生時刻'].str.strip().fillna(''),
            errors='coerce'
        )
    elif '地震の発生日' in df.columns:
        df['datetime'] = pd.to_datetime(df['地震の発生日'].str.strip(), errors='coerce')
    elif 'ds' in df.columns:
        df['datetime'] = pd.to_datetime(df['ds'], errors='coerce')
    else:
        # 自動探索: 先にパース可能な列を見つける
        found = False
        for c in df.columns:
            parsed = pd.to_datetime(df[c], errors='coerce')
            if parsed.notna().sum() > 0:
                df['datetime'] = parsed
                found = True
                break
        if not found:
            raise ValueError("ソースCSVに日時列が見つかりません。'datetime' または '地震の発生日'+'地震の発生時刻' を含めてください。")

    # マグニチュード列の推測（'Ｍ' / 'M' / 'magnitude' 等）
    mag_col = None
    for cand in ['M', 'Ｍ', 'magnitude', 'mag', 'Ｍagnitude']:
        if cand in df.columns:
            mag_col = cand
            break
    if mag_col is None:
        # 数値っぽい列を探索
        for c in df.columns:
            s = df[c].str.replace(',', '').str.replace('−', '-').str.strip()
            if s.dropna().apply(lambda x: x.replace('.', '', 1).lstrip('-').isdigit()).any():
                mag_col = c
                break
    if mag_col:
        df['magnitude'] = pd.to_numeric(df[mag_col].str.replace('不明', '').replace('', pd.NA), errors='coerce')
    else:
        df['magnitude'] = pd.NA

    # 最低限のチェック
    if df['datetime'].notna().sum() == 0:
        raise ValueError("日時データが有効にパースできませんでした。フォーマットを確認してください。")
    return df


# ...existing code...
@app.route('/forecast', methods=['GET', 'POST'])
def forecast():
    files = [p.name for p in sorted(UPLOAD_DIR.glob('*.csv'))]
    if request.method == 'POST':
        # 予測日数の検証
        horizon_str = request.form.get('horizon', '7')
        try:
            horizon = int(horizon_str)
            if horizon <= 0:
                raise ValueError('horizon must be > 0')
        except Exception:
            flash('予測日数は正の整数で指定してください。')
            return redirect(url_for('forecast'))

        datafile = request.form.get('datafile')
        data_path = str(UPLOAD_DIR / datafile) if datafile else None

        # 大きすぎるhorizonをサーバ側で制限
        if horizon > MAX_HORIZON:
            flash(f'予測日数が大きすぎます（最大 {MAX_HORIZON} 日）。小さい値を指定してください。')
            return redirect(url_for('forecast'))

        try:
            from models import forecast as forecast_module
        except ImportError as e:
            flash(f"予測モジュールの読み込みに失敗しました（依存が不足しています）: {e}")
            return redirect(url_for('forecast'))

        try:
            # run_forecast を実行（out_csv: Path, plot_path: Path, agg_freq: str）
            out_csv, plot_path, agg_freq = forecast_module.run_forecast(horizon=horizon, out_dir=STATIC_PLOTS, data_path=data_path)

            # プレビュー作成（堅牢に ds をパース、ソースは _load_source_df で正規化）
            try:
                df_fcst = pd.read_csv(out_csv)
                df_fcst['ds'] = pd.to_datetime(df_fcst.get('ds'), errors='coerce')
                if df_fcst['ds'].isna().all():
                    raise ValueError('予測CSVの ds を日時に変換できませんでした')

                src = _load_source_df(data_path or str(BASE_DIR / 'earthquake_data.csv'))

                # 日次集計を優先、足りなければ時間集計にフォールバック
                agg_daily = src.set_index('datetime').resample('D')['magnitude'].mean().reset_index().rename(columns={'datetime':'ds','magnitude':'y'}).dropna()
                if len(agg_daily) >= 2:
                    agg_src = agg_daily
                else:
                    agg_hourly = src.set_index('datetime').resample('H')['magnitude'].mean().reset_index().rename(columns={'datetime':'ds','magnitude':'y'}).dropna()
                    if len(agg_hourly) >= 2:
                        agg_src = agg_hourly
                    else:
                        preview_html = '<div class="text-warning">データが少ないため日次/時間次ともに予測はできません（少なくとも2行以上の集約行が必要）。</div>'
                        plot_url = f"{plot_path.name}?t={int(time.time())}"
                        return render_template('forecast.html', csv_path=out_csv.name, plot_path=plot_path.name, plot_url=plot_url, horizon=horizon, uploads=files, selected=datafile, result_preview=preview_html, agg_freq=agg_freq)

                last_obs = agg_src['ds'].max()
                observed_rows = df_fcst[df_fcst['ds'] <= last_obs].tail(10)
                forecast_rows = df_fcst[df_fcst['ds'] > last_obs].head(10)

                obs_html = '<h6>Observed (last up to 10 rows)</h6>' + observed_rows.to_html(classes='table table-sm table-striped', index=False)
                fut_html = '<h6>Forecast (first up to 10 rows)</h6>' + forecast_rows.to_html(classes='table table-sm table-striped', index=False)
                preview_html = obs_html + fut_html
            except Exception as e:
                preview_html = f'<div class="text-warning">プレビュー読み込みエラー: {e}</div>'

            plot_url = f"{plot_path.name}?t={int(time.time())}"
            return render_template('forecast.html', csv_path=out_csv.name, plot_path=plot_path.name, plot_url=plot_url, horizon=horizon, uploads=files, selected=datafile, result_preview=preview_html, agg_freq=agg_freq)
        except Exception as e:
            msg = str(e)
            if 'Dataframe has less than 2 non-NaN rows' in msg or 'less than 2 non-NaN' in msg:
                flash('データが少なすぎます：少なくとも2日分の有効なデータが必要です。')
            else:
                flash(f'予測に失敗しました: {msg}')
            return redirect(url_for('forecast'))

    return render_template('forecast.html', uploads=files)

@app.route('/clustering', methods=['GET', 'POST'])
def clustering():
    files = [p.name for p in sorted(UPLOAD_DIR.glob('*.csv'))]
    if request.method == 'POST':
        datafile = request.form.get('datafile')
        data_path = str(UPLOAD_DIR / datafile) if datafile else None
        try:
            from models import clustering as clustering_module
        except ImportError as e:
            flash(f"クラスタリングモジュールの読み込みに失敗しました（依存が不足しています）: {e}")
            return redirect(url_for('index'))

        try:
            scatter_fn, dendro_fn = clustering_module.run_clustering(out_dir=STATIC_PLOTS, data_path=data_path)
            # プレビュー
            import pandas as pd
            try:
                preview_html = pd.read_csv(data_path or (BASE_DIR / 'earthquake_data.csv'), nrows=10).to_html(classes='table table-sm table-striped', index=False)
            except Exception:
                preview_html = ''
            return render_template('clustering.html', scatter=scatter_fn.name, dendro=dendro_fn.name, uploads=files, selected=datafile, result_preview=preview_html)
        except Exception as e:
            import traceback
            error_msg = f"クラスタリングに失敗しました: {str(e)}\n\n{traceback.format_exc()}"
            print(error_msg)  # コンソールに出力
            flash(error_msg)
            return redirect(url_for('clustering'))

    return render_template('clustering.html', uploads=files)


@app.route('/regression', methods=['GET', 'POST'])
def regression():
    files = [p.name for p in sorted(UPLOAD_DIR.glob('*.csv'))]
    if request.method == 'POST':
        datafile = request.form.get('datafile')
        data_path = str(UPLOAD_DIR / datafile) if datafile else None
        
        # フォームからパラメータを取得
        target = request.form.get('target', 'magnitude')
        try:
            n_estimators = int(request.form.get('n_estimators', 200))
            test_size = float(request.form.get('test_size', 0.2))
        except ValueError:
            flash("パラメータの値が不正です。")
            return redirect(url_for('regression'))
        
        try:
            from models import regressor as regressor_module
        except ImportError as e:
            flash(f"回帰モジュールの読み込みに失敗しました（依存が不足しています）: {e}")
            return redirect(url_for('regression'))

        try:
            metrics, model_file, plot_file = regressor_module.train_regressor(
                out_dir=STATIC_PLOTS, 
                data_path=data_path,
                target=target,
                n_estimators=n_estimators,
                test_size=test_size
            )
            # プレビュー
            import pandas as pd
            try:
                preview_html = pd.read_csv(data_path or (BASE_DIR / 'earthquake_data.csv'), nrows=10).to_html(classes='table table-sm table-striped', index=False)
            except Exception:
                preview_html = ''
            
            # キャッシュ回避のためタイムスタンプを追加
            import time
            timestamp = int(time.time())
            
            return render_template('regression.html', 
                                 metrics=metrics, 
                                 model_file=model_file.name, 
                                 plot_file=f"{plot_file.name}?t={timestamp}", 
                                 uploads=files, 
                                 selected=datafile, 
                                 target=target,
                                 n_estimators=n_estimators,
                                 test_size=test_size,
                                 result_preview=preview_html)
        except Exception as e:
            flash(f"学習に失敗しました: {e}")
            return redirect(url_for('regression'))
    return render_template('regression.html', uploads=files)


@app.route('/plots/<path:filename>')
def plots(filename):
    return send_file(STATIC_PLOTS / filename)


@app.route('/preview/<path:filename>')
def preview_file(filename):
    # Aggregation-aware preview: accepts ?horizon= days and returns
    # - HTML table of aggregated series (daily or hourly)
    # - headers: X-Row-Count, X-Agg-Freq, X-Max-Horizon
    import pandas as pd
    from flask import make_response, request

    p = UPLOAD_DIR / filename
    if not p.exists():
        resp = make_response('<div class="text-danger">ファイルが見つかりません</div>')
        resp.headers['X-Row-Count'] = '0'
        resp.headers['X-Agg-FREQ'] = ''
        resp.headers['X-Max-Horizon'] = str(MAX_HORIZON)
        return resp

    # parse horizon param
    try:
        horizon = int(request.args.get('horizon', 7))
    except Exception:
        horizon = 7

    # Use the shared loader which has encoding detection and column heuristics
    from models.utils import load_earthquake_data
    try:
        df = load_earthquake_data(str(p))
        detected_enc = df.attrs.get('detected_encoding')
    except Exception as e:
        resp = make_response(f'<div class="text-danger">プレビュー読み込みエラー: {e}</div>')
        resp.headers['X-Row-Count'] = '0'
        resp.headers['X-Agg-FREQ'] = ''
        resp.headers['X-Max-Horizon'] = str(MAX_HORIZON)
        return resp

    # at this point df has at least 'datetime' and 'magnitude' normalized
    # daily aggregation by default
    try:
        agg = df.set_index('datetime').resample('D')['magnitude'].mean().reset_index()
        agg = agg.rename(columns={'datetime':'ds','magnitude':'y'}).dropna()
        agg_freq = 'D'

        if len(agg) < 2:
            # fallback to hourly
            hourly = df.set_index('datetime').resample('H')['magnitude'].mean().reset_index()
            hourly = hourly.rename(columns={'datetime':'ds','magnitude':'y'}).dropna()
            if len(hourly) >= 2:
                agg = hourly
                agg_freq = 'H'
    except Exception as e:
        resp = make_response(f'<div class="text-danger">プレビュー読み込みエラー（集計中）: {e}</div>')
        resp.headers['X-Row-Count'] = '0'
        resp.headers['X-Agg-FREQ'] = ''
        resp.headers['X-Max-Horizon'] = str(MAX_HORIZON)
        return resp

    # desired horizon may change aggregation behavior; we already parsed horizon param earlier
    periods = horizon if agg_freq == 'D' else horizon * 24

    # create placeholder future dates (do NOT run heavy model here)
    try:
        last = agg['ds'].max()
        if agg_freq == 'D':
            start = last + pd.Timedelta(1, unit='D')
        else:
            start = last + pd.Timedelta(1, unit='H')
        future_dates = pd.date_range(start=start, periods=periods, freq=agg_freq)
        df_future = pd.DataFrame({'ds': future_dates, 'y': [None] * len(future_dates)})
    except Exception:
        df_future = pd.DataFrame(columns=['ds','y'])


    agg = df.set_index('datetime').resample('D')['magnitude'].mean().reset_index()
    agg = agg.rename(columns={'datetime':'ds','magnitude':'y'}).dropna()
    agg_freq = 'D'

    if len(agg) < 2:
        # fallback to hourly
        hourly = df.set_index('datetime').resample('H')['magnitude'].mean().reset_index()
        hourly = hourly.rename(columns={'datetime':'ds','magnitude':'y'}).dropna()
        if len(hourly) >= 2:
            agg = hourly
            agg_freq = 'H'

    # desired horizon may change aggregation behavior; we already parsed horizon param earlier
    periods = horizon if agg_freq == 'D' else horizon * 24

    # create placeholder future dates (do NOT run heavy model here)
    try:
        last = agg['ds'].max()
        if agg_freq == 'D':
            start = last + pd.Timedelta(1, unit='D')
        else:
            start = last + pd.Timedelta(1, unit='H')
        future_dates = pd.date_range(start=start, periods=periods, freq=agg_freq)
        df_future = pd.DataFrame({'ds': future_dates, 'y': [None] * len(future_dates)})
    except Exception:
        df_future = pd.DataFrame(columns=['ds','y'])

    # build HTML: show last observed rows and first forecast placeholder rows
    note = f"<div class=\"mb-2\"><strong>集計:</strong> {'日次' if agg_freq=='D' else '時間次'}（表示は先頭/末尾10行） - データ行数: {len(agg)} - サーバ上の最大horizon: {MAX_HORIZON}日"
    if detected_enc:
        note += f' - 検出エンコーディング: {detected_enc}'
    # show detected column mappings if any
    dt_mapped = df.attrs.get('detected_datetime_col')
    mag_mapped = df.attrs.get('detected_magnitude_col')
    if dt_mapped or mag_mapped:
        parts = []
        if dt_mapped and dt_mapped != 'datetime':
            parts.append(f"datetime <= `{dt_mapped}`")
        if mag_mapped and mag_mapped != 'magnitude':
            parts.append(f"magnitude <= `{mag_mapped}`")
        if parts:
            note += ' - 検出された列: ' + '; '.join(parts)
    note += '</div>'
    obs_html = '<h6>Observed (last up to 10 rows)</h6>' + agg.tail(10).to_html(classes='table table-sm table-striped', index=False)
    fut_html = ''
    if len(df_future):
        fut_html = '<h6>Forecast placeholder (first up to 10 rows)</h6>' + df_future.head(10).to_html(classes='table table-sm table-striped', index=False)
    html = note + obs_html + fut_html

    resp = make_response(html)
    resp.headers['X-Row-Count'] = str(len(agg))
    resp.headers['X-Agg-FREQ'] = agg_freq
    resp.headers['X-Max-Horizon'] = str(MAX_HORIZON)
    if detected_enc:
        resp.headers['X-Detected-Encoding'] = detected_enc
    return resp


# --- New merge endpoints ---
@app.route('/merge', methods=['GET','POST'])
def merge():
    import pandas as pd
    from flask import request, render_template, flash
    files = [p.name for p in sorted(UPLOAD_DIR.glob('*.csv'))]
    merged_filename = None
    replaced = False

    if request.method == 'POST':
        sel = request.form.getlist('merge_files')
        dedupe = 'dedupe' in request.form
        replace_base = 'replace_base' in request.form
        if not sel or len(sel) < 1:
            flash('結合するファイルを1つ以上選択してください')
            return render_template('merge.html', uploads=files)

        # read and concat
        parts = []
        for fn in sel:
            p = UPLOAD_DIR / fn
            if p.exists():
                try:
                    # parse_dates で失敗するファイル名差異を回避するため、堅牢なローダを使う
                    parts.append(_load_source_df(str(p)))
                except Exception as e:
                    flash(f'{fn} の読み込みに失敗しました: {e}')
                    return render_template('merge.html', uploads=files)
            else:
                flash(f'ファイルが見つかりません: {fn}')
                return render_template('merge.html', uploads=files)

        merged = pd.concat(parts, ignore_index=True)
        # normalize
        if 'datetime' in merged.columns:
            merged['datetime'] = pd.to_datetime(merged['datetime'])
        # dedupe by datetime if requested
        if dedupe and 'datetime' in merged.columns:
            merged = merged.sort_values('datetime').drop_duplicates(subset=['datetime'], keep='last')

        # sort
        if 'datetime' in merged.columns:
            merged = merged.sort_values('datetime')

        # save merged file
        from datetime import datetime
        ts = datetime.utcnow().strftime('%Y%m%d%H%M%S')
        merged_filename = f'merged_{ts}.csv'
        outpath = UPLOAD_DIR / merged_filename
        merged.to_csv(outpath, index=False)

        if replace_base:
            try:
                merged.to_csv(BASE_DIR / 'earthquake_data.csv', index=False)
                replaced = True
            except Exception as e:
                flash(f'ベースファイルの上書きに失敗しました: {e}')

        flash(f'結合が完了しました: {merged_filename}')
    
    return render_template('merge.html', uploads=files)


@app.route('/merge_preview')
def merge_preview():
    # returns a small preview of concatenated files (head/tail) without saving
    import pandas as pd
    from flask import request, make_response
    files = request.args.get('files','')
    dedupe = request.args.get('dedupe','false').lower() in ('1','true','yes')
    if not files:
        return '<div class="text-muted">ファイルが選択されていません</div>'
    sel = [f for f in files.split(',') if f]
    parts = []
    for fn in sel:
        p = UPLOAD_DIR / fn
        if p.exists():
            try:
                from models.utils import read_csv_with_encoding
                tmp, enc = read_csv_with_encoding(str(p))
                # try to coerce a datetime column if present
                if 'datetime' in tmp.columns:
                    tmp['datetime'] = pd.to_datetime(tmp['datetime'], errors='coerce')
                else:
                    for cand in tmp.columns:
                        if cand.lower() in ('datetime','date','time','timestamp'):
                            tmp['datetime'] = pd.to_datetime(tmp[cand], errors='coerce')
                            break
                parts.append(tmp)
            except Exception as e:
                return f'<div class="text-danger">{fn} の読み込みエラー: {e}</div>'
        else:
            return f'<div class="text-danger">ファイルが見つかりません: {fn}</div>'
    merged = pd.concat(parts, ignore_index=True)
    if 'datetime' in merged.columns:
        merged['datetime'] = pd.to_datetime(merged['datetime'])
    if dedupe and 'datetime' in merged.columns:
        merged = merged.sort_values('datetime').drop_duplicates(subset=['datetime'], keep='last')
    if 'datetime' in merged.columns:
        merged = merged.sort_values('datetime')
    note = f'<div class="mb-2"><strong>結合プレビュー</strong>（先頭/末尾 5行） - 行数: {len(merged)}</div>'
    html = note + merged.head(5).to_html(classes='table table-sm table-striped', index=False) + merged.tail(5).to_html(classes='table table-sm table-striped', index=False)
    resp = make_response(html)
    resp.headers['X-Row-Count'] = str(len(merged))
    return resp


@app.route('/upload', methods=['POST'])
def upload_file():
    # 単純なCSVアップロード
    if 'file' not in request.files:
        flash('ファイルが選択されていません')
        return redirect(request.referrer or url_for('index'))
    f = request.files['file']
    if f.filename == '':
        flash('ファイル名が空です')
        return redirect(request.referrer or url_for('index'))
    filename = secure_filename(f.filename)
    if not filename.lower().endswith('.csv'):
        flash('CSV ファイルのみアップロード可能です')
        return redirect(request.referrer or url_for('index'))
    dest = UPLOAD_DIR / filename
    f.save(dest)
    flash(f'アップロード完了: {filename}')
    return redirect(request.referrer or url_for('index'))


if __name__ == '__main__':
    app.run(debug=True, port=5000)
