import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CSV = BASE_DIR / 'earthquake_data.csv'


# ...existing code...
def load_earthquake_data(path: str = None):
    """
    安全にCSVを読み込み、'datetime' (datetime64) と 'magnitude' (float) を必ず含む DataFrame を返す。
    - 列名が 'datetime' でない場合は '地震の発生日'+'地震の発生時刻' や 'ds' などを順に試す
    - parse_dates を直に使わず、読み込み後に to_datetime でパースする（Missing column エラー回避）
    """
    p = Path(path) if path else Path(__file__).resolve().parent.parent / 'earthquake_data.csv'
    # try common encodings first (fallback automatic)
    try:
        df = pd.read_csv(p, dtype=str)
    except Exception as e:
        # 最後の手段: errors='replace'
        df = pd.read_csv(p, dtype=str, encoding_errors='replace')

    df.columns = [c.strip() for c in df.columns]

    # datetime の検出・作成
    if 'datetime' in df.columns:
        df['datetime'] = pd.to_datetime(df['datetime'], errors='coerce')
        detected_datetime_col = 'datetime'
    elif '地震の発生日' in df.columns and '地震の発生時刻' in df.columns:
        df['datetime'] = pd.to_datetime(df['地震の発生日'].str.strip().fillna('') + ' ' + df['地震の発生時刻'].str.strip().fillna(''), errors='coerce')
        detected_datetime_col = '地震の発生日 + 地震の発生時刻'
    elif '地震の発生日' in df.columns:
        df['datetime'] = pd.to_datetime(df['地震の発生日'], errors='coerce')
        detected_datetime_col = '地震の発生日'
    elif 'ds' in df.columns:
        df['datetime'] = pd.to_datetime(df['ds'], errors='coerce')
        detected_datetime_col = 'ds'
    else:
        detected_datetime_col = None
        for c in df.columns:
            parsed = pd.to_datetime(df[c], errors='coerce')
            if parsed.notna().sum() > 0:
                df['datetime'] = parsed
                detected_datetime_col = c
                break

    if df.get('datetime') is None or df['datetime'].notna().sum() == 0:
        raise ValueError("ソースCSVに日時列が見つかりません。'datetime' または '地震の発生日'+'地震の発生時刻' を含めてください。")

    # magnitude の検出
    mag_col = None
    for cand in ['M', 'Ｍ', 'magnitude', 'mag', 'Ｍagnitude', '最大震度']:
        if cand in df.columns:
            mag_col = cand
            break
    if mag_col is None:
        for c in df.columns:
            s = df[c].str.replace(',', '').str.replace('−', '-').str.strip()
            if s.dropna().apply(lambda x: x.replace('.', '', 1).lstrip('-').isdigit()).any():
                mag_col = c
                break
    if mag_col:
        df['magnitude'] = pd.to_numeric(df[mag_col].str.replace('不明', '').replace('', pd.NA), errors='coerce')
    else:
        df['magnitude'] = pd.NA

    # attrs に検出情報を付与（UIで使う）
    df.attrs['detected_datetime_col'] = detected_datetime_col
    df.attrs['detected_magnitude_col'] = mag_col
    # 可能ならエンコーディング情報も保存（既存の実装があれば上書きしない）
    # df.attrs['detected_encoding'] = detected_encoding_if_any

    return df

def basic_preprocess(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # 欠損と型調整
    if 'depth' in df.columns:
        df['depth'] = pd.to_numeric(df['depth'], errors='coerce')
    if 'intensity' in df.columns:
        df['intensity'] = pd.to_numeric(df['intensity'], errors='coerce')
    if 'hour' not in df.columns and 'datetime' in df.columns:
        df['hour'] = df['datetime'].dt.hour
    if 'day_of_week' not in df.columns and 'datetime' in df.columns:
        df['day_of_week'] = df['datetime'].dt.dayofweek
    return df
