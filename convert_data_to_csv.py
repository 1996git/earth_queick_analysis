"""
地震データをCSV形式に変換するスクリプト
"""

import pandas as pd
import re


def convert_earthquake_data_to_csv(input_file: str, output_file: str):
    """
    地震データテキストファイルをCSV形式に変換する
    
    Args:
        input_file: 入力テキストファイルのパス
        output_file: 出力CSVファイルのパス
    """
    data = []
    matched_count = 0
    unmatched_lines = []
    
    with open(input_file, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:  # 空行をスキップ
                continue
            
            # データ行のパターンマッチング（緯度/経度の空白や秒欠損、深さ/震度/地域が省略される行に対応）
            # 例:
            # 2025  1 15 00:02  2.9  32°57.9'N 132°12.4'E   36     0.0  豊後水道
            # 2025  1 15 00:04 13.9  28° 7.6'N 128° 6.2'E   20
            pattern = re.compile(
                r'^\s*' +
                r'(\d{4})\s+(\d{1,2})\s+(\d{1,2})\s+' +        # year month day
                r'(\d{1,2}):(\d{2})\s+' +                     # hour minute
                r'([0-9.]+)\s+' +                             # magnitude
                r'(\d{1,3})°\s*([\d.]+)\'\s*([NS])\s+' +      # lat deg, min, dir
                r'(\d{1,3})°\s*([\d.]+)\'\s*([EW])\s+' +      # lon deg, min, dir
                r'(-|[0-9.]+)(?:\s+(-|[0-9.]+))?(?:\s+(.+))?'  # depth, optional intensity, optional region
            )
            m = pattern.match(line)
            if m:
                try:
                    (year, month, day, hour, minute,
                     magnitude,
                     lat_deg, lat_min, lat_dir,
                     lon_deg, lon_min, lon_dir,
                     depth, intensity, region) = m.groups()

                    # 緯度経度の計算
                    latitude = float(lat_deg) + float(lat_min) / 60.0
                    if lat_dir == 'S':
                        latitude = -latitude
                    longitude = float(lon_deg) + float(lon_min) / 60.0
                    if lon_dir == 'W':
                        longitude = -longitude

                    # 数値変換（欠損値はNoneに）
                    magnitude = float(magnitude)
                    depth = float(depth) if depth and depth != '-' else None
                    intensity = float(intensity) if intensity and intensity != '-' else None
                    region = region.strip() if region else ''

                    # 日時の作成（秒は0に設定）
                    datetime_str = f"{year}-{month.zfill(2)}-{day.zfill(2)} {hour.zfill(2)}:{minute}:00"

                    data.append({
                        'datetime': datetime_str,
                        'magnitude': magnitude,
                        'latitude': latitude,
                        'longitude': longitude,
                        'depth': depth,
                        'intensity': intensity,
                        'region': region
                    })
                    matched_count += 1
                except Exception as e:
                    unmatched_lines.append(f"Line {line_num}: {str(e)}")
                    continue
            else:
                if line_num <= 5:
                    unmatched_lines.append(f"Line {line_num}: マッチしませんでした - {line[:80]}")
                continue
    
    # デバッグ情報の表示
    print(f"マッチした行数: {matched_count}")
    if unmatched_lines:
        print(f"マッチしなかった行（最初の5件）: {unmatched_lines[:5]}")
    
    # データフレーム作成
    if len(data) == 0:
        error_msg = "データが抽出されませんでした。正規表現パターンを確認してください。"
        if unmatched_lines:
            error_msg += f"\n最初のマッチしなかった行: {unmatched_lines[:3]}"
        raise ValueError(error_msg)
    
    df = pd.DataFrame(data)
    
    if 'datetime' not in df.columns:
        raise ValueError(f"データフレームに'datetime'列がありません。抽出された列: {df.columns.tolist()}, データ数: {len(df)}")
    
    # 日時をdatetime型に変換
    df['datetime'] = pd.to_datetime(df['datetime'])
    
    # 時間特徴量の抽出
    df['hour'] = df['datetime'].dt.hour
    df['day_of_week'] = df['datetime'].dt.dayofweek
    
    # CSV保存
    df.to_csv(output_file, index=False, encoding='utf-8')
    print(f"データ変換完了: {len(df)}件のデータを {output_file} に保存しました")
    
    return df


if __name__ == '__main__':
    # 地震データをCSVに変換
    # 親ディレクトリのデータファイルを参照
    import os
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    input_file = os.path.join(base_dir, '2025_1.txt')
    output_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'earthquake_data.csv')
    convert_earthquake_data_to_csv(input_file, output_file)

