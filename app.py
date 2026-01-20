"""
簡単なエントリポイントスクリプト

使い方の例:
    python app.py -i uploads/2025_1.txt -o earthquake_data.csv

デフォルトでは、プロジェクト配下の `uploads/2025_1.txt` を入力として、
`earthquake_data.csv` を出力します。
"""

from pathlib import Path
import argparse
import sys
import traceback

from convert_data_to_csv import convert_earthquake_data_to_csv


def main(argv=None):
    parser = argparse.ArgumentParser(description="地震データをCSVに変換する小さなラッパー")
    parser.add_argument("-i", "--input", help="入力テキストファイルのパス (デフォルト: uploads/2025_1.txt)")
    parser.add_argument("-o", "--output", help="出力CSVファイルのパス (デフォルト: earthquake_data.csv)")
    args = parser.parse_args(argv)

    base_dir = Path(__file__).resolve().parent

    input_path = Path(args.input) if args.input else (base_dir / "uploads" / "2025_1.txt")
    output_path = Path(args.output) if args.output else (base_dir / "earthquake_data.csv")

    # 存在チェック
    if not input_path.exists():
        # いくつか候補を探す
        alt = [base_dir / "2025_1.txt", base_dir / "uploads" / "2025_1.txt", base_dir.parent / "2025_1.txt"]
        found = None
        for p in alt:
            if p.exists():
                found = p
                break
        if found:
            print(f"入力ファイルが見つかりません: {input_path}\n代わりに {found} を使用します")
            input_path = found
        else:
            print(f"入力ファイルが見つかりません: {input_path}\n-- 入力ファイルを指定するか、uploads/2025_1.txt を配置してください。")
            sys.exit(2)

    try:
        print(f"変換を開始します: 入力={input_path} 出力={output_path}")
        df = convert_earthquake_data_to_csv(str(input_path), str(output_path))
        print(f"変換が完了しました。出力先: {output_path} (件数: {len(df)})")
    except Exception as e:
        print("変換中にエラーが発生しました:")
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
