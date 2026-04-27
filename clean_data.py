import argparse
import pandas as pd
from src.text_cleaner import NLPTextCleaner
import os

def main():
    parser = argparse.ArgumentParser(description="Clean a CSV file containing Nepali-English code-switched text.")
    parser.add_argument("input", help="Path to the input CSV file.")
    parser.add_argument("--column", default="text", help="The column name to clean (default: 'text').")
    parser.add_argument("--output", help="Path to save the cleaned CSV (default: appends '_cleaned' to input name).")
    parser.add_argument("--min-len", type=int, default=1, help="Minimum word length to keep.")

    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"Error: File '{args.input}' not found.")
        return

    print(f"Reading {args.input}...")
    df = pd.read_csv(args.input)

    if args.column not in df.columns:
        print(f"Error: Column '{args.column}' not found in the CSV. Available columns: {list(df.columns)}")
        return

    print(f"Cleaning column '{args.column}'...")
    cleaner = NLPTextCleaner(
        dataframe=df,
        text_column=args.column,
        min_word_length=args.min_len,
        remove_punctuation=True,
        normalize_unicode=True
    )

    cleaned_df = cleaner.process_dataframe(add_analysis=True)

    output_path = args.output
    if not output_path:
        base, ext = os.path.splitext(args.input)
        output_path = f"{base}_cleaned{ext}"

    cleaned_df.to_csv(output_path, index=False)
    print(f"Success! Cleaned data saved to {output_path}")
    print("\nCleaning Statistics:")
    stats = cleaner.get_statistics()
    for key, value in stats.items():
        if isinstance(value, float):
            print(f"{key}: {value:.2f}")
        else:
            print(f"{key}: {value}")

if __name__ == "__main__":
    main()
