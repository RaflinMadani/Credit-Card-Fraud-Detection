import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def main():
    parser = argparse.ArgumentParser(description="Siapkan dua CSV eksperimen dari creditcard.csv asli.")
    parser.add_argument("--source", type=Path, required=True, help="Path ke creditcard.csv asli.")
    args = parser.parse_args()
    full_path = Path("creditcard_full_clean.csv")
    sample_path = Path("creditcard_100000.csv")
    for output in (full_path, sample_path):
        if output.exists():
            parser.error(f"File {output} sudah ada. Pakai file yang ada atau pindahkan sebelum regenerasi.")

    full = pd.read_csv(args.source).drop_duplicates().reset_index(drop=True)
    if not {"Time", "Amount", "Class", *(f"V{i}" for i in range(1, 29))} == set(full.columns):
        parser.error("Kolom input berbeda dari creditcard.csv yang dipakai proyek.")
    if len(full) != 283_726 or int(full["Class"].sum()) != 473:
        parser.error("Jumlah transaksi unik atau fraud tidak sesuai dengan sumber proyek.")

    sample, _ = train_test_split(
        full, train_size=100_000, stratify=full["Class"], random_state=42
    )
    full.to_csv(full_path, index=False)
    sample.sort_index().to_csv(sample_path, index=False)
    print(f"Tersimpan: {full_path} ({len(full):,}) dan {sample_path} ({len(sample):,}).")


if __name__ == "__main__":
    main()