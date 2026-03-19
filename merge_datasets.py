# ================================================================
# merge_datasets.py  —  Merge APTOS 2019 + Messidor-2 train sets
# Output: merged_train.csv  (id_code, diagnosis, source)
# ================================================================

import pandas as pd
import os

# ── Paths — change if needed ─────────────────────────────────
APTOS_CSV      = r"D:\APTOS2019\train_1.csv"
MESSIDOR_CSV   = r"D:\messidor 2 images\messidor_data.csv"
OUTPUT_CSV     = r"D:\merged_train.csv"

# ── 1. Load both CSVs ─────────────────────────────────────────
aptos    = pd.read_csv(APTOS_CSV)
messidor = pd.read_csv(MESSIDOR_CSV)

print(f"APTOS    rows : {len(aptos)}")
print(f"Messidor rows : {len(messidor)}")

# ── 2. Standardise APTOS ──────────────────────────────────────
# Keep only id_code + diagnosis
aptos = aptos[["id_code", "diagnosis"]].copy()

# Add .png extension to APTOS filenames
aptos["id_code"] = aptos["id_code"] + ".png"

# Add source tag
aptos["source"] = "aptos"

# ── 3. Standardise Messidor ───────────────────────────────────
# Keep only id_code + diagnosis, drop adjudicate columns
messidor = messidor[["id_code", "diagnosis"]].copy()
messidor["source"] = "messidor"

# ── 4. Merge ──────────────────────────────────────────────────
merged = pd.concat([aptos, messidor], ignore_index=True)
merged = merged.reset_index(drop=True)

# ── 5. Print summary ──────────────────────────────────────────
print(f"\nMerged total  : {len(merged)}")
print(f"\nClass distribution in merged dataset:")
print(merged["diagnosis"].value_counts().sort_index())
print(f"\nPer source:")
print(merged.groupby(["source", "diagnosis"]).size().to_string())

# ── 6. Save ───────────────────────────────────────────────────
merged.to_csv(OUTPUT_CSV, index=False)
print(f"\nSaved to: {OUTPUT_CSV}")
print("\nFirst 5 rows:")
print(merged.head())