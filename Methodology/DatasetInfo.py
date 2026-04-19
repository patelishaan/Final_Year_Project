# ================================================================
# dataset_stats.py  —  Dataset statistics for research paper
# ================================================================

import pandas as pd

# ================================================================
# PATHS
# ================================================================
MERGED_TRAIN_CSV = r"D:\merged_train.csv"
APTOS_VAL_CSV    = r"D:\APTOS2019\valid.csv"
APTOS_TEST_CSV   = r"D:\APTOS2019\test.csv"

CLASS_NAMES = {
    0: "Grade 0 — No DR",
    1: "Grade 1 — Mild",
    2: "Grade 2 — Moderate",
    3: "Grade 3 — Severe",
    4: "Grade 4 — Proliferative DR",
}

def print_stats(name, df):
    print(f"\n{'='*55}")
    print(f"  {name}")
    print(f"{'='*55}")
    print(f"  Total images : {len(df):,}")
    print(f"\n  Class breakdown:")
    counts = df["diagnosis"].value_counts().sort_index()
    for grade, count in counts.items():
        pct = count / len(df) * 100
        print(f"    {CLASS_NAMES[grade]:<30} : {count:>5}  ({pct:.1f}%)")

# ================================================================
# LOAD + PRINT
# ================================================================
train_df = pd.read_csv(MERGED_TRAIN_CSV)
val_df   = pd.read_csv(APTOS_VAL_CSV)
test_df  = pd.read_csv(APTOS_TEST_CSV)

print_stats("TRAINING SET  (APTOS 2019 + Messidor-2 merged)", train_df)

# Show per-source breakdown for training
print(f"\n  Per source breakdown:")
for source, group in train_df.groupby("source"):
    print(f"\n    Source: {source}  ({len(group)} images)")
    counts = group["diagnosis"].value_counts().sort_index()
    for grade, count in counts.items():
        pct = count / len(group) * 100
        print(f"      {CLASS_NAMES[grade]:<30} : {count:>5}  ({pct:.1f}%)")

print_stats("VALIDATION SET  (APTOS 2019 val split)", val_df)
print_stats("TEST SET  (APTOS 2019 test split)", test_df)

# ================================================================
# COMBINED SUMMARY TABLE
# ================================================================
print(f"\n{'='*55}")
print(f"  COMBINED SUMMARY")
print(f"{'='*55}")
print(f"  {'Split':<15} {'Total':>8} {'G0':>6} {'G1':>6} "
      f"{'G2':>6} {'G3':>6} {'G4':>6}")
print(f"  {'-'*51}")

for name, df in [("Train", train_df), ("Val", val_df), ("Test", test_df)]:
    counts = df["diagnosis"].value_counts().sort_index()
    row    = [counts.get(i, 0) for i in range(5)]
    print(f"  {name:<15} {len(df):>8} "
          f"{row[0]:>6} {row[1]:>6} {row[2]:>6} "
          f"{row[3]:>6} {row[4]:>6}")

total = len(train_df) + len(val_df) + len(test_df)
print(f"  {'='*51}")
print(f"  {'Grand Total':<15} {total:>8}")
print(f"{'='*55}\n")