"""Check arasl_index.csv for duplicated images.

Uses the md5 column only; no image is opened.
Run:  python check_split.py arasl_index.csv
"""
import sys
import pandas as pd

df = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "arasl_index.csv")

fit_md5 = set(df.loc[df.split == "fit", "md5"])
for s in ["val", "test"]:
    part = df[df.split == s]
    n = part.md5.isin(fit_md5).sum()
    print(f"{s}: {n:,} of {len(part):,} rows ({n / len(part):.1%}) have an identical file in fit")

n_classes = df.groupby("md5")["class"].nunique()
cross = df[df.md5.isin(n_classes[n_classes > 1].index)]
pairs = cross.groupby("md5")["class"].agg(lambda c: "/".join(sorted(set(c))))
print(f"\nhashes that appear under two classes: {(n_classes > 1).sum()} ({len(cross)} rows)")
print("  their current split:", cross.split.value_counts().to_dict())
print("  class pairs:", pairs.value_counts().to_dict())

ex = df[df.split == "excluded"]
copies = df.md5.map(df.md5.value_counts())
print(f"\nrows marked excluded: {len(ex)}, classes: {ex['class'].value_counts().to_dict()}")
print(f"  excluded rows whose md5 appears anywhere else: {(copies[ex.index] > 1).sum()}")
print(f"  their image_id: {ex.image_id.min()} to {ex.image_id.max()} (last id in file: {df.image_id.max()})")
