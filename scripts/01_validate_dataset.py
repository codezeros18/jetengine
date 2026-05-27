"""
01_validate_dataset.py — Confirm all C-MAPSS dataset files are present.
Run from the CMaps/ project root:
    python scripts/01_validate_dataset.py
"""

import os
import yaml

CONFIG_PATH = "configs/paths.yaml"

print("=" * 55)
print("  NASA C-MAPSS RUL — Dataset Validation")
print("=" * 55)

# Load path config
if not os.path.isfile(CONFIG_PATH):
    raise FileNotFoundError(f"Config not found: {CONFIG_PATH}")

with open(CONFIG_PATH, "r") as f:
    cfg = yaml.safe_load(f)

# Build expected file list
datasets = {
    "FD001": cfg["fd001_dir"],
    "FD002": cfg["fd002_dir"],
    "FD003": cfg["fd003_dir"],
    "FD004": cfg["fd004_dir"],
}

all_found = True
for ds, folder in datasets.items():
    files = [f"train_{ds}.txt", f"test_{ds}.txt", f"RUL_{ds}.txt"]
    print(f"\n{ds}  ({folder}/)")
    for fname in files:
        path = os.path.join(folder, fname)
        exists = os.path.isfile(path)
        size_kb = f"{os.path.getsize(path) / 1024:.1f} KB" if exists else ""
        status = f"[OK]  {size_kb}" if exists else "[MISSING]"
        print(f"  {status:<20} {fname}")
        if not exists:
            all_found = False

# Shared reference files
print(f"\nShared reference files  ({cfg['raw_data_dir']}/)")
for fname in ["readme.txt", "Damage Propagation Modeling.pdf", "x.txt"]:
    path = os.path.join(cfg["raw_data_dir"], fname)
    exists = os.path.isfile(path)
    status = "[OK]" if exists else "[MISSING]"
    print(f"  {status}  {fname}")
    if not exists:
        all_found = False

print()
if all_found:
    print("All dataset files verified successfully.")
else:
    print("Some files are missing. Check the paths above.")
print("=" * 55)
