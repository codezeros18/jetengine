"""
00_check_environment.py — Verify Python version, packages, and project folders.
Run from the CMaps/ project root:
    python scripts/00_check_environment.py
"""

import sys
import os

print("=" * 55)
print("  NASA C-MAPSS RUL — Environment Check")
print("=" * 55)

print(f"\nPython version : {sys.version}")
print(f"Working dir    : {os.getcwd()}")

# Required packages
required = {
    "pandas":     "pandas",
    "numpy":      "numpy",
    "sklearn":    "scikit-learn",
    "matplotlib": "matplotlib",
    "yaml":       "pyyaml",
    "joblib":     "joblib",
}

print("\nPackage availability:")
all_ok = True
for import_name, install_name in required.items():
    try:
        mod = __import__(import_name)
        version = getattr(mod, "__version__", "n/a")
        print(f"  [OK]  {install_name} ({version})")
    except ImportError:
        print(f"  [MISSING]  {install_name}  ->  pip install {install_name}")
        all_ok = False

# Expected project folders
expected_dirs = [
    "data/raw/cmapss/FD001",
    "data/raw/cmapss/FD002",
    "data/raw/cmapss/FD003",
    "data/raw/cmapss/FD004",
    "docs",
    "notebooks/archive",
    "src/cmapss_rul",
    "scripts",
    "outputs/figures",
    "outputs/reports",
    "outputs/models",
    "outputs/predictions",
    "configs",
    "tests",
]

print("\nProject folder check:")
for d in expected_dirs:
    status = "[OK]" if os.path.isdir(d) else "[MISSING]"
    print(f"  {status}  {d}")

print()
if all_ok:
    print("All packages found. Environment looks good.")
else:
    print("Some packages are missing. Run:  pip install -r requirements.txt")
print("=" * 55)
