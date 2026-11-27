"""Phase 1 smoke test: load FD001..FD004, print validation report and constant sensors."""
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.loader import SUBSETS, find_constant_columns, load_subset, validate_frame  # noqa: E402

cfg = yaml.safe_load(open("config.yaml"))["data"]

for name in SUBSETS:
    try:
        d = load_subset(name, cfg["raw_dir"], cfg["rul_cap"])
    except FileNotFoundError as e:
        print(f"[{name}] skipped: {e}")
        continue
    print(f"\n=== {name} ===")
    print("train:", validate_frame(d.train))
    print("test :", validate_frame(d.test))
    print("test engines with true RUL:", len(d.rul_test),
          "| RUL range:", int(d.rul_test.min()), "-", int(d.rul_test.max()))
    print("constant columns (train):", find_constant_columns(d.train, cfg["constant_std_tol"]))
