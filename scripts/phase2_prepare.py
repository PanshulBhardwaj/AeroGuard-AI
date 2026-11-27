"""Phase 2: build and save the processed dataset (windows + fitted preprocessor)."""
import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.preprocessing import build_dataset, save_dataset  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--subset", default=None, help="FD001..FD004 (default: config.yaml)")
args = ap.parse_args()

cfg = yaml.safe_load(open("config.yaml"))
d, w = cfg["data"], cfg["window"]
subset = (args.subset or d["subset"]).upper()

b = build_dataset(subset, d["raw_dir"], d["rul_cap"], w["length"], w["stride"], d["val_fraction"],
                  cfg["seed"], d.get("include_op_settings", False),
                  d.get("per_condition_norm", "auto"), d.get("n_conditions", 6), d["constant_std_tol"])
m = b["meta"]
out = save_dataset(b, Path(d["processed_dir"]) / subset)

print(f"=== {subset} processed -> {out} ===")
print("features ({}): {}".format(len(m["feature_cols"]), m["feature_cols"]))
print("dropped constant columns:", m["constant_cols"])
print("per-condition normalization:", m["per_condition"])
print(f"train engines: {len(m['train_engines'])} | val engines: {len(m['val_engines'])}")
for s in ("train", "val", "test"):
    X = b[s]["X"]
    print(f"{s:5s} X{X.shape}  y[min,max]=[{b[s]['y'].min():.0f}, {b[s]['y'].max():.0f}]"
          f"  finite={bool(np.isfinite(X).all())}")
print("train/val engine overlap:", set(m["train_engines"]) & set(m["val_engines"]) or "none")
print("test engines shorter than window (left-padded):", m["test_engines_left_padded"])
