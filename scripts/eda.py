"""Exploratory analysis: lifetimes, sensor degradation trends, sensor-RUL correlation.

Writes PNG/CSV files to reports/eda/. For EDA only, the normalizer is fitted on the whole
training set; the modelling pipeline (phase2_prepare.py) fits it on train-split engines only.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import yaml  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.loader import load_subset  # noqa: E402
from src.data.preprocessing import MULTI_CONDITION_SUBSETS, Preprocessor  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--subset", default=None)
args = ap.parse_args()
cfg = yaml.safe_load(open("config.yaml"))
d = cfg["data"]
subset = (args.subset or d["subset"]).upper()
out = Path("reports/eda") / subset
out.mkdir(parents=True, exist_ok=True)

data = load_subset(subset, d["raw_dir"], d["rul_cap"])
pre = Preprocessor(per_condition=subset in MULTI_CONDITION_SUBSETS,
                   n_conditions=d.get("n_conditions", 6), constant_tol=d["constant_std_tol"],
                   seed=cfg["seed"]).fit(data.train)
df = pre.transform(data.train)
feats = pre.feature_cols_

# 1) lifetimes
life = data.train.groupby("engine_id")["cycle"].max()
plt.figure(figsize=(7, 4))
plt.hist(life, bins=20, color="#1f77b4", edgecolor="white")
plt.xlabel("Cycles to failure"); plt.ylabel("Engines"); plt.title(f"{subset}: engine lifetimes")
plt.tight_layout(); plt.savefig(out / "lifetimes.png", dpi=130); plt.close()

# 2) sensor trends vs cycles-to-failure (first 5 engines)
n = len(feats); cols = 4; rows = (n + cols - 1) // cols
fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 2.6 * rows), squeeze=False)
for ax in axes.ravel()[n:]:
    ax.axis("off")
for ax, s in zip(axes.ravel(), feats):
    for eid in sorted(df["engine_id"].unique())[:5]:
        g = df[df["engine_id"] == eid]
        ax.plot(g["rul_raw"], g[s], lw=0.8)
    ax.invert_xaxis(); ax.set_title(s, fontsize=9)
fig.suptitle(f"{subset}: normalized sensors vs cycles-to-failure (5 engines)")
fig.supxlabel("Remaining cycles (time runs left to right)")
fig.tight_layout(); fig.savefig(out / "sensor_trends.png", dpi=110); plt.close(fig)

# 3) Spearman correlation between each sensor and true RUL
corr = df[feats].rank().corrwith(df["rul_raw"].rank()).sort_values()
corr.to_csv(out / "sensor_rul_correlation.csv", header=["spearman_with_rul"])
plt.figure(figsize=(7, 4.5))
corr.plot.barh(color="#1f77b4"); plt.xlabel("Spearman correlation with RUL")
plt.title(f"{subset}: sensor vs RUL"); plt.tight_layout()
plt.savefig(out / "sensor_rul_correlation.png", dpi=130); plt.close()

print(f"Saved EDA to {out}")
print(f"Lifetime cycles: min={life.min()} median={int(life.median())} max={life.max()}")
print("Dropped constant columns:", pre.constant_cols_)
print("\nSpearman correlation with RUL (strongest first):")
print(corr.reindex(corr.abs().sort_values(ascending=False).index).round(3).to_string())
