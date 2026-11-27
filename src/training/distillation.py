"""Phase 5: knowledge distillation (LSTM teacher -> 1D-CNN student).

Loss = alpha * MSE(student, true_RUL) + (1 - alpha) * MSE(student, teacher_RUL).
Because both terms are squared errors, this equals (up to a constant) a single MSE against the
blended target  alpha * y + (1 - alpha) * teacher_pred,  which is how it is implemented here.
Validation (early stopping / model selection) always uses the TRUE labels.

Run:  python -m src.training.distillation [--subset FD001] [--alpha 0.5] [--epochs N]
"""
from __future__ import annotations

import argparse
from pathlib import Path

from tensorflow import keras

from src.training.train_student import build_student, finalize, fit_student, load_context
from src.training.train_teacher import predict_cycles


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default=None)
    ap.add_argument("--alpha", type=float, default=None, help="weight on true labels (0..1)")
    ap.add_argument("--epochs", type=int, default=None)
    args = ap.parse_args()
    cfg, subset, data, scale = load_context(args.subset)
    alpha = args.alpha if args.alpha is not None else cfg["distillation"]["alpha"]
    if not 0.0 <= alpha <= 1.0:
        raise SystemExit("alpha must be in [0, 1]")
    keras.utils.set_random_seed(cfg["seed"])

    teacher_path = Path("models/teacher") / subset / "teacher_lstm.keras"
    if not teacher_path.exists():
        raise SystemExit(f"{teacher_path} not found. Run: python -m src.training.train_teacher")
    teacher = keras.models.load_model(teacher_path)

    tr, va = data["train"], data["val"]
    t_train = predict_cycles(teacher, tr["X"]) / scale          # soft targets (inference mode)
    y_mix = alpha * (tr["y"] / scale) + (1.0 - alpha) * t_train

    s = cfg["student"]
    model = build_student(tr["X"].shape[1], tr["X"].shape[2], tuple(s["filters"]),
                          tuple(s["kernel_sizes"]), s["dense_units"], s["dropout"], s["l2"])
    hist, secs = fit_student(model, tr["X"], y_mix, va["X"], va["y"] / scale, s, args.epochs)
    finalize(model, hist, secs, "distilled", subset, scale, data, cfg,
             extra={"distillation_alpha": alpha, "teacher": str(teacher_path)})


if __name__ == "__main__":
    main()
