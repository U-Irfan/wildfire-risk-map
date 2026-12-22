"""Fixed model settings chosen on 2019 in E0/E1/E2, reused without
re-tuning by the later experiments (rolling-origin, spatial, learning
curves, importance, ablations)."""
from .io import load_json


def chosen(variant, model, fixed_epochs=False):
    """Config dict for make(model, **cfg). With fixed_epochs=True the deep
    model trains for the E0 best epoch without early stopping, and LightGBM
    uses the E1 number of trees without early stopping."""
    if model in ("LR", "RF"):
        return dict(load_json("reproduction")[variant][model]["best_config"])
    if model == "LightGBM":
        r = load_json("lightgbm")[variant]
        cfg = dict(r["best_config"])
        if fixed_epochs:
            cfg.update(n_estimators=int(r["best_iteration"]), early_stopping=False)
        return cfg
    if model == "LSTM":
        r = load_json("reproduction")[variant]["LSTM"]
        cfg = dict(r["best_config"])
        if fixed_epochs:
            cfg["epochs_fixed"] = int(r["best_epoch"])
        return cfg
    # other deep architectures: best E2 config
    r = load_json("deep")[variant][model]
    cfg = dict(r["best_config"])
    if fixed_epochs:
        key = ",".join(f"{k}={v}" for k, v in sorted(cfg.items())) + "|seed=0"
        cfg["epochs_fixed"] = int(r["runs"][key]["best_epoch"])
    return cfg
