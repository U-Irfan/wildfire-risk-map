"""Models. Every model has fit(train, val) and predict(arrays) -> scores,
where train / val / arrays are data.Arrays.

Flat models (LR, RF, LightGBM) use the flattened matrix (70 daily columns
+ fixed inputs). Sequence models (LSTM, GRU, TCN, Transformer) read the
10-day sequence (10 steps x 7 variables) and the fixed vector.

Model selection always uses 2019 AUPRC (validation year); 2020 is never used.
"""
import copy
import time
import warnings

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

# ---------------------------------------------------------------- flat models


class LR:
    name = "LR"

    def __init__(self, C=1.0):
        self.C = C

    def fit(self, train, val=None):
        self.m = LogisticRegression(C=self.C, max_iter=3000).fit(train.flat, train.y)
        return self

    def predict(self, a):
        return self.m.predict_proba(a.flat)[:, 1]


class RF:
    name = "RF"

    def __init__(self, max_depth=None, n_estimators=300, min_samples_leaf=5,
                 random_state=0, n_jobs=2):
        self.kw = dict(n_estimators=n_estimators, min_samples_leaf=min_samples_leaf,
                       max_depth=max_depth, random_state=random_state, n_jobs=n_jobs)

    def fit(self, train, val=None):
        self.m = RandomForestClassifier(**self.kw).fit(train.flat, train.y)
        return self

    def predict(self, a):
        return self.m.predict_proba(a.flat)[:, 1]


class LightGBM:
    """Gradient boosting. With val given and n_estimators > best found,
    early stopping (100 rounds) on 2019 AUPRC picks the number of trees, so
    2019 is used for model selection exactly as for the other models. With
    early_stopping=False the given n_estimators is used as is."""
    name = "LightGBM"

    def __init__(self, num_leaves=31, learning_rate=0.1, n_estimators=2000,
                 early_stopping=True, seed=0, n_jobs=2, **extra):
        # extra: further LGBMClassifier settings, e.g. subsample=0.8,
        # subsample_freq=1, colsample_bytree=0.8 so that seeds differ
        self.kw = dict(num_leaves=num_leaves, learning_rate=learning_rate,
                       n_estimators=n_estimators, random_state=seed,
                       n_jobs=n_jobs, verbose=-1, **extra)
        self.early_stopping = early_stopping

    def fit(self, train, val=None):
        import lightgbm as lgb
        warnings.filterwarnings("ignore", message=".*eval_set.*")
        self.m = lgb.LGBMClassifier(**self.kw)
        if self.early_stopping and val is not None:
            self.m.fit(train.flat, train.y, eval_set=[(val.flat, val.y)],
                       eval_metric="average_precision",
                       callbacks=[lgb.early_stopping(100, first_metric_only=True, verbose=False)])
            self.best_iteration = int(self.m.best_iteration_)
        else:
            self.m.fit(train.flat, train.y)
            self.best_iteration = self.kw["n_estimators"]
        return self

    def predict(self, a):
        return self.m.predict_proba(a.flat)[:, 1]


# ---------------------------------------------------------------- deep models

def _torch():
    import torch
    torch.set_num_threads(2)
    return torch


def build_net(arch, n_vars, n_fixed, hidden=64, layers=1, dropout=0.2,
              channels=64, d_model=64, heads=2):
    torch = _torch()
    nn = torch.nn

    class Head(nn.Module):
        def __init__(self, d_in):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(d_in + n_fixed, 32), nn.ReLU(),
                                     nn.Dropout(dropout), nn.Linear(32, 1))

        def forward(self, h, fixed):
            return self.net(torch.cat([h, fixed], 1)).squeeze(1)

    class RNN(nn.Module):
        def __init__(self, cell):
            super().__init__()
            self.rnn = cell(n_vars, hidden, num_layers=layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
            self.head = Head(hidden)

        def forward(self, seq, fixed):
            out, _ = self.rnn(seq)
            return self.head(out[:, -1], fixed)  # last hidden state (top layer)

    class TCN(nn.Module):
        """Causal dilated 1-D convolutions over the 10 days (kernel 3,
        dilations 1, 2, 4 -> receptive field 15 days >= 10)."""
        def __init__(self):
            super().__init__()
            mods, c_in = [], n_vars
            self.pads = []
            for i in range(layers):
                d = 2 ** i
                mods.append(nn.Conv1d(c_in, channels, 3, dilation=d))
                self.pads.append(2 * d)
                c_in = channels
            self.convs = nn.ModuleList(mods)
            self.drop = nn.Dropout(dropout)
            self.head = Head(channels)

        def forward(self, seq, fixed):
            x = seq.transpose(1, 2)  # (B, V, T)
            for conv, pad in zip(self.convs, self.pads):
                x = self.drop(torch.relu(conv(nn.functional.pad(x, (pad, 0)))))
            return self.head(x[:, :, -1], fixed)

    class Transformer(nn.Module):
        def __init__(self, T=10):
            super().__init__()
            self.inp = nn.Linear(n_vars, d_model)
            self.pos = nn.Parameter(torch.zeros(1, T, d_model))
            nn.init.normal_(self.pos, std=0.02)
            enc = nn.TransformerEncoderLayer(d_model, heads, dim_feedforward=2 * d_model,
                                             dropout=dropout, batch_first=True)
            self.enc = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
            self.head = Head(d_model)

        def forward(self, seq, fixed):
            h = self.enc(self.inp(seq) + self.pos)
            return self.head(h.mean(1), fixed)

    if arch == "LSTM":
        return RNN(nn.LSTM)
    if arch == "GRU":
        return RNN(nn.GRU)
    if arch == "TCN":
        return TCN()
    if arch == "Transformer":
        return Transformer()
    raise ValueError(arch)


class Deep:
    """Adam lr 1e-3, batch 256, BCEWithLogitsLoss, up to 60 epochs, early
    stopping (patience 6) on 2019 AUPRC keeping the best epoch. With
    epochs_fixed=k there is no early stopping: train exactly k epochs (used
    where the scored data must not choose the epoch, e.g. rolling-origin and
    spatial hold-outs)."""

    def __init__(self, arch="LSTM", seed=0, max_epochs=60, patience=6,
                 batch_size=256, lr=1e-3, epochs_fixed=None, verbose=False, **net_kw):
        self.arch, self.name = arch, arch
        self.seed, self.max_epochs, self.patience = seed, max_epochs, patience
        self.batch_size, self.lr, self.epochs_fixed = batch_size, lr, epochs_fixed
        self.net_kw, self.verbose = net_kw, verbose

    def fit(self, train, val=None):
        torch = _torch()
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.net = build_net(self.arch, train.seq.shape[2], train.fixed.shape[1], **self.net_kw)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        lossf = torch.nn.BCEWithLogitsLoss()
        S = torch.from_numpy(train.seq); F = torch.from_numpy(train.fixed)
        Y = torch.from_numpy(train.y.astype(np.float32))
        n = len(Y)
        n_ep = self.epochs_fixed or self.max_epochs
        best, best_ep, best_state, wait = -1.0, 0, None, 0
        self.history = []
        t0 = time.time()
        for ep in range(1, n_ep + 1):
            self.net.train()
            perm = torch.randperm(n)
            for i in range(0, n, self.batch_size):
                b = perm[i:i + self.batch_size]
                opt.zero_grad()
                loss = lossf(self.net(S[b], F[b]), Y[b])
                loss.backward()
                opt.step()
            if self.epochs_fixed is None and val is not None:
                ap = average_precision_score(val.y, self.predict(val))
                self.history.append(ap)
                if ap > best:
                    best, best_ep, wait = ap, ep, 0
                    best_state = copy.deepcopy(self.net.state_dict())
                else:
                    wait += 1
                    if wait >= self.patience:
                        break
            if self.verbose:
                print(f"  {self.arch} ep {ep} val AP {self.history[-1] if self.history else float('nan'):.4f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
        if best_state is not None:
            self.net.load_state_dict(best_state)
            self.best_epoch = best_ep
        else:
            self.best_epoch = n_ep
        self.train_seconds = time.time() - t0
        return self

    def predict(self, a, batch=8192):
        torch = _torch()
        self.net.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(a.y), batch):
                s = torch.from_numpy(np.ascontiguousarray(a.seq[i:i + batch]))
                f = torch.from_numpy(np.ascontiguousarray(a.fixed[i:i + batch]))
                out.append(torch.sigmoid(self.net(s, f)).numpy())
        return np.concatenate(out)


def make(name, **kw):
    if name == "LR":
        return LR(**kw)
    if name == "RF":
        return RF(**kw)
    if name == "LightGBM":
        return LightGBM(**kw)
    return Deep(arch=name, **kw)


# Grids that reproduce the original runs.
LR_GRID = [dict(C=c) for c in (0.01, 0.1, 1, 10)]
RF_GRID = [dict(max_depth=d) for d in (5, 10, 15, None)]
LGB_GRID = [dict(num_leaves=nl, learning_rate=lr) for nl in (15, 31, 63) for lr in (0.03, 0.1)]


def tune(name, grid, train, val, log=print):
    """Fit every config, return (best_config, best_model, best_val_scores, table)."""
    table, best = [], None
    for cfg in grid:
        t = time.time()
        m = make(name, **cfg).fit(train, val)
        p = m.predict(val)
        ap = average_precision_score(val.y, p)
        extra = {}
        if hasattr(m, "best_iteration"):
            extra["best_iteration"] = m.best_iteration
        if hasattr(m, "best_epoch"):
            extra["best_epoch"] = m.best_epoch
        table.append({"config": {k: v for k, v in cfg.items()}, "val_AUPRC": float(ap),
                      "seconds": round(time.time() - t, 1), **extra})
        log(f"  {name} {cfg} -> 2019 AUPRC {ap:.4f} ({time.time() - t:.0f}s) {extra}")
        if best is None or ap > best[0]:
            best = (ap, cfg, m, p)
    return best[1], best[2], best[3], table
