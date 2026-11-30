"""Train and evaluate the temporal risk models (Block 3, DL half — owner: Amin).

    python -m er_agent.learning.dl.train            # needs data/temporal.npz (python -m er_agent.learning.data_gen)

Compares, on the same stratified split of data/temporal.npz:
  * last-step baseline  — logistic regression on the LAST vitals only (what a snapshot ML model sees)
  * GRU and LSTM        — recurrent models over the whole trajectory
Key experiment: the 400 *pairs* with identical last-step vitals but opposite trends (deteriorating vs
recovering). A snapshot model cannot separate them by construction; a sequence model can.

Saves models/dl_gru.pt (deployed) + models/dl_lstm.pt, experiments/dl/results.{json,md}, report/figures/dl_*.png.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn

from er_agent.learning.dl.model import SeqRiskNet

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data" / "temporal.npz"
MODELS = ROOT / "models"
EXP = ROOT / "experiments" / "dl"
FIG = ROOT / "report" / "figures"
SEED = 42


def load(path: Path = DATA):
    d = np.load(path, allow_pickle=False)
    return {k: d[k] for k in d.files}


def norm_stats(X: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    v = X[mask]
    return v.mean(0), v.std(0) + 1e-6


def ece(proba: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    conf, pred = proba.max(1), proba.argmax(1)
    e = 0.0
    for lo in np.linspace(0, 1, bins, endpoint=False):
        m = (conf > lo) & (conf <= lo + 1 / bins)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def metrics(y, proba, classes) -> dict:
    pred = proba.argmax(1)
    return {"accuracy": round(accuracy_score(y, pred), 4),
            "macro_f1": round(f1_score(y, pred, average="macro"), 4),
            "recall": {c: round(r, 4) for c, r in zip(classes, recall_score(y, pred, average=None,
                                                                            labels=range(len(classes))))},
            "ece": round(ece(proba, y), 4),
            "confusion": confusion_matrix(y, pred, labels=range(len(classes))).tolist()}


def train_rnn(cell, Xtr, Ltr, ytr, Xva, Lva, yva, epochs=40, hidden=64, lr=3e-3, seed=SEED):
    torch.manual_seed(seed)
    model = SeqRiskNet(Xtr.shape[2], hidden, 1, 4, cell)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    w = torch.tensor(len(ytr) / (4 * np.bincount(ytr, minlength=4)), dtype=torch.float32)
    lossf = nn.CrossEntropyLoss(weight=w)
    Xtr_t, Ltr_t, ytr_t = map(torch.as_tensor, (Xtr, Ltr, ytr))
    Xva_t, Lva_t = torch.as_tensor(Xva), torch.as_tensor(Lva)
    best, best_state, hist = -1, None, []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(ytr_t))
        tot = 0.0
        for i in range(0, len(perm), 128):
            b = perm[i:i + 128]
            opt.zero_grad()
            loss = lossf(model(Xtr_t[b], Ltr_t[b]), ytr_t[b])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(b)
        model.eval()
        with torch.no_grad():
            pv = model(Xva_t, Lva_t).argmax(1).numpy()
        f1 = f1_score(yva, pv, average="macro")
        hist.append({"epoch": ep + 1, "train_loss": tot / len(ytr), "val_macro_f1": f1})
        if f1 > best:
            best, best_state = f1, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, hist


def predict_proba(model, X, L) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return torch.softmax(model(torch.as_tensor(X), torch.as_tensor(L)), 1).numpy()


def main() -> None:
    t0 = time.time()
    d = load()
    X, mask, L, y = d["X"].astype(np.float32), d["mask"], d["lengths"], d["y"]
    classes = [str(c) for c in d["classes"]]
    pair = d["pair_id"]
    idx = np.arange(len(y))
    # split by pair so both members of a pair stay in the same split
    groups = np.where(pair >= 0, pair, 10_000 + idx)
    ug = np.unique(groups)
    g_tr, g_te = train_test_split(ug, test_size=0.2, random_state=SEED)
    g_tr, g_va = train_test_split(g_tr, test_size=0.15, random_state=SEED)
    tr, va, te = (np.isin(groups, g) for g in (g_tr, g_va, g_te))
    mu, sd = norm_stats(X[tr], mask[tr])
    Xn = np.where(mask[..., None], (X - mu) / sd, 0.0).astype(np.float32)
    last = Xn[idx, L - 1]

    results: dict = {"classes": classes, "n": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum())}}
    # baseline: snapshot model on the last step
    sc = StandardScaler().fit(last[tr])
    lr = LogisticRegression(max_iter=2000, class_weight="balanced").fit(sc.transform(last[tr]), y[tr])
    p_last = lr.predict_proba(sc.transform(last[te]))
    results["last_step_logreg"] = metrics(y[te], p_last, classes)

    models, probas, hists = {}, {"last_step_logreg": p_last}, {}
    for cell in ("gru", "lstm"):
        m, h = train_rnn(cell, Xn[tr], L[tr], y[tr], Xn[va], L[va], y[va])
        models[cell], hists[cell] = m, h
        probas[cell] = predict_proba(m, Xn[te], L[te])
        results[cell] = metrics(y[te], probas[cell], classes)

    # pairs experiment (test split only): identical last step, different trend
    tp = te & (pair >= 0)
    pairs = {}
    for name, p in probas.items():
        pred = p.argmax(1)
        sub_y, sub_pred, sub_pair = y[te], pred, pair[te]
        m = sub_pair >= 0
        acc = float((sub_pred[m] == sub_y[m]).mean())
        # fraction of pairs whose two members get different predicted labels
        by = {}
        for pid, pr in zip(sub_pair[m], sub_pred[m]):
            by.setdefault(pid, []).append(pr)
        sep = np.mean([len(set(v)) > 1 for v in by.values() if len(v) == 2])
        pairs[name] = {"pair_accuracy": round(acc, 4), "pairs_separated": round(float(sep), 4)}
    truly_diff = np.mean([len(set(y[tp & (pair == k)])) > 1 for k in np.unique(pair[tp])])
    results["pairs"] = {"n_pairs_test": int(len(np.unique(pair[tp]))),
                        "pairs_with_different_true_label": round(float(truly_diff), 4), **pairs}

    # deploy GRU
    MODELS.mkdir(exist_ok=True)
    for cell, m in models.items():
        torch.save({"state_dict": m.state_dict(), "cell": cell, "hidden": 64, "mu": mu.tolist(), "sd": sd.tolist(),
                    "features": [str(f) for f in d["features"]], "classes": classes, "t_max": int(X.shape[1])},
                   MODELS / f"dl_{cell}.pt")
    EXP.mkdir(parents=True, exist_ok=True)
    results["history"] = hists
    results["train_time_s"] = round(time.time() - t0, 1)
    (EXP / "results.json").write_text(json.dumps(results, indent=2))
    _write_md(results)
    _figures(results, d, te, pair, probas, L, X)
    print(_summary(results))


def _summary(r: dict) -> str:
    lines = [f"{'model':<18} {'acc':>6} {'macroF1':>8} {'rec[Crit]':>9} {'ECE':>6} {'pairAcc':>8} {'pairsSep':>9}"]
    for k in ("last_step_logreg", "gru", "lstm"):
        m, p = r[k], r["pairs"][k]
        lines.append(f"{k:<18} {m['accuracy']:>6.3f} {m['macro_f1']:>8.3f} {m['recall']['Critical']:>9.3f} "
                     f"{m['ece']:>6.3f} {p['pair_accuracy']:>8.3f} {p['pairs_separated']:>9.3f}")
    lines.append(f"test pairs: {r['pairs']['n_pairs_test']}, with different true labels: "
                 f"{r['pairs']['pairs_with_different_true_label']:.3f}")
    return "\n".join(lines)


def _write_md(r: dict) -> None:
    (EXP / "results.md").write_text("# DL results (test split)\n\n```\n" + _summary(r) + "\n```\n")


def _figures(r, d, te, pair, probas, L, X) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    classes = r["classes"]
    # 1. confusion matrices
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, k in zip(axs, ("last_step_logreg", "gru", "lstm")):
        cm = np.array(r[k]["confusion"])
        ax.imshow(cm, cmap="Blues")
        for i in range(4):
            for j in range(4):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8)
        ax.set_xticks(range(4), classes, fontsize=7)
        ax.set_yticks(range(4), classes, fontsize=7)
        ax.set_title(f"{k}  (macro-F1 {r[k]['macro_f1']:.2f})", fontsize=9)
        ax.set_xlabel("predicted", fontsize=8)
    axs[0].set_ylabel("true", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "dl_confusion.png", dpi=150)
    plt.close(fig)
    # 2. training curves
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for k, h in r["history"].items():
        ax.plot([e["val_macro_f1"] for e in h], label=f"{k.upper()} val macro-F1")
    ax.set_xlabel("epoch")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "dl_training.png", dpi=150)
    plt.close(fig)
    # 3. one test pair: identical last step, opposite trends
    ids = np.unique(pair[te & (pair >= 0)])
    y = d["y"]
    k = next((k for k in ids if len(set(y[pair == k])) > 1), ids[0])
    members = np.where(pair == k)[0]
    feats = [str(f) for f in d["features"]]
    fig, axs = plt.subplots(1, 3, figsize=(11, 3))
    for ax, f in zip(axs, ("hr", "sbp", "spo2")):
        fi = feats.index(f)
        for mi in members:
            ax.plot(range(1, L[mi] + 1), X[mi, :L[mi], fi], marker="o", ms=3,
                    label=f"{d['traj_names'][d['traj_type'][mi]]} (true {classes[y[mi]]})")
        ax.set_title(f)
        ax.set_xlabel("t")
    axs[0].legend(fontsize=7)
    fig.suptitle("Same last-step vitals, opposite trajectories", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "dl_pair_example.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
