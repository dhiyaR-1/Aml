"""Chronological, class-weighted SVM evaluation of motif / Markov / combined features."""
from __future__ import annotations
import time
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score)
from . import data_loader as dl
from . import graph_analysis as ga
from . import markov_analysis as mk

CONFIGS = {"Graph-motif features + SVM": ["motif"], "Markov-chain features + SVM": ["markov"],
           "Combined motif + Markov + SVM": ["motif", "markov"]}


def context_features(df):
    X = pd.get_dummies(df["fmt"], prefix="fmt").astype(np.float32)
    X["cross_bank"] = (df["bank_s"].values != df["bank_d"].values).astype(np.float32)
    X["cross_currency"] = (df["pay_cur"].values != df["recv_cur"].values).astype(np.float32)
    return X


def get_features():
    df, _ = dl.get_data()
    def build():
        ev = ga.get_events()
        return {"motif": ga.causal_motif_features(df, ev), "markov": mk.causal_markov_features(df, ev),
                "context": context_features(df)}
    return dl.memo("features", build)


def metrics_from(y, s, thr=0.0):
    p = (s > thr).astype(int)
    return dict(precision=precision_score(y, p, zero_division=0), recall=recall_score(y, p, zero_division=0),
                f1=f1_score(y, p, zero_division=0), pr_auc=average_precision_score(y, s),
                cm=confusion_matrix(y, p, labels=[0, 1]))


def evaluate(X, y, split, kernel="linear", C=1.0, max_train=20000, seed=42):
    Xv = X.to_numpy(np.float32); Xtr, Xte, ytr, yte = Xv[:split], Xv[split:], y[:split], y[split:]
    if ytr.sum() == 0 or yte.sum() == 0:
        raise ValueError("Train or test period contains no laundering-labelled transactions; change the split.")
    t0 = time.perf_counter(); sc = StandardScaler().fit(Xtr); idx = np.arange(len(ytr))
    if kernel == "linear":
        clf = LinearSVC(C=C, class_weight="balanced", dual=False, max_iter=5000, random_state=seed)
    else:   # RBF SVC is O(n^2): keep all train positives, subsample train negatives (test set is never subsampled)
        rng = np.random.RandomState(seed); pos, neg = np.flatnonzero(ytr == 1), np.flatnonzero(ytr == 0)
        neg = rng.choice(neg, min(len(neg), max(max_train - len(pos), 1000)), replace=False); idx = np.sort(np.r_[pos, neg])
        clf = SVC(C=C, kernel="rbf", gamma="scale", class_weight="balanced", cache_size=1000, random_state=seed)
    clf.fit(sc.transform(Xtr[idx]), ytr[idx]); t_train = time.perf_counter() - t0
    t1 = time.perf_counter(); s = clf.decision_function(sc.transform(Xte)); t_eval = time.perf_counter() - t1
    full = np.full(len(y), np.nan); full[split:] = s
    res = dict(scores=full, y_test=yte, s_test=s, m=metrics_from(yte, s), t_train=t_train, t_eval=t_eval, n_feat=X.shape[1],
               n_train=len(idx), n_test=len(yte), prevalence=yte.mean(), model=type(clf).__name__, kernel=kernel, cols=list(X.columns))
    if kernel == "linear":
        res.update(coef=clf.coef_[0].copy(), intercept=float(clf.intercept_[0]), mean=sc.mean_, scale=sc.scale_)
    return res


def pr_curve(res):
    p, r, _ = precision_recall_curve(res["y_test"], res["s_test"]); step = max(len(p) // 1500, 1)
    return r[::step], p[::step]


def model_picker(container):
    import streamlit as st
    res = st.session_state.get("results", {})
    if not res:
        container.caption("No SVM trained yet - model-flagged items unavailable.")
        return None, None
    opts = list(res); cur = st.session_state.get("model_sel")
    name = container.selectbox("Model used for SVM flags", opts, index=opts.index(cur) if cur in opts else len(opts) - 1)
    st.session_state["model_sel"] = name; return name, res[name]["scores"]


def train_all(df, frac=0.7, kernel="linear", C=1.0, mx=20000, ctx=True):
    """Train/evaluate the 3 configurations for ONE kernel; cached per setting so switching kernels never silently reuses the other."""
    import streamlit as st
    key = (kernel, frac, C, mx if kernel == "rbf" else 0, ctx); cache = st.session_state.setdefault("svm_cache", {})
    if key not in cache:
        F = get_features(); split = int(len(df) * frac); out = {}
        for nm, parts in CONFIGS.items():
            X = pd.concat([F[p] for p in parts] + ([F["context"]] if ctx else []), axis=1)
            out[nm] = evaluate(X, df["y"].values, split, kernel, C, mx); out[nm].update(parts=parts, ctx=ctx)
        cache[key] = out
    st.session_state["results"] = cache[key]; st.session_state["kernel"] = kernel
    st.session_state["run"] = dict(frac=frac, kernel=kernel, C=C, ctx=ctx)
    return cache[key]


def account_assessment(df, i, scores):
    """Account-level rule: score = MAX decision value over the account's out-of-sample (test-period) transactions
    (as sender or receiver); 'Suspicious' if at least one of them has decision value > 0. Not a probability."""
    if scores is None: return dict(status="no_model")
    sc = scores[np.flatnonzero((df["si"].values == i) | (df["di"].values == i))]; ok = sc[~np.isnan(sc)]
    if len(ok) == 0: return dict(status="no_oos", n_oos=0)
    return dict(status="ok", score=float(ok.max()), mean=float(ok.mean()), n_oos=len(ok), n_flag=int((ok > 0).sum()),
                pred="SUSPICIOUS" if (ok > 0).any() else "NORMAL")


def account_role_features(X, df, i):
    """Pipeline features of one account at each of its transactions (sender rows use s_*, receiver rows use d_*)."""
    out = []
    for role, col, pre in (("sender", "si", "s_"), ("receiver", "di", "d_")):
        idx = np.flatnonzero(df[col].values == i)
        keep = [c for c in X.columns if c.startswith(pre) or not c.startswith(("s_", "d_"))]
        Z = X.iloc[idx][keep].rename(columns=lambda c: c[2:] if c.startswith(pre) else c).reset_index(drop=True)
        Z.insert(0, "Role", role); Z.insert(0, "Tx #", idx); Z.insert(0, "Time", df["ts"].values[idx]); out.append(Z)
    return pd.concat(out).sort_values(["Tx #", "Role"]).reset_index(drop=True)


def flags(scores, thr=0.0):
    return np.nan_to_num(scores, nan=-np.inf) > thr


def account_risk(df, scores, A):
    ok = ~np.isnan(scores); si, di, sc = df["si"].values[ok], df["di"].values[ok], scores[ok]
    risk = np.full(A, -np.inf); np.maximum.at(risk, si, sc); np.maximum.at(risk, di, sc); risk[np.isinf(risk)] = np.nan
    fl = sc > 0
    return risk, np.bincount(si[fl], minlength=A) + np.bincount(di[fl], minlength=A)


def account_table_for(res, df, i, acct):
    rows = []
    for n_, r_ in res.items():
        S = account_assessment(df, i, r_["scores"])
        rows.append({"Configuration": n_, "Kernel": r_["kernel"], "Account": acct, "Decision score (max, out-of-sample)": S.get("score"),
                     "Prediction": S.get("pred", "NO PREDICTION (no out-of-sample tx)"), "Out-of-sample tx": S.get("n_oos", 0), "SVM-flagged tx": S.get("n_flag")})
    return pd.DataFrame(rows)


def feature_group(c):
    b = c[2:] if c.startswith(("s_", "d_")) else c
    if b == "fanin": return "Fan-in"
    if b == "fanout": return "Fan-out"
    return {"gather_d": "Gather flag (fan-in >= 3)", "scatter_s": "Scatter flag (fan-out >= 3)", "hub_d": "Gather-distribute",
            "reciprocal_prior": "Cycle (2-cycle closing)", "relay_s": "Relay (sender already received funds)"}.get(
        b, "Activity counts" if b in ("in", "out", "pair_prior") else "Context" if b.startswith(("fmt_", "cross_")) else "Markov")


def linear_contributions(res, df, i):
    """Exact decomposition for a LINEAR SVM: decision = sum_j w_j * z_j + b, evaluated on the account's highest-scoring
    out-of-sample transaction. Returns None for RBF (no such decomposition) or accounts without out-of-sample tx."""
    if not res or "coef" not in res: return None
    sc = res["scores"]; rows = np.flatnonzero(((df["si"].values == i) | (df["di"].values == i)) & ~np.isnan(sc))
    if len(rows) == 0: return None
    k = int(rows[np.argmax(sc[rows])]); F = get_features()
    x = pd.concat([F[p].iloc[[k]] for p in res["parts"]] + ([F["context"].iloc[[k]]] if res["ctx"] else []), axis=1).to_numpy(np.float64)[0]
    c = res["coef"] * (x - res["mean"]) / res["scale"]
    t = pd.DataFrame({"Feature": res["cols"], "Raw value": x, "Contribution": c}); t["Group"] = t["Feature"].map(feature_group)
    return t, k, res["intercept"], float(sc[k])
