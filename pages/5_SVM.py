
"""MoneyTrace SVM page: existing Linear/RBF comparison + custom solver comparison."""

import numpy as np
import pandas as pd
import streamlit as st
import time
import plotly.graph_objects as go

from src import data_loader as dl, model_training as mt, visualization as vz
from src import svm_solvers as sv

vz.setup("SVM")
df, meta = dl.require_data()
ss = st.session_state

st.title("SVM")

if not meta["has_label"]:
    st.error("No 'Is Laundering' column – supervised training is not possible.")
    st.stop()

st.caption(
    "Class-weighted SVM on causal features, chronological split. "
    "Each kernel is trained once per setting and cached; switching kernels "
    "never reuses the other's results."
)

# ================================================================
# EXISTING LINEAR VS RBF SVM PAGE — PRESERVED
# ================================================================

c1, c2, c3, c4 = st.columns(4)

kernel = c1.radio(
    "Kernel",
    ["linear", "rbf"],
    format_func={"linear": "Linear kernel", "rbf": "RBF kernel"}.get,
    horizontal=True,
    index=0 if ss.get("kernel", "linear") == "linear" else 1
)

frac = c2.slider("Train fraction (earliest tx)", 0.5, 0.9, 0.7, 0.05)
C = c3.select_slider("C", [0.01, 0.1, 1.0, 10.0], 1.0)

mx = c4.slider(
    "RBF max train rows", 5000, 40000, 20000, 5000,
    disabled=kernel != "rbf",
    help="Keeps all train positives; subsamples train negatives. "
         "Test set is never subsampled."
)

ctx = st.checkbox(
    "Add shared context features (payment format, cross-bank, cross-currency) "
    "to ALL configurations",
    True
)

key = (kernel, frac, C, mx if kernel == "rbf" else 0, ctx)

if key in ss.get("svm_cache", {}) or st.button(
    f"Train {kernel.upper()} SVM (3 configurations)",
    type="primary"
):
    try:
        with st.spinner(f"Training {kernel} SVM (features are cached)…"):
            res = mt.train_all(df, frac, kernel, C, mx, ctx)
    except (ValueError, MemoryError) as e:
        st.error(f"Training failed: {e}")
        st.stop()
else:
    st.info(
        f"No cached results for the {kernel.upper()} kernel with these "
        "settings. Click Train."
    )
    st.stop()

r0 = next(iter(res.values()))
assert r0["kernel"] == kernel

st.success(
    f"Showing **{'Linear' if kernel == 'linear' else 'RBF'} kernel** results "
    f"· scikit-learn model: {r0['model']} · test set {r0['n_test']:,} tx, "
    f"{int(r0['y_test'].sum())} laundering-labelled · "
    f"train rows used: {r0['n_train']:,}"
)

tbl = pd.DataFrame([
    {
        "Configuration": n,
        "Precision": r["m"]["precision"],
        "Recall": r["m"]["recall"],
        "F1": r["m"]["f1"],
        "PR-AUC": r["m"]["pr_auc"],
        "Features": r["n_feat"],
        "Train time (s)": r["t_train"],
        "Eval time (s)": r["t_eval"]
    }
    for n, r in res.items()
])

st.dataframe(
    tbl.style.format(
        {c: "{:.4f}" for c in ["Precision", "Recall", "F1", "PR-AUC"]}
        | {"Train time (s)": "{:.2f}", "Eval time (s)": "{:.2f}"}
    ),
    hide_index=True
)

st.caption(
    "Precision/recall/F1 use the SVM decision boundary (score > 0); "
    "PR-AUC of a random classifier ≈ prevalence "
    f"({100 * r0['prevalence']:.3f}%). "
    "PR curves and the research interpretation are on the Research Comparison page."
)

cols = st.columns(len(res))

for c, (n, r) in zip(cols, res.items()):
    c.plotly_chart(
        vz.heatmap(
            r["m"]["cm"],
            ["Normal", "Laundering"],
            ["Normal", "Laundering"],
            title=n.split(" +")[0],
            fmt="d",
            xt="Predicted",
            yt="Actual",
            scale="Reds"
        ),
        key="cm" + n
    )

st.subheader("Selected account")

a = dl.selected_account()

if not a:
    st.info(
        "No account selected yet. Open **Investigation** "
        "and select an account first."
    )
else:
    st.dataframe(
        mt.account_table_for(res, df, meta["names"].get_loc(a), a),
        hide_index=True
    )


# ================================================================
# NEW SUBSECTION: CUSTOM SVM VS LIBRARY LINEAR SVM
# ================================================================

st.divider()
st.header("Custom SVM vs Library Linear SVM")

st.caption(
    "Independent comparison of a NumPy Newton-CG implementation, "
    "sklearn LinearSVC and the actual CVXOPT primal quadratic-programming "
    "solver. All models use the same chronological split, feature "
    "configuration, training sample and training-only standardisation "
    "for the Newton-CG and LinearSVC comparison."
)

# ------------------------------------------------
# Settings
# ------------------------------------------------

with st.expander("Comparison settings", expanded=True):

    a, b, c = st.columns(3)

    solver_cfg = a.selectbox(
        "Feature configuration",
        list(mt.CONFIGS.keys()),
        index=2,
        key="solver_cfg"
    )

    solver_frac = b.slider(
        "Chronological train fraction",
        0.5, 0.9, 0.7, 0.05,
        key="solver_frac"
    )

    solver_C = c.select_slider(
        "Regularisation C",
        [0.01, 0.1, 1.0, 10.0],
        1.0,
        key="solver_C"
    )

    solver_ctx = st.checkbox(
        "Include shared context features",
        True,
        key="solver_ctx"
    )

    st.markdown("**Newton-CG and LinearSVC shared training limits**")

    x1, x2, x3 = st.columns(3)

    max_rows = x1.select_slider(
        "Maximum shared training rows",
        [10000, 25000, 50000, 100000, 200000],
        50000,
        key="solver_max_rows"
    )

    max_outer = x2.slider(
        "Maximum Newton iterations",
        5, 100, 50, 5,
        key="solver_outer"
    )

    max_cg = x3.slider(
        "Maximum CG iterations per Newton step",
        20, 500, 200, 20,
        key="solver_cg"
    )

    x1, x2, x3 = st.columns(3)

    gtol = x1.select_slider(
        "Relative gradient tolerance",
        [1e-4, 1e-5, 1e-6, 1e-8],
        1e-6,
        format_func=lambda v: f"{v:g}",
        key="solver_gtol"
    )

    newton_tl = x2.slider(
        "Newton-CG time limit (seconds)",
        10, 300, 120, 10,
        key="solver_ntl"
    )

    st.markdown("**CVXOPT quadratic programming limits**")

    x1, x2, x3 = st.columns(3)

    cvx_rows = x1.slider(
        "CVXOPT training subset",
        500, 6000, 2000, 500,
        key="solver_cvx_rows",
        help="CVXOPT uses a smaller reproducible stratified subset."
    )

    cvx_seed = x2.number_input(
        "CVXOPT random seed",
        0, 10000, 42, 1,
        key="solver_seed"
    )

    cvx_tl = x3.slider(
        "CVXOPT time limit (seconds)",
        10, 300, 120, 10,
        key="solver_ctl"
    )

    st.caption(
        "Newton-CG and LinearSVC receive exactly the same stratified "
        "training sample. CVXOPT receives a smaller stratified subset "
        "and is evaluated on the complete held-out test set. "
        "The training sample limits prevent expensive solvers from "
        "attempting to allocate memory for millions of transactions."
    )

# ------------------------------------------------
# Cache
# ------------------------------------------------

store = ss.setdefault("_memo", {})

base = (
    solver_cfg,
    solver_ctx,
    solver_frac,
    solver_C
)

K = {
    "info": ("solv", "info") + base + (max_rows,),
    "newton": ("solv", "newton") + base + (
        max_rows, max_outer, max_cg, gtol, newton_tl
    ),
    "lsvc": ("solv", "lsvc") + base + (max_rows,),
    "cvx": ("solv", "cvx") + base + (
        max_rows, cvx_rows, int(cvx_seed), cvx_tl
    )
}

missing = [
    k for k in ("newton", "cvx", "lsvc")
    if K[k] not in store
]


# ------------------------------------------------
# Preparation
# ------------------------------------------------

def prepare_solver_data():

    F = mt.get_features()
    parts = mt.CONFIGS[solver_cfg]

    X = pd.concat(
        [F[p] for p in parts]
        + ([F["context"]] if solver_ctx else []),
        axis=1
    )

    cols = list(X.columns)

    split = int(len(df) * solver_frac)

    if split <= 0 or split >= len(df):
        raise ValueError("Invalid chronological train/test split.")

    y = np.where(
        df["y"].to_numpy() > 0,
        1.0,
        -1.0
    )

    ytr_full = y[:split]
    yte = y[split:]

    if (
        np.sum(ytr_full > 0) == 0
        or np.sum(ytr_full < 0) == 0
        or np.sum(yte > 0) == 0
        or np.sum(yte < 0) == 0
    ):
        raise ValueError(
            "Train or test period lacks one of the classes. "
            "Change the chronological train fraction."
        )

    # Stratified sampling from the chronological training period.
    # The chronological boundary is never changed.
    idx = sv.stratified_sample_indices(
        ytr_full,
        max_rows,
        seed=42
    )

    ytr = ytr_full[idx]

    # Convert only the selected training rows and the held-out test
    # rows to dense float32 arrays.
    Xtr = X.iloc[idx].to_numpy(
        dtype=np.float32,
        copy=True
    )

    Xte = X.iloc[split:].to_numpy(
        dtype=np.float32,
        copy=True
    )

    del X

    Xtr, Xte, bad = sv.standardise(Xtr, Xte)

    info = {
        "n_train_total": len(ytr_full),
        "n_train": len(ytr),
        "n_test": len(yte),
        "pos_train": int(np.sum(ytr > 0)),
        "pos_test": int(np.sum(yte > 0)),
        "neg_train": int(np.sum(ytr < 0)),
        "n_feat": len(cols),
        "cols": cols,
        "nonfinite": bad,
        "sample_seed": 42
    }

    return Xtr, Xte, ytr, yte, info


# ------------------------------------------------
# Independent failure handling
# ------------------------------------------------

def attempt(fn):

    try:
        return fn()

    except MemoryError:
        return {
            "status": "failed",
            "message": "Out of memory.",
            "time": 0.0
        }

    except Exception as e:
        return {
            "status": "failed",
            "message": f"{type(e).__name__}: {e}",
            "time": 0.0
        }


def finish(res, Xtr, ytr, Xte, yte):

    if (
        res.get("w") is not None
        and np.all(np.isfinite(res["w"]))
        and np.isfinite(res.get("b", np.nan))
    ):

        res["metrics"] = sv.evaluate_linear(
            res["w"],
            res["b"],
            Xte,
            yte
        )

        if res.get("status") not in ("failed", "timeout"):
            res["train_J"] = sv.full_train_objective(
                res["w"],
                res["b"],
                Xtr,
                ytr,
                solver_C
            )

    elif res.get("status") not in ("failed", "timeout"):

        res.update(
            status="failed",
            message=res.get("message", "") + " (no finite model)"
        )

    return res


# ------------------------------------------------
# Explicit training button
# ------------------------------------------------

if st.button(
    "Train missing solvers" if missing else "All solver results cached",
    type="primary",
    disabled=not missing,
    key="solver_train_button"
):

    try:

        with st.spinner(
            "Preparing the shared chronological dataset and features..."
        ):

            Xtr, Xte, ytr, yte, info = prepare_solver_data()

        store[K["info"]] = info

        todo = {
            "newton": lambda: sv.train_newton_cg(
                Xtr,
                ytr,
                solver_C,
                "balanced",
                max_outer,
                max_cg,
                gtol,
                newton_tl
            ),

            "cvx": lambda: sv.train_cvxopt(
                Xtr,
                ytr,
                solver_C,
                cvx_rows,
                int(cvx_seed),
                cvx_tl
            ),

            "lsvc": lambda: sv.train_linearsvc(
                Xtr,
                ytr,
                solver_C
            )
        }

        labels = {
            "newton": "Custom NumPy Newton-CG",
            "cvx": "CVXOPT primal quadratic program",
            "lsvc": "sklearn LinearSVC"
        }

        for k in missing:

            with st.spinner(f"Training {labels[k]}..."):

                raw = attempt(todo[k])

                # One solver failure must not prevent the others.
                store[K[k]] = finish(
                    raw,
                    Xtr,
                    ytr,
                    Xte,
                    yte
                )

        del Xtr, Xte, ytr, yte

    except (ValueError, MemoryError) as e:

        st.error(f"Could not prepare comparison data: {e}")
        st.stop()


# ------------------------------------------------
# Results
# ------------------------------------------------

if K["info"] not in store:

    st.info(
        "No solver results for these settings yet. "
        "Click Train missing solvers."
    )
    st.stop()

info = store[K["info"]]

R = {
    "Custom Linear SVM (Newton-CG)": store.get(K["newton"]),
    "CVXOPT SVM (primal QP)": store.get(K["cvx"]),
    "Library Linear SVM (LinearSVC)": store.get(K["lsvc"])
}

R = {
    name: result
    for name, result in R.items()
    if result is not None
}

st.subheader("Training dataset")

st.write(
    f"Chronological training period: **{info['n_train_total']:,}** "
    f"transactions. Shared Newton-CG/LinearSVC sample: "
    f"**{info['n_train']:,}** transactions. "
    f"Held-out test period: **{info['n_test']:,}** transactions."
)

if info["nonfinite"]:
    st.caption(
        f"{info['nonfinite']:,} non-finite feature values were replaced "
        "with zero."
    )

st.caption(
    f"Shared training sample: {info['pos_train']:,} laundering and "
    f"{info['neg_train']:,} normal transactions. "
    f"Test set: {info['pos_test']:,} laundering transactions."
)

# ------------------------------------------------
# Status table
# ------------------------------------------------

st.subheader("Solver status")

status_rows = []

for name, r in R.items():

    used = (
        r["subset"]["n_used"]
        if "subset" in r
        else info["n_train"]
    )

    status_rows.append({
        "Model": name,
        "Status": r["status"].replace("_", " "),
        "Details": r.get("message", ""),
        "Training rows used": f"{used:,}",
        "Training time (s)": r.get("time")
    })

st.dataframe(
    pd.DataFrame(status_rows).style.format(
        {"Training time (s)": "{:.2f}"},
        na_rep="-"
    ),
    hide_index=True
)

# ------------------------------------------------
# Held-out evaluation
# ------------------------------------------------

st.subheader("Held-out test evaluation")

ok = {
    name: r
    for name, r in R.items()
    if "metrics" in r
}

if not ok:

    st.warning(
        "No model completed training successfully. "
        "Check the solver status above."
    )

else:

    majority_accuracy = 1 - info["pos_test"] / info["n_test"]

    ev = pd.DataFrame([
        {
            "Model": name,
            "Accuracy": r["metrics"]["accuracy"],
            "Precision": r["metrics"]["precision"],
            "Recall": r["metrics"]["recall"],
            "F1": r["metrics"]["f1"],
            "Training rows": (
                r["subset"]["n_used"]
                if "subset" in r
                else info["n_train"]
            ),
            "Training time (s)": r["time"]
        }
        for name, r in ok.items()
    ])

    st.dataframe(
        ev.style.format(
            {
                "Accuracy": "{:.4f}",
                "Precision": "{:.4f}",
                "Recall": "{:.4f}",
                "F1": "{:.4f}",
                "Training rows": "{:,}",
                "Training time (s)": "{:.2f}"
            }
        ),
        hide_index=True
    )

    st.caption(
        f"Every successful model is evaluated on the same "
        f"{info['n_test']:,} later transactions. "
        f"Predicting every transaction as Normal would achieve "
        f"accuracy {majority_accuracy:.4f}; therefore accuracy alone "
        "is not sufficient for this imbalanced dataset."
    )

    st.markdown("**Confusion matrices**")

    cols = st.columns(len(ok))

    for c, (name, r) in zip(cols, ok.items()):

        c.plotly_chart(
            vz.heatmap(
                r["metrics"]["cm"],
                ["Normal (-1)", "Laundering (+1)"],
                ["Normal (-1)", "Laundering (+1)"],
                title=name,
                fmt="d",
                xt="Predicted",
                yt="Actual",
                scale="Reds"
            ),
            key="solver_cm_" + name
        )


# ------------------------------------------------
# Custom SVM convergence
# ------------------------------------------------

st.subheader("Custom SVM convergence")

nt = R.get("Custom Linear SVM (Newton-CG)")

if nt is None or not nt.get("history"):

    st.info(
        "No Newton-CG convergence history is available. "
        "The custom solver may not have completed."
    )

else:

    H = pd.DataFrame(nt["history"])

    LAY = dict(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#151B23",
        margin=dict(l=0, r=0, t=40, b=0),
        height=300,
        xaxis_title="Outer iteration"
    )

    f1 = go.Figure(
        go.Scatter(
            x=H["iteration"],
            y=H["objective"],
            mode="lines+markers",
            name="Objective"
        )
    )

    f1.update_layout(
        title="Squared hinge objective",
        yaxis_title="J(w, b)",
        **LAY
    )

    f2 = go.Figure(
        go.Scatter(
            x=H["iteration"],
            y=H["grad_norm"],
            mode="lines+markers",
            name="Gradient norm"
        )
    )

    f2.update_layout(
        title="Gradient norm",
        yaxis_type="log",
        yaxis_title="||gradient||",
        **LAY
    )

    g1, g2 = st.columns(2)

    g1.plotly_chart(f1, key="custom_svm_objective")
    g2.plotly_chart(f2, key="custom_svm_gradient")

    Hc = H[H["iteration"] > 0]

    f3 = go.Figure(
        go.Bar(
            x=Hc["iteration"],
            y=Hc["cg_iterations"],
            name="CG iterations"
        )
    )

    f3.update_layout(
        title="Conjugate Gradient iterations",
        yaxis_title="Iterations",
        **LAY
    )

    f4 = go.Figure(
        go.Scatter(
            x=Hc["iteration"],
            y=Hc["cg_residual"],
            mode="lines+markers",
            name="CG residual"
        )
    )

    f4.update_layout(
        title="CG residual norm",
        yaxis_type="log",
        yaxis_title="Residual norm",
        **LAY
    )

    g3, g4 = st.columns(2)

    g3.plotly_chart(f3, key="custom_svm_cg_iterations")
    g4.plotly_chart(f4, key="custom_svm_cg_residual")

    grad0 = max(nt.get("grad_norm0", 0.0), 1e-300)
    grad_final = nt.get("grad_norm", 0.0)

    reduction = grad0 / max(grad_final, 1e-300)

    st.markdown(
        f"**Solver status:** `{nt['status']}`  \n"
        f"**Message:** {nt.get('message', '')}  \n"
        f"Outer iterations: {nt.get('outer_iterations', 0)} · "
        f"Total CG iterations: {int(H['cg_iterations'].sum())} · "
        f"Gradient reduction: {reduction:.2e}-fold · "
        f"Training time: {nt.get('time', 0.0):.2f}s"
    )

    with st.expander("Newton-CG iteration details"):

        st.dataframe(
            H,
            hide_index=True
        )


# ------------------------------------------------
# CVXOPT sample disclosure
# ------------------------------------------------

st.subheader("CVXOPT training disclosure")

cv = R.get("CVXOPT SVM (primal QP)")

if cv is None:

    st.info("CVXOPT has not been trained for these settings.")

else:

    s = cv.get("subset", {})

    st.write(
        f"CVXOPT training sample: **{s.get('n_used', 0):,}** "
        f"of **{s.get('n_train_total', 0):,}** shared training rows."
    )

    st.write(
        f"Laundering rows: {s.get('n_pos_used', 0):,} / "
        f"{s.get('n_pos_total', 0):,} · "
        f"Normal rows: {s.get('n_neg_used', 0):,} / "
        f"{s.get('n_neg_total', 0):,} · "
        f"Seed: {s.get('seed', cvx_seed)}"
    )

    st.caption(
        "CVXOPT solves the actual soft-margin primal quadratic program "
        "with explicit bias and slack variables. Sampling is stratified "
        "and importance-weighted. Its predictions are evaluated on the "
        "full held-out test set."
    )

    if cv["status"] == "optimal":

        st.success(
            f"CVXOPT reached an optimal solution after "
            f"{cv.get('iterations', 0)} iterations. "
            f"Primal objective: {cv.get('primal_obj', float('nan')):.6g} · "
            f"Dual objective: {cv.get('dual_obj', float('nan')):.6g} · "
            f"Duality gap: {cv.get('gap', float('nan')):.2e}"
        )

    else:

        st.warning(
            f"CVXOPT did not reach an optimal solution: "
            f"{cv.get('message', 'Unknown solver status')}."
        )


# ------------------------------------------------
# Formulation disclosure
# ------------------------------------------------

with st.expander("Mathematical formulations and fairness"):

    st.markdown(r"""
**Custom Newton-CG and sklearn LinearSVC**

Both use the squared hinge-loss objective:

\[
J(w,b)=\frac12\|w\|^2+
\frac C2\sum_i a_i
\max(0,1-y_i(w^Tx_i+b))^2
\]

where \(a_i\) is the balanced class weight.

The custom implementation uses an unregularised bias. LinearSVC uses
scikit-learn's liblinear implementation and is configured with \(C/2\)
to account for the factor \(1/2\) in the custom squared-loss objective.
Its intercept regularisation means the optimum can differ slightly.

**CVXOPT**

CVXOPT solves the primal soft-margin QP:

\[
\min_{w,b,\xi}
\frac12\|w\|^2+C\sum_i a_i\xi_i
\]

subject to:

\[
y_i(w^Tx_i+b)\geq 1-\xi_i
\]

\[
\xi_i\geq0
\]

This uses an L1 slack penalty, unlike the squared hinge objective used
by Newton-CG and LinearSVC. The objective values are therefore not
directly comparable across these formulations.

**Fairness and preprocessing**

- All models use the same chronological train/test boundary.
- Newton-CG and LinearSVC use the same training rows.
- Feature scaling is fitted on training rows only.
- All models are evaluated on the same complete held-out test set.
- CVXOPT uses a smaller reproducible stratified subset.
- No failed solver is silently replaced by another algorithm.
""")
