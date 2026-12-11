import numpy as np, pandas as pd, plotly.graph_objects as go, streamlit as st
from src import data_loader as dl, model_training as mt, visualization as vz

vz.setup("Research Comparison")
df, meta = dl.require_data()
st.title("Research Comparison")
st.markdown("**Question:** do Markov-chain features add detection capability beyond graph-motif features? Same data, same chronological split, same class-weighted SVM.")
if not meta["has_label"]: st.error("No 'Is Laundering' column – supervised evaluation is not possible."); st.stop()
_r = st.session_state.get("run")
if _r:
    split = int(len(df) * _r["frac"])
    st.caption(f"Kernel: **{_r['kernel']}** (C={_r['C']}). Chronological split: train = first {split:,} tx (≤ {df['ts'].iloc[split - 1]}), test = last {len(df) - split:,} tx (≥ {df['ts'].iloc[split]}). "
               "Features use only earlier events; labels and Patterns.txt are never features. Models are trained on the **SVM** page.")
res = st.session_state.get("results", {})
if not res: st.info("No results yet: train the models on the **SVM** page (linear or RBF)."); st.stop()
run = st.session_state.get("run", {}); st.caption(f"Results shown were produced with: {run}")
tbl = pd.DataFrame([{"Configuration": n, "Precision": r["m"]["precision"], "Recall": r["m"]["recall"], "F1": r["m"]["f1"], "PR-AUC": r["m"]["pr_auc"],
                     "Features": r["n_feat"], "Train time (s)": r["t_train"], "Eval time (s)": r["t_eval"]} for n, r in res.items()])
st.dataframe(tbl.style.format({c: "{:.4f}" for c in ["Precision", "Recall", "F1", "PR-AUC"]} | {"Train time (s)": "{:.2f}", "Eval time (s)": "{:.2f}"}), hide_index=True)
r0 = next(iter(res.values())); st.caption(f"Test set: {r0['n_test']:,} tx, {int(r0['y_test'].sum())} laundering-labelled ({100 * r0['prevalence']:.3f}%). "
                                          "PR-AUC of a random classifier ≈ prevalence. Precision/recall/F1 use the SVM decision boundary (score > 0).")
fig = go.Figure()
for n, r in res.items():
    rc, pr = mt.pr_curve(r); fig.add_trace(go.Scatter(x=rc, y=pr, mode="lines", name=f"{n} (AP={r['m']['pr_auc']:.3f})"))
fig.add_hline(y=r0["prevalence"], line_dash="dot", annotation_text="random baseline")
fig.update_layout(xaxis_title="Recall", yaxis_title="Precision", height=420, margin=dict(t=20)); st.plotly_chart(fig, key="pr")
cols = st.columns(len(res))
for c, (n, r) in zip(cols, res.items()):
    c.plotly_chart(vz.heatmap(r["m"]["cm"], ["Non-laund.", "Laundering"], ["Non-laund.", "Laundering"], title=n.split(" +")[0], fmt="d", xt="Predicted", yt="Actual", scale="Reds"), key="cm" + n)
best = tbl.sort_values("PR-AUC", ascending=False).iloc[0]; g = lambda s: tbl.loc[tbl["Configuration"].str.startswith(s), "PR-AUC"].iloc[0]
d_mk = g("Markov") - g("Graph"); d_cb = g("Combined") - g("Graph")
st.subheader("Interpretation")
st.write(f"On this single chronological split, **{best['Configuration']}** has the highest PR-AUC ({best['PR-AUC']:.3f}). Markov-only vs motif-only PR-AUC differs by "
         f"{d_mk:+.3f}; combined vs motif-only by {d_cb:+.3f}. A positive combined-vs-motif difference suggests the sequential features add information beyond the structural ones. "
         f"Caution: only {int(r0['y_test'].sum())} test positives, one split and one seed – treat small differences as unproven; repeat with other time splits before concluding.")

st.subheader("Selected account across the three configurations")
_a = dl.selected_account()
if not _a: st.info("No account selected yet. Open **Investigation** and select an account first.")
else:
    st.dataframe(mt.account_table_for(res, df, meta["names"].get_loc(_a), _a), hide_index=True)
    st.caption("Account score = highest decision value over its out-of-sample transactions; 'SUSPICIOUS' if any is > 0. Same account, same kernel, same split for every row.")
