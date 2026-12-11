import numpy as np, pandas as pd, plotly.express as px, streamlit as st
from src import data_loader as dl, graph_analysis as ga, visualization as vz, model_training as mt

vz.setup("Graph Motifs")
df, meta = dl.require_data(); names = meta["names"]; A = len(names)
st.title("Graph Motif Analysis")
st.caption("Motifs are structural indicators computed on distinct sender→receiver edges (self-transfers excluded). They are NOT proof of laundering.")
c1, c2, c3 = st.columns(3)
k = c1.slider("Min distinct counterparties (fan / hub)", 2, 30, 2); hops = c2.slider("Min hops (relay chain)", 3, 8, 3)
ksg = c3.slider("Min intermediaries (scatter-gather)", 2, 10, 3)
with st.spinner("Detecting motifs on the selected dataset…"):
    R = ga.get_motifs(k, hops, ksg)

acct = dl.selected_account()
st.header("Selected account – motif analysis")
EXPL = {"Fan-in": "Many distinct senders pay this account (collection point).", "Fan-out": "This account pays many distinct receivers (dispersal).",
        "Gather-distribute": "The account both gathers from many senders and redistributes to many receivers.",
        "Directed cycle": "Money can travel from the account through others and return to it.",
        "Multi-step relay chain": "The account sits on a path of pass-through accounts (one sender, one receiver each).",
        "Scatter-gather": "A source splits funds across a few intermediaries that all pay the same target."}
if not acct:
    st.info("No account selected yet. Open **Investigation** and select an account first.")
else:
    _, scores = mt.model_picker(st); flag = mt.flags(scores) if scores is not None else None
    e, fi, fo = ga.get_edge_arrays()
    with st.spinner("Finding motifs around the selected account…"):
        at = ga.account_motifs(df, names, names.get_loc(acct), R, e, fi, fo, flag, k)
    st.markdown(f"**Account:** `{acct}` · thresholds from the sliders above. Values are raw counts/features, **not** proven contributions or percentages.")
    if flag is None: st.caption("SVM-flagged columns show n/a until an SVM is trained (Account Investigation or Research Comparison).")
    st.dataframe(at.assign(**{"SVM-flagged tx": pd.array(at["SVM-flagged tx"].tolist(), dtype="Int64")}), hide_index=True)
    st.plotly_chart(px.bar(at, x="Motif type", y="Occurrences", color="Detected", color_discrete_map={"yes": vz.RED, "no": vz.NEUTRAL},
                           title="Motif occurrences around the selected account").update_layout(height=340, margin=dict(t=40)), key="acct_bar")
    for _, rw in at.iterrows():
        base_ = rw["Motif type"].split(" (")[0]
        st.markdown(f"- **{rw['Motif type']}** – {'detected' if rw['Detected'] == 'yes' else 'not detected'}: {EXPL[base_]} _{rw['Motif feature value (raw)']}_")
    st.subheader("Contribution to this account's SVM score")
    _res = st.session_state.get("results", {}).get(st.session_state.get("model_sel"))
    lc = mt.linear_contributions(_res, df, names.get_loc(acct)) if _res else None
    if lc is None:
        st.info("Exact per-motif contributions exist only for a trained LINEAR kernel (decision value = Σ weight × standardised feature + intercept) "
                "and an account with out-of-sample transactions. Train a linear SVM on the SVM page; until then the raw counts above are shown.")
    else:
        ct, kk, b0, sc0 = lc; ct = ct[~ct["Group"].isin(["Markov", "Context"])]
        gsum = ct.groupby("Group", as_index=False)["Contribution"].sum()
        st.caption(f"Linear SVM, model '{st.session_state.get('model_sel')}', evaluated on this account's highest-scoring out-of-sample transaction (tx #{kk}), decision value {sc0:.3f}. "
                   "Positive = pushes towards SUSPICIOUS. Markov/context features also contribute to the total and are omitted here.")
        st.dataframe(ct.sort_values("Contribution", key=abs, ascending=False), hide_index=True)
        st.plotly_chart(px.bar(gsum, x="Group", y="Contribution", title="Motif feature groups: contribution to the decision value").update_layout(height=340, margin=dict(t=40)), key="acct_contrib")
    st.caption("Motifs are structural indicators, not evidence of laundering. No validated per-motif scoring method exists in this project, so none is shown.")
