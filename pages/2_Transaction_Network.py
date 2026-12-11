import numpy as np, pandas as pd, streamlit as st
from src import data_loader as dl, graph_analysis as ga, visualization as vz, model_training as mt

vz.setup("Transaction Network")
df, meta = dl.require_data(); names = meta["names"]; A = len(names)
st.title("Transaction Network")
name, scores = mt.model_picker(st)
max_e = st.slider("Max transactions rendered", 100, 800, 400, 100)
tab = ga.get_account_table(); lab = tab["Laundering-labelled tx"].values

N = st.selectbox("Number of accounts (N)", [10, 20, 30, 50, 100, 150, 200], index=3)
sel = np.zeros(A, bool); sel[np.lexsort((-tab["Total"].values, -lab))[:N]] = True   # most laundering-labelled first, then busiest
sub = df[(sel[df["si"].values] | sel[df["di"].values]) & (df["si"].values != df["di"].values)]
pos, neg = sub[sub["y"] == 1], sub[sub["y"] == 0]
pos = pos.sample(min(len(pos), int(max_e * 0.7)), random_state=42) if len(pos) else pos
neg = neg.sample(min(len(neg), max_e - len(pos)), random_state=42) if len(neg) else neg
view = pd.concat([pos, neg])
st.caption(f"The {N} selected accounts are those with the most known laundering-labelled transactions (ties/remaining: busiest accounts). "
           "The graph shows every transaction touching them (capped; labelled ones kept first).")
if view.empty: st.warning("No transactions to draw."); st.stop()

g = view.groupby(["si", "di"]).agg(n=("y", "size"), lab=("y", "sum")).reset_index()
deg = {}
edges = []
for r in g.itertuples(index=False):
    u, v = names[r.si], names[r.di]; edges.append((u, v, vz.RED if r.lab > 0 else vz.GREEN, 1 + np.log1p(r.n), f"{u} → {v}<br>{r.n} tx, laundering-labelled: {int(r.lab)}"))
    for x in (r.si, r.di): deg[x] = deg.get(x, 0) + r.n
style = {names[x]: (vz.RED if lab[x] > 0 else vz.GREEN, min(10 + 5 * np.sqrt(d_) + (6 if sel[x] else 0), 44),
                    f"{names[x]}<br>known laundering-labelled tx: {lab[x]}{' · one of the N selected' if sel[x] else ''}") for x, d_ in deg.items()}
nodes = list(style); nred = sum(1 for n in nodes if style[n][0] == vz.RED)
vz.cards([("Accounts selected (N)", f"{N}"), ("Accounts drawn", f"{len(nodes):,}"), ("Transactions drawn", f"{len(view):,}"), ("Red accounts drawn", f"{nred:,}")])
st.markdown(f'<span class="mt-dot" style="background:{vz.RED}"></span>Account in laundering-labelled transactions / laundering-labelled transaction'
            f'<span class="mt-dot" style="background:{vz.GREEN}"></span>Normal account / transaction'
            '<span style="color:#9ca3af"> &nbsp;|&nbsp; arrow = sender → receiver; larger ring = one of the N accounts</span>', unsafe_allow_html=True)
vz.draw_graph(nodes, edges, style, height=640, key="net")

st.subheader("Top 10 most suspicious accounts")
if scores is None:
    st.info("No trained SVM yet. Showing the 10 accounts with the most known laundering-labelled transactions (ground truth, NOT model output).")
    if st.button("Train SVM now (linear kernel, 70/30 chronological split)"):
        with st.spinner("Building features and training (cached afterwards)…"): mt.train_all(df)
        st.rerun()
    t = tab.sort_values("Laundering-labelled tx", ascending=False).head(10)[["Account", "Laundering-labelled tx", "Fan-in", "Fan-out", "Total"]]
else:
    risk, fl = mt.account_risk(df, scores, A); r_ = pd.Series(risk)
    t = tab.assign(**{"SVM score": risk, "SVM prediction": np.where(risk > 0, "SUSPICIOUS", "NORMAL"), "SVM-flagged tx": fl}).loc[r_.nlargest(10).index]
    t = t[["Account", "SVM score", "SVM prediction", "SVM-flagged tx", "Laundering-labelled tx", "Fan-in", "Fan-out", "Total"]]
    st.caption(f"Ranked by SVM decision value (max over each account's out-of-sample transactions; {st.session_state.get('kernel', '')} kernel, model: {name}). Not a probability.")
st.dataframe(t, hide_index=True)
st.caption("To analyse one of these accounts, select it on the **Investigation** page.")
