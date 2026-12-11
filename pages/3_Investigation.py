
import numpy as np
import pandas as pd
import streamlit as st

from src import data_loader as dl, graph_analysis as ga, visualization as vz, model_training as mt

vz.setup("Account Investigation")
df, meta = dl.require_data()
names = meta["names"]

st.title("Investigation")
st.caption(
    "Ground-truth labels come from the dataset. SVM results are model predictions. "
    "A highlighted node is the account under investigation – not proof of laundering."
)

name, scores = mt.model_picker(st)

if scores is None:
    st.warning("No trained SVM yet – predictions unavailable (known labels are still shown).")
    if st.button("Train SVM now (linear, 70/30 chronological split)"):
        with st.spinner("Building causal features and training 3 models (cached afterwards)…"):
            mt.train_all(df)
        st.rerun()

tabA = ga.get_account_table()

if scores is not None:
    _risk, _ = mt.account_risk(df, scores, len(names))
    order = np.argsort(-np.where(np.isnan(_risk), -1e9, _risk))
else:
    order = np.lexsort((
        -tabA["Total"].values,
        -tabA["Laundering-labelled tx"].values
    ))

# Account selection — search bar removed
cands = list(names[order[:500]])

cur = st.session_state.get("selected_account")
if cur and cur not in cands:
    cands = [cur] + cands

acct = st.selectbox(
    "Select the account to investigate (list: most suspicious first)",
    cands,
    index=cands.index(cur) if cur in cands else None,
    placeholder="Choose an account…"
)

if not acct:
    st.info(
        "Select an account above. It becomes the global account used by "
        "Motifs, SVM, Markov and Research Comparison."
    )
    st.stop()

st.session_state["selected_account"] = acct
i = names.get_loc(acct)

flag = mt.flags(scores) if scores is not None else np.zeros(len(df), bool)
r = ga.get_account_table().iloc[i]
S = mt.account_assessment(df, i, scores)

rows = df[(df["si"].values == i) | (df["di"].values == i)]
nb = rows[rows["si"] != rows["di"]]
oth = np.where(nb["si"].values == i, nb["di"].values, nb["si"].values)

st.subheader("Account assessment")

if S["status"] == "ok":
    pred, sc, sub = (
        S["pred"],
        f"{S['score']:.3f}",
        f"max decision value over {S['n_oos']} out-of-sample tx (not a probability)"
    )
elif S["status"] == "no_oos":
    pred, sc, sub = (
        "No valid prediction",
        "n/a",
        "all its transactions are in the training period"
    )
else:
    pred, sc, sub = "No model trained", "n/a", "train the SVM first"

_c = {"SUSPICIOUS": vz.RED, "NORMAL": vz.GREEN}.get(pred.upper(), vz.NEUTRAL)

st.markdown(
    f'<div style="border-radius:12px;padding:16px 22px;'
    f'background:{_c};color:#fff;font-size:1.5rem;font-weight:700">'
    f'{acct} &nbsp;·&nbsp; {pred.upper()} &nbsp;·&nbsp; SVM score {sc}</div>',
    unsafe_allow_html=True
)

st.caption(
    f"Kernel: {st.session_state.get('kernel', '-')} · decision value, not a probability. "
    "Ground-truth labels are shown separately below."
)

vz.cards([
    ("Account", acct),
    ("SVM prediction", pred, f"model: {name or '-'}"),
    ("SVM decision score", sc, sub),
    ("Total transactions", f"{r['Total']:,}"),
    ("Incoming", f"{r['Incoming']:,}"),
    ("Outgoing", f"{r['Outgoing']:,}"),
    ("Unique connected accounts", f"{len(set(oth.tolist())):,}"),
    ("Fan-in / Fan-out", f"{r['Fan-in']} / {r['Fan-out']}"),
    ("Known laundering-labelled tx", f"{r['Laundering-labelled tx']:,}", "ground truth"),
    ("SVM-flagged tx", f"{S['n_flag']:,}" if S["status"] == "ok" else "n/a", "model predictions")
])

st.caption(
    "Rule: account score = highest SVM decision value among its out-of-sample "
    "(test-period) transactions; 'Suspicious' if at least one is > 0. "
    "Accounts with no test-period transactions get no prediction."
)

st.subheader("B · Transaction network")

max_n = 100

g = (
    nb.assign(o=oth, _f=flag[nb.index.values])
    .groupby("o")
    .agg(n=("y", "size"), lab=("y", "sum"), flg=("_f", "sum"))
    .reset_index()
)

keep = (
    g.sort_values(["lab", "flg", "n"], ascending=False)
    .head(max_n)["o"]
    .to_numpy()
)

view = nb[np.isin(oth, keep)]

if len(g) > max_n:
    st.caption(
        f"Showing {max_n} of {len(g)} connected accounts "
        "(known-laundering and SVM-flagged links first)."
    )

if view.empty:
    st.info("This account has no transactions with other accounts (only self-transfers or none).")
else:
    nodes, edges, style = vz.view_from_tx(view, names, flag)

    sset = set(nb.loc[nb["di"] == i, "si"])
    dset = set(nb.loc[nb["si"] == i, "di"])
    kp = set(keep.tolist())

    L = lambda ids: [names[x] for x in ids]

    ins = L([x for x in kp if x in sset and x not in dset])
    outs = L([x for x in kp if x in dset and x not in sset])
    both = L([x for x in kp if x in sset and x in dset])

    style[acct] = (
        vz.NAVY,
        40,
        f"{acct}<br><b>SELECTED ACCOUNT</b> (highlight ≠ verdict)"
    )

    vz.legend()

    st.caption(
        "Edge colour: red = known laundering-labelled (takes priority) · "
        "yellow = SVM-flagged · green = normal. Navy node = selected account. "
        "Left = senders to it, right = receivers from it."
    )

    vz.draw_graph(
        nodes,
        edges,
        style,
        pos=vz.ego_layout(acct, ins, outs, both),
        height=620,
        key="inv_graph",
        highlight=acct
    )

st.subheader("C · Tables")

t1, t2, t3 = st.tabs([
    "Connected accounts",
    "Transaction details",
    "Account features"
])

sent = nb.assign(
    o=oth,
    _s=nb["si"].values == i,
    _r=nb["di"].values == i,
    _f=flag[nb.index.values]
)

cn = (
    sent.groupby("o")
    .agg(
        Transactions=("y", "size"),
        Known_laundering_tx=("y", "sum"),
        SVM_flagged_tx=("_f", "sum"),
        s=("_s", "any"),
        r=("_r", "any")
    )
    .reset_index()
)

cn.insert(0, "Connected account", names[cn["o"].values])
cn.insert(
    1,
    "Direction",
    np.select(
        [cn["s"] & cn["r"], cn["s"]],
        ["Both", "Outgoing"],
        "Incoming"
    )
)

if scores is None:
    cn["SVM_flagged_tx"] = pd.array([None] * len(cn), dtype="Int64")

t1.dataframe(
    cn.drop(columns=["o", "s", "r"])
    .sort_values(
        ["Known_laundering_tx", "Transactions"],
        ascending=False
    )
    .rename(columns=lambda c: c.replace("_", " ")),
    hide_index=True
)

tv = vz.tx_view(rows, names, scores).rename(
    columns={"Laundering label": "Ground-truth label"}
)

if scores is None:
    tv["SVM prediction"] = "no model"
    tv["SVM decision score"] = np.nan
else:
    s_ = tv.pop("SVM score")
    tv["SVM prediction"] = np.where(
        s_.isna(),
        "no out-of-sample prediction",
        np.where(s_ > 0, "Suspicious", "Non-suspicious")
    )
    tv["SVM decision score"] = s_

# Original sender/receiver search retained
qq = t2.text_input("Search sender/receiver")

if qq:
    tv = tv[
        tv["From"].str.contains(qq, case=False, regex=False)
        | tv["To"].str.contains(qq, case=False, regex=False)
    ]

t2.dataframe(tv, hide_index=True)

with t3:
    st.markdown("**Account-level structural features**")

    st.dataframe(
        pd.DataFrame([
            r[["Incoming", "Outgoing", "Total", "Fan-in", "Fan-out"]]
        ]),
        hide_index=True
    )

    st.markdown(
        "**Pipeline features at each of this account's transactions** "
        "(graph-motif + Markov features; each value uses only earlier history; "
        "ground-truth labels are not features)"
    )

    with st.spinner("Computing causal features (cached)…"):
        F = mt.get_features()

    st.dataframe(
        mt.account_role_features(
            pd.concat([F["motif"], F["markov"]], axis=1),
            df,
            i
        ),
        hide_index=True
    )
