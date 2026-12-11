
import numpy as np
import streamlit as st

from src import data_loader as dl, visualization as vz
from src.early_detection import early_detection

vz.setup("Early Detection")
df, meta = dl.require_data()

st.header("Early Detection")
st.caption(
    "Identifies accounts whose recent transaction activity differs "
    "from their own historical patterns, using volume and counterparties."
)


def _activity():
    n = len(meta["names"])
    return (
        np.bincount(df["si"].to_numpy(), minlength=n)
        + np.bincount(df["di"].to_numpy(), minlength=n)
    )


counts = dl.memo("ed_counts", _activity)
total_accounts = int((counts > 0).sum())

c1, c2, c3 = st.columns(3)

num_accounts = c1.slider(
    "Accounts to analyse",
    1,
    max(total_accounts, 1),
    min(5000, total_accounts),
    step=max(1, min(1000, total_accounts))
)

max_tx = c2.select_slider(
    "Maximum transactions",
    [50_000, 100_000, 200_000, 300_000, 400_000, 500_000],
    value=200_000,
    format_func=lambda x: f"{x:,}"
)

history = c3.select_slider(
    "History window (active days)",
    [3, 5, 7, 10, 14, 21, 30],
    value=7
)

top = np.argsort(-counts, kind="stable")[:num_accounts]
sel = np.zeros(len(counts), dtype=bool)
sel[top] = True

sub = df[
    sel[df["si"].to_numpy()]
    | sel[df["di"].to_numpy()]
]

if len(sub) > max_tx:
    sub = sub.tail(max_tx)

if st.button("Run Early Detection", type="primary"):
    if sub.empty:
        st.warning("No transactions found.")
        st.stop()

    with st.spinner("Analysing transaction history..."):
        res = early_detection(
            sub,
            names=meta["names"],
            max_transactions=None,
            history_days=history,
            min_history=min(3, history)
        )

    st.session_state["ed_result"] = res

res = st.session_state.get("ed_result")

if res is None:
    st.info("Select your settings and run early detection.")
    st.stop()

if res.empty:
    st.warning("No results generated. Try selecting more accounts.")
    st.stop()

lv = res["Risk Level"].value_counts()

vz.cards([
    ("High Risk", f"{lv.get('HIGH', 0):,}"),
    ("Watch", f"{lv.get('WATCH', 0):,}"),
    ("Low Risk", f"{lv.get('LOW', 0):,}"),
    ("Insufficient History", f"{lv.get('INSUFFICIENT HISTORY', 0):,}")
], per_row=4)

st.subheader("Account Risk Assessment")

flt = st.selectbox(
    "Risk level",
    ["All", "HIGH", "WATCH", "LOW", "INSUFFICIENT HISTORY"]
)

shown = res if flt == "All" else res[res["Risk Level"] == flt]

st.dataframe(shown, hide_index=True)

st.download_button(
    "Download Results (CSV)",
    res.to_csv(index=False).encode("utf-8"),
    file_name="early_detection_results.csv",
    mime="text/csv"
)
