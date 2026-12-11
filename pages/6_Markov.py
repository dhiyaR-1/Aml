import numpy as np, pandas as pd, streamlit as st
from src import data_loader as dl, graph_analysis as ga, markov_analysis as mk, visualization as vz, model_training as mt

vz.setup("Markov Analysis")
df, meta = dl.require_data(); names = meta["names"]
st.title("Markov Chain Analysis")
st.markdown("""A **Markov chain** models movement between a fixed set of *states*; the probability of the next state depends only on the current one.
Here the state describes **what an account just did**, and the chain is that account's own time-ordered sequence of events.""")
st.dataframe(pd.DataFrame({"State": mk.STATES, "Meaning": [mk.STATE_DESC[s] for s in mk.STATES]}), hide_index=True)
st.caption("'NEW' = first time this exact sender→receiver pair appears so far; 'REP' = the pair was seen before.")
ev, state = ga.get_events(), mk.get_states(); node = ev["node"].values
acct = dl.selected_account()
st.header("Selected account – Markov analysis")
if not acct: st.info("No account selected yet. Open **Investigation** and select an account first.")
else:
    i = names.get_loc(acct); seq, s_i = mk.account_sequence(df, ev, state, i, names)
    st.markdown(f"**Account:** `{acct}` – each transaction it takes part in becomes one event (as sender → OUT_*, as receiver → IN_*), "
                "labelled NEW/REP by whether that counterparty pair is new. Consecutive events form this account's chain.")
    Ca = mk.transition_counts(s_i, np.zeros(len(s_i), int)); Pa = mk.to_prob(Ca)
    vz.cards([("Events in sequence", f"{len(seq):,}"), ("Transitions", f"{int(Ca.sum()):,}"), ("Distinct states visited", f"{len(set(s_i.tolist()))} / 4")])
    st.markdown("**State sequence (time-ordered)**"); st.dataframe(seq, hide_index=True)
    st.caption("'Laundering label' is ground truth shown for reference only; it is not a Markov or model input.")
    if Ca.sum() == 0: st.info("Fewer than two events: this account has no transitions, so no matrices or probabilities.")
    else:
        a, b = st.columns(2)
        a.plotly_chart(vz.heatmap(Ca, mk.STATES, title="Transition counts (this account)", fmt=".0f"), key="ac")
        b.plotly_chart(vz.heatmap(Pa, mk.STATES, title="Transition probabilities (this account)", fmt=".2f"), key="ap")
        st.latex(r"P(j\mid i)=\frac{\text{count}(i\to j)}{\sum_k \text{count}(i\to k)}")
        st.plotly_chart(vz.state_diagram(Pa, mk.STATES), key="adiag")
        r_, c_ = np.unravel_index(np.argmax(Ca), Ca.shape)
        st.write(f"**Worked example:** from {mk.STATES[r_]} the account made {int(Ca[r_].sum())} transitions; {int(Ca[r_, c_])} went to {mk.STATES[c_]}, "
                 f"so P({mk.STATES[c_]} | {mk.STATES[r_]}) = {int(Ca[r_, c_])}/{int(Ca[r_].sum())} = {Pa[r_, c_]:.2f}.")
    st.markdown("**Markov features the SVM pipeline computed for this account** (at each of its transactions; only earlier history is used)")
    st.caption("prev_* = previous state · occ_* = share of past events in each state · surprise_global / surprise_own = −log probability of the current transition "
               "under the running global matrix / this account's own running matrix · has_prev = a previous event exists.")
    with st.spinner("Computing causal features (cached)…"): F = mt.get_features()
    st.dataframe(mt.account_role_features(F["markov"], df, i), hide_index=True)

st.divider(); st.header("Dataset-wide context (not specific to the selected account)")
yev = df["y"].values[ev["k"].values]
scope = st.radio("Events included", ["All events", "Events of laundering-labelled transactions", "Events of non-laundering transactions"], horizontal=True)
mask = {"All events": None, "Events of laundering-labelled transactions": yev == 1, "Events of non-laundering transactions": yev == 0}[scope]
C = mk.transition_counts(state, node, mask); P = mk.to_prob(C)
if C.sum() == 0: st.warning("No transitions in this scope.")
else:
    a, b = st.columns(2)
    a.plotly_chart(vz.heatmap(C, mk.STATES, title="Global transition counts", fmt=".0f"), key="hc")
    b.plotly_chart(vz.heatmap(P, mk.STATES, title="Global transition probabilities", fmt=".2f"), key="hp")
    st.caption("Label-based scopes are descriptive only; labels are never used to build model features.")
