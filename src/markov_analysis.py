"""Markov-chain behavioural states per account and causal Markov features."""
from __future__ import annotations
import numpy as np
import pandas as pd
from . import data_loader as dl
from . import graph_analysis as ga

STATES = ["IN_NEW", "IN_REP", "OUT_NEW", "OUT_REP"]
STATE_DESC = {
    "IN_NEW": "Account RECEIVES money from a counterparty it has never received from before.",
    "IN_REP": "Account RECEIVES money from a counterparty it has already dealt with (repeat link).",
    "OUT_NEW": "Account SENDS money to a counterparty it has never paid before.",
    "OUT_REP": "Account SENDS money to a counterparty it has already paid (repeat link).",
}


def event_states(ev):
    f, r = ev["f"].values, ev["role"].values
    return np.where(r == 1, np.where(f, 0, 1), np.where(f, 2, 3)).astype(np.int8)


def get_states():
    return dl.memo("states", lambda: event_states(ga.get_events()))


def transition_counts(state, node, mask=None):
    """4x4 counts of consecutive-event transitions inside each account's own time-ordered sequence."""
    prev = pd.Series(state).groupby(node).shift(1).to_numpy(dtype=float)
    ok = ~np.isnan(prev)
    if mask is not None:
        ok &= mask
    C = np.zeros((4, 4)); np.add.at(C, (prev[ok].astype(int), state[ok].astype(int)), 1)
    return C


def to_prob(C):
    rs = C.sum(1, keepdims=True)
    return np.divide(C, rs, out=np.zeros_like(C), where=rs > 0)


def account_sequence(df, ev, state, node_i, names):
    idx = np.flatnonzero(ev["node"].values == node_i); k = ev["k"].values[idx]; role = ev["role"].values[idx]
    cp = np.where(role == 0, df["di"].values[k], df["si"].values[k])
    return pd.DataFrame({"Time": df["ts"].values[k], "Role": np.where(role == 0, "sender", "receiver"),
                         "Counterparty": names[cp], "State": [STATES[i] for i in state[idx]],
                         "Laundering label": df["y"].values[k]}), state[idx]


def causal_markov_features(df, ev):
    """Per account & event: previous state, share of past events in each state, and how (un)likely the current
    transition is under (a) a GLOBAL transition matrix and (b) the account's OWN history -- both built only from
    events strictly earlier in time (running counts), so nothing from the future or from labels is used."""
    st_ = event_states(ev); m = len(ev); node = ev["node"].values; ar = np.arange(m)
    prev = pd.Series(st_).groupby(node).shift(1).to_numpy(dtype=float)
    has = ~np.isnan(prev); p = np.nan_to_num(prev).astype(np.int64); cell = p * 4 + st_
    oh = np.zeros((m, 16), np.float32); r = np.flatnonzero(has); oh[r, cell[r]] = 1
    G = np.cumsum(oh, axis=0) - oh                                           # global prior transition counts
    gp = (G[ar, cell] + 1) / (np.stack([G[ar, p * 4 + j] for j in range(4)], 1).sum(1) + 4)
    P = pd.DataFrame(oh).groupby(node).cumsum().to_numpy() - oh              # account's own prior counts
    pp = (P[ar, cell] + 2 * gp) / (np.stack([P[ar, p * 4 + j] for j in range(4)], 1).sum(1) + 2)
    oh4 = np.eye(4, dtype=np.float32)[st_]
    occ = pd.DataFrame(oh4).groupby(node).cumsum().to_numpy() - oh4
    cnt = occ.sum(1, keepdims=True); occ = np.divide(occ, cnt, out=np.zeros_like(occ), where=cnt > 0)
    prev1 = np.zeros((m, 4), np.float32); prev1[r, p[r]] = 1
    F = np.hstack([prev1, occ, np.where(has, -np.log(gp), 0)[:, None], np.where(has, -np.log(pp), 0)[:, None],
                   has[:, None].astype(np.float32)]).astype(np.float32)
    cols = [f"prev_{s}" for s in STATES] + [f"occ_{s}" for s in STATES] + ["surprise_global", "surprise_own", "has_prev"]
    role = ev["role"].values
    S = pd.DataFrame(F[role == 0], columns=["s_" + c for c in cols]); D = pd.DataFrame(F[role == 1], columns=["d_" + c for c in cols])
    return pd.concat([S, D], axis=1)
