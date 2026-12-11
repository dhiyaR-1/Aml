"""Account features, motif detection, ego networks and causal (time-respecting) motif features."""
from __future__ import annotations
import numpy as np
import pandas as pd
import networkx as nx
from . import data_loader as dl


def account_table(df, names):
    A = len(names); si, di = df["si"].values, df["di"].values
    out, inn = np.bincount(si, minlength=A), np.bincount(di, minlength=A)
    pr = df[["si", "di"]].drop_duplicates()
    fo, fi = np.bincount(pr["si"].values, minlength=A), np.bincount(pr["di"].values, minlength=A)
    pos = df["y"].values == 1
    lab = np.bincount(si[pos], minlength=A) + np.bincount(di[pos], minlength=A)
    bank = np.empty(A, dtype=object); bank[di] = df["bank_d"].values; bank[si] = df["bank_s"].values
    return pd.DataFrame({"Account": names, "Bank": bank, "Incoming": inn, "Outgoing": out, "Total": inn + out,
                         "Fan-in": fi, "Fan-out": fo, "Laundering-labelled tx": lab})


def find_cycles(s, d, deg, maxlen=4, max_deg=200, max_paths=4_000_000):
    """Directed simple cycles of length 2..maxlen (<=4) via vectorised joins. Accounts with more than max_deg distinct
    counterparties are skipped (keeps the join tractable). Each cycle is reported once (starting at its smallest id)."""
    E = pd.DataFrame({"a": s, "b": d}); E = E[(deg[s] <= max_deg) & (deg[d] <= max_deg)]
    out = []; capped = False
    c2 = E.merge(E.rename(columns={"a": "b", "b": "a"}), on=["a", "b"]); c2 = c2[c2["a"] < c2["b"]]
    out += c2[["a", "b"]].to_numpy().tolist()
    if maxlen >= 3:
        P2 = E.rename(columns={"b": "m"}).merge(E.rename(columns={"a": "m", "b": "c"}), on="m"); P2 = P2[P2["a"] != P2["c"]]
        c3 = P2.merge(E.rename(columns={"a": "c", "b": "a"}), on=["c", "a"]); c3 = c3[(c3["a"] < c3["m"]) & (c3["a"] < c3["c"])]
        out += c3[["a", "m", "c"]].to_numpy().tolist()
        if maxlen >= 4:
            if len(P2) > max_paths: capped = True      # too many 2-paths: 4-cycles skipped
            else:
                c4 = P2.merge(P2, left_on=["c", "a"], right_on=["a", "c"], suffixes=("", "_2"))
                c4 = c4[(c4["m"] != c4["m_2"]) & (c4["a"] < c4["m"]) & (c4["a"] < c4["c"]) & (c4["a"] < c4["m_2"])]
                out += c4[["a", "m", "c", "m_2"]].to_numpy().tolist()
    return out, capped


def detect_motifs(df, names, k=5, hops=3, ksg=3, cycle_len=4, max_deg=200, max_inst=200):
    """Structural motifs on the unique directed edge set (self-loops removed). Indicators, NOT proof of laundering."""
    A = len(names)
    e = df.loc[df["si"] != df["di"], ["si", "di"]].drop_duplicates()
    s, d = e["si"].to_numpy(), e["di"].to_numpy()
    fi, fo = np.bincount(d, minlength=A), np.bincount(s, minlength=A)
    R = {}

    def inst(nodes, edges, title):
        return {"nodes": [names[i] for i in dict.fromkeys(nodes)], "edges": [(names[u], names[v]) for u, v in edges], "title": title}

    ids = np.flatnonzero(fi >= k); top = ids[np.argsort(-fi[ids])][:max_inst]; L = []
    for c in top:
        sd = s[d == c][:25]; L.append(inst([c, *sd], [(x, c) for x in sd], f"{names[c]}  <-  {fi[c]} distinct senders"))
    R["fan_in"] = dict(count=len(ids), nodes=set(ids.tolist()), instances=L, capped=False)

    ids = np.flatnonzero(fo >= k); top = ids[np.argsort(-fo[ids])][:max_inst]; L = []
    for c in top:
        rc = d[s == c][:25]; L.append(inst([c, *rc], [(c, x) for x in rc], f"{names[c]}  ->  {fo[c]} distinct receivers"))
    R["fan_out"] = dict(count=len(ids), nodes=set(ids.tolist()), instances=L, capped=False)

    cyc, capped = find_cycles(s, d, fi + fo, cycle_len, max_deg)
    L = [inst(cy, [(cy[i], cy[(i + 1) % len(cy)]) for i in range(len(cy))], f"Cycle of length {len(cy)}") for cy in cyc[:max_inst]]
    R["cycle"] = dict(count=len(cyc), nodes={n for cy in cyc for n in cy}, instances=L, capped=capped)

    relay = (fi == 1) & (fo == 1); mk = relay[s] & relay[d]
    Gr = nx.Graph(); Gr.add_edges_from(zip(s[mk].tolist(), d[mk].tolist()))
    pred, succ = {}, {}
    for u, v in zip(s.tolist(), d.tolist()):
        if relay[v]: pred[v] = u
        if relay[u]: succ[u] = v
    L, cnt, nodes = [], 0, set()
    for comp in nx.connected_components(Gr):
        if len(comp) + 1 < hops: continue
        cnt += 1; ed = {(pred[n], n) for n in comp if n in pred} | {(n, succ[n]) for n in comp if n in succ}
        nn = [x for ed_ in ed for x in ed_]; nodes |= set(nn)
        if len(L) < max_inst: L.append(inst(nn, sorted(ed), f"Relay chain of {len(comp) + 1} hops"))
    R["chain"] = dict(count=cnt, nodes=nodes, instances=L, capped=False)

    ids = np.flatnonzero((fi >= k) & (fo >= k)); top = ids[np.argsort(-(fi[ids] + fo[ids]))][:max_inst]; L = []
    for c in top:
        a, b = s[d == c][:10], d[s == c][:10]
        L.append(inst([c, *a, *b], [(x, c) for x in a] + [(c, x) for x in b], f"{names[c]}  ({fi[c]} in / {fo[c]} out)"))
    R["hub"] = dict(count=len(ids), nodes=set(ids.tolist()), instances=L, capped=False)

    mid = (fi >= 1) & (fi <= 3) & (fo >= 1) & (fo <= 3)
    e1 = pd.DataFrame({"S": s[mid[d]], "m": d[mid[d]]}); e2 = pd.DataFrame({"m": s[mid[s]], "T": d[mid[s]]})
    L, nodes, cnt = [], set(), 0
    if len(e1) and len(e2):
        mm = e1.merge(e2, on="m"); mm = mm[mm["S"] != mm["T"]]
        if len(mm):
            g = mm.groupby(["S", "T"])["m"].agg(list).reset_index(); g = g[g["m"].map(len) >= ksg]; cnt = len(g)
            for r in g.itertuples(index=False):
                nodes |= {r.S, r.T, *r.m}
                if len(L) < max_inst:
                    L.append(inst([r.S, *r.m, r.T], [(r.S, x) for x in r.m] + [(x, r.T) for x in r.m],
                                  f"{names[r.S]} => {len(r.m)} intermediaries => {names[r.T]}"))
    R["scatter_gather"] = dict(count=cnt, nodes=nodes, instances=L, capped=False)
    return R


def get_account_table():
    df, meta = dl.get_data()
    return dl.memo("acct_table", lambda: account_table(df, meta["names"]))


def get_motifs(k=5, hops=3, ksg=3):
    df, meta = dl.get_data()
    return dl.memo(("motifs", k, hops, ksg), lambda: detect_motifs(df, meta["names"], k, hops, ksg))


def get_events():
    df, _ = dl.get_data()
    return dl.memo("events", lambda: build_events(df))


def ego_edges(df, idx, hops=1, cap=300):
    """Transactions in the 1- or 2-hop neighbourhood of account idx (ego edges always kept first)."""
    ego = df[(df["si"].values == idx) | (df["di"].values == idx)]
    sub = ego
    if hops >= 2:
        nb = np.union1d(ego["si"].values, ego["di"].values)
        sub = df[df["si"].isin(nb) | df["di"].isin(nb)]
    if len(sub) <= cap:
        return sub, False
    if len(ego) >= cap:
        return ego.sample(cap, random_state=42), True
    rest = sub.drop(ego.index)
    return pd.concat([ego, rest.sample(cap - len(ego), random_state=42)]), True


# ---------------- causal features (only information strictly before each transaction) ----------------
def build_events(df):
    """Two events per transaction (sender/out, receiver/in), ordered by time. f = first time this (src,dst) pair is seen."""
    n = len(df); k = np.arange(n, dtype=np.int64); f = (~df.duplicated(["si", "di"])).to_numpy()
    ev = pd.DataFrame({"node": np.concatenate([df["si"].values, df["di"].values]), "k": np.concatenate([k, k]),
                       "role": np.r_[np.zeros(n, np.int8), np.ones(n, np.int8)], "f": np.concatenate([f, f])})
    return ev.sort_values(["k", "role"], kind="stable").reset_index(drop=True)


def causal_motif_features(df, ev):
    n = len(df); isin = (ev["role"].values == 1).astype(np.int8); f = ev["f"].values.astype(np.int8)
    c = pd.DataFrame({"in": isin, "out": 1 - isin, "ufi": f * isin, "ufo": f * (1 - isin)})
    prior = (c.groupby(ev["node"].values).cumsum() - c)          # counts BEFORE the current event
    side = lambda r: prior[ev["role"].values == r].reset_index(drop=True)
    S, D = side(0), side(1); X = pd.DataFrame(index=range(n))
    for nm, col in (("in", "in"), ("out", "out"), ("fanin", "ufi"), ("fanout", "ufo")):
        X["s_" + nm] = np.log1p(S[col].values); X["d_" + nm] = np.log1p(D[col].values)
    X["pair_prior"] = np.log1p(df.groupby(["si", "di"]).cumcount().values)
    first = pd.DataFrame({"si": df["si"].values, "di": df["di"].values, "rk": np.arange(n)}).drop_duplicates(["si", "di"])
    rev = pd.DataFrame({"si": df["di"].values, "di": df["si"].values}).merge(first, on=["si", "di"], how="left")
    X["reciprocal_prior"] = (rev["rk"].values < np.arange(n)).astype(np.float32)       # 2-cycle closing
    X["relay_s"] = ((S["in"].values > 0)).astype(np.float32)                             # sender already received funds
    X["scatter_s"] = (S["ufo"].values >= 3).astype(np.float32)
    X["gather_d"] = (D["ufi"].values >= 3).astype(np.float32)
    X["hub_d"] = ((D["ufi"].values >= 3) & (D["ufo"].values >= 3)).astype(np.float32)
    return X.astype(np.float32)


def get_edge_arrays():
    df, _ = dl.get_data()
    def b():
        e = df.loc[df["si"] != df["di"], ["si", "di"]].drop_duplicates(); A = len(dl.get_data()[1]["names"])
        return e, np.bincount(e["di"].values, minlength=A), np.bincount(e["si"].values, minlength=A)
    return dl.memo("edge_arrays", b)


def account_motifs(df, names, i, R, edges, fi, fo, flag, k=5, max_deg=200):
    """Motif occurrences AROUND one account, from the real data. Raw counts only - no invented weights."""
    A = len(names); s, d = edges["si"].to_numpy(), edges["di"].to_numpy(); me = names[i]
    pair = df["si"].values.astype(np.int64) * A + df["di"].values; y = df["y"].values
    rows = []

    def add(kind, occ, keys, nodes, feat):
        if occ and keys:
            m = np.isin(pair, np.fromiter(keys, np.int64))
            tx, lab, fl = int(m.sum()), int(y[m].sum()), (int(flag[m].sum()) if flag is not None else None)
        else: tx, lab, fl = 0, 0, (0 if flag is not None else None)
        rows.append({"Selected account": me, "Motif type": kind, "Detected": "yes" if occ else "no", "Occurrences": int(occ),
                     "Transactions involved": tx, "Connected accounts involved": len(set(nodes) - {i}) if occ else 0,
                     "Known laundering-labelled tx": lab, "SVM-flagged tx": fl, "Motif feature value (raw)": feat,
                     "Contribution to motif score": "see SVM contribution table below (linear kernel only)"})
    sn, rc = s[d == i], d[s == i]
    add("Fan-in", int(len(sn) >= k), {int(x) * A + i for x in sn}, sn.tolist(), f"{len(sn)} distinct senders (threshold {k})")
    add("Fan-out", int(len(rc) >= k), {i * A + int(x) for x in rc}, rc.tolist(), f"{len(rc)} distinct receivers (threshold {k})")
    hub = len(sn) >= k and len(rc) >= k
    add("Gather-distribute", int(hub), {int(x) * A + i for x in sn} | {i * A + int(x) for x in rc}, sn.tolist() + rc.tolist(), f"{len(sn)} in / {len(rc)} out (threshold {k} each)")
    mark = np.zeros(A, bool); mark[np.r_[sn, rc, i].astype(int)] = True; loc = edges[mark[s] | mark[d]]
    cyc, _ = find_cycles(loc["si"].to_numpy(), loc["di"].to_numpy(), fi + fo, 4, max_deg); cyc = [c for c in cyc if i in c]
    for L in (2, 3, 4):
        cs = [c for c in cyc if len(c) == L]
        add(f"Directed cycle (length {L})", len(cs), {c[j] * A + c[(j + 1) % L] for c in cs for j in range(L)}, [x for c in cs for x in c],
            f"{len(cs)} cycle(s) through the account" + ("" if fi[i] + fo[i] <= max_deg else " (account has >200 counterparties: skipped)"))
    for key, label in (("chain", "Multi-step relay chain"), ("scatter_gather", "Scatter-gather")):
        ins = [x for x in R[key]["instances"] if me in x["nodes"]]
        keys = {names.get_loc(u) * A + names.get_loc(v) for x in ins for u, v in x["edges"]}
        member = i in R[key]["nodes"]
        add(label, len(ins), keys, [names.get_loc(n) for x in ins for n in x["nodes"]],
            ("member" if member else "not a member") + (f"; {len(ins)} stored instance(s)" if member else "") +
            ("; only the first 200 instances are stored, count may be incomplete" if R[key]["count"] > len(R[key]["instances"]) and member else ""))
    return pd.DataFrame(rows)
