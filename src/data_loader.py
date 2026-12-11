"""Loading, validation, reproducible stratified sampling and session helpers."""
from __future__ import annotations
import glob, os
import numpy as np
import pandas as pd

MAX_TRANSACTIONS = 200_000   # hard cap on transactions used for ALL analysis
SEED = 42
CHUNK = 250_000
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ALIASES = {
    "ts": ["timestamp", "date", "datetime", "time"],
    "from_bank": ["from bank", "sender bank", "source bank"],
    "src_acct": ["account", "from account", "sender account", "source account"],
    "to_bank": ["to bank", "receiver bank", "destination bank"],
    "dst_acct": ["account.1", "to account", "receiver account", "destination account"],
    "amt_recv": ["amount received"], "recv_cur": ["receiving currency"],
    "amt_paid": ["amount paid"], "pay_cur": ["payment currency"],
    "fmt": ["payment format"], "label": ["is laundering", "is_laundering", "label"],
}
REQUIRED = ["ts", "from_bank", "src_acct", "to_bank", "dst_acct"]


class DataError(Exception):
    pass


def _rewind(src):
    if hasattr(src, "seek"):
        src.seek(0)
    return src


def detect_columns(src):
    try:
        head = pd.read_csv(_rewind(src), nrows=0)
    except Exception as e:  # noqa
        raise DataError(f"Could not read the file as CSV: {e}")
    low = {str(c).strip().lower(): c for c in head.columns}
    m = {k: next((low[a] for a in al if a in low), None) for k, al in ALIASES.items()}
    miss = [ALIASES[k][0] for k in REQUIRED if m[k] is None]
    if miss:
        raise DataError(f"Missing required column(s): {', '.join(miss)}. Columns found: {list(head.columns)}. "
                        "Expected the IBM AML layout (the 2nd 'Account' column is read as 'Account.1').")
    return m


def _sample_mask(src, m, max_n, seed):
    use = m["label"] or m["ts"]
    parts = []
    for ch in pd.read_csv(_rewind(src), usecols=[use], chunksize=CHUNK):
        s = ch[use]
        parts.append((pd.to_numeric(s, errors="coerce").fillna(0) > 0).to_numpy() if m["label"]
                     else np.zeros(len(s), bool))
    if not parts:
        raise DataError("The file contains no rows.")
    y = np.concatenate(parts); n = len(y)
    if n <= max_n:
        return np.ones(n, bool), n, False
    rng = np.random.RandomState(seed); keep = np.zeros(n, bool)
    if m["label"]:   # stratified: preserve laundering share, exactly max_n rows
        pos, neg = np.flatnonzero(y), np.flatnonzero(~y)
        n_pos = min(int(round(len(pos) * max_n / n)), len(pos)); n_neg = max_n - n_pos
        if n_neg > len(neg):
            n_neg = len(neg); n_pos = max_n - n_neg
        keep[rng.choice(pos, n_pos, replace=False)] = True
        keep[rng.choice(neg, n_neg, replace=False)] = True
    else:
        keep[rng.choice(n, max_n, replace=False)] = True
    return keep, n, True


def prepare(raw, m):
    c4 = [m[k] for k in ("from_bank", "src_acct", "to_bank", "dst_acct")]
    ts = pd.to_datetime(raw[m["ts"]], errors="coerce")
    ok = ts.notna() & raw[c4].notna().all(axis=1)
    dropped = int((~ok).sum())
    df = raw.loc[ok].reset_index(drop=True)
    orig_cols = list(df.columns)
    df["ts"] = ts[ok].reset_index(drop=True)
    s = lambda c: df[c].astype(str).str.strip()
    df["bank_s"], df["bank_d"] = s(m["from_bank"]), s(m["to_bank"])
    df["src"] = df["bank_s"] + "_" + s(m["src_acct"])     # bank + account => unique id (strings, zeros kept)
    df["dst"] = df["bank_d"] + "_" + s(m["dst_acct"])
    df["y"] = (pd.to_numeric(df[m["label"]], errors="coerce").fillna(0).gt(0).astype(np.int8)
               if m["label"] else np.zeros(len(df), np.int8))
    num = lambda k: pd.to_numeric(df[m[k]], errors="coerce") if m[k] else np.nan
    txt = lambda k: df[m[k]].fillna("NA").astype(str) if m[k] else "NA"
    df["amt_paid"], df["amt_recv"] = num("amt_paid"), num("amt_recv")
    df["pay_cur"], df["recv_cur"], df["fmt"] = txt("pay_cur"), txt("recv_cur"), txt("fmt")
    df = df.sort_values("ts", kind="stable").reset_index(drop=True)
    names = pd.Index(pd.unique(np.concatenate([df["src"].values, df["dst"].values])))
    df["si"] = names.get_indexer(df["src"]).astype(np.int32)
    df["di"] = names.get_indexer(df["dst"]).astype(np.int32)
    return df, names, orig_cols, dropped


def load_source(src, filename="uploaded.csv", max_n=MAX_TRANSACTIONS, seed=SEED):
    """Two passes: (1) labels only -> reproducible stratified row selection, (2) chunked read keeping selected rows."""
    m = detect_columns(src)
    keep, n_orig, sampled = _sample_mask(src, m, max_n, seed)
    str_cols = {m[k]: str for k in ("from_bank", "src_acct", "to_bank", "dst_acct")}
    out, off = [], 0
    for ch in pd.read_csv(_rewind(src), dtype=str_cols, chunksize=CHUNK):
        mk = keep[off:off + len(ch)]; off += len(ch)
        if mk.any():
            out.append(ch[mk])
    raw = pd.concat(out, ignore_index=True); del out
    n_sel = len(raw)
    df, names, orig_cols, dropped = prepare(raw, m); del raw
    pos = int(df["y"].sum())
    meta = dict(filename=filename, orig_n=n_orig, selected_n=n_sel, n=len(df), sampled=sampled, dropped=dropped,
                accounts=len(names), names=names, pos=pos, neg=len(df) - pos, has_label=m["label"] is not None,
                pct=100 * pos / max(len(df), 1), cols=m, orig_cols=orig_cols, max_n=max_n, seed=seed)
    return df, meta


def local_files():
    fs = glob.glob(os.path.join(BASE, "data", "**", "*.csv"), recursive=True)
    return sorted(fs, key=lambda f: ("trans" not in os.path.basename(f).lower(), f))


# ---------- session helpers (one selected dataset shared by every page) ----------
def set_data(df, meta):
    import streamlit as st
    st.session_state["data"] = (df, meta)
    st.session_state["_memo"] = {}
    st.session_state["results"] = {}
    st.session_state["selected_account"] = None
    st.session_state["svm_cache"] = {}


def get_data():
    import streamlit as st
    return st.session_state.get("data")


def require_data():
    import streamlit as st
    d = get_data()
    if d is None:
        st.warning("No dataset loaded yet. Open **Overview** and upload a CSV or load a local file.")
        st.stop()
    return d


def memo(key, fn):
    import streamlit as st
    store = st.session_state.setdefault("_memo", {})
    if key not in store:
        store[key] = fn()
    return store[key]


def selected_account():
    """The ONE globally selected investigation account (None if not chosen / not in current dataset)."""
    import streamlit as st
    d, a = get_data(), st.session_state.get("selected_account")
    return a if d and a in d[1]["names"] else None


def require_account():
    import streamlit as st
    require_data(); a = selected_account()
    if not a:
        st.info("No account selected yet. Open **Investigation** and select an account first.")
        st.stop()
    return a
