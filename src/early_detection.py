import numpy as np
import pandas as pd


def _parse_timestamp(series):
    """Convert timestamps into datetime values."""
    if pd.api.types.is_numeric_dtype(series):
        values = pd.to_numeric(series, errors="coerce")
        median = values.dropna().abs().median()
        if pd.isna(median):
            return pd.to_datetime(series, errors="coerce", utc=True)
        if median > 1e17:
            unit = "ns"
        elif median > 1e14:
            unit = "us"
        elif median > 1e11:
            unit = "ms"
        else:
            unit = "s"
        return pd.to_datetime(values, unit=unit, errors="coerce", utc=True)
    return pd.to_datetime(series, errors="coerce", utc=True)


def _calculate_history(values, window, min_history):
    """
    Historical mean and standard deviation from cumulative sums.
    Only previous active days are used as history (the current day is excluded).
    """
    n = len(values)
    means = np.full(n, np.nan, dtype=np.float64)
    stds = np.full(n, np.nan, dtype=np.float64)
    if n <= min_history:
        return means, stds

    prefix = np.empty(n + 1, dtype=np.float64)
    prefix_sq = np.empty(n + 1, dtype=np.float64)
    prefix[0] = 0.0
    prefix_sq[0] = 0.0
    np.cumsum(values, out=prefix[1:])
    np.cumsum(values * values, out=prefix_sq[1:])

    end = np.arange(n)
    start = np.maximum(0, end - window)
    count = end - start
    valid = count >= min_history

    sums = prefix[end] - prefix[start]
    sums_sq = prefix_sq[end] - prefix_sq[start]
    means[valid] = sums[valid] / count[valid]

    variance = np.zeros(n, dtype=np.float64)
    # max(count - 1, 1) avoids a divide-by-zero when min_history == 1
    variance[valid] = (sums_sq[valid] - (sums[valid] ** 2 / count[valid])) / np.maximum(count[valid] - 1, 1)
    stds[valid] = np.sqrt(np.maximum(variance[valid], 0))
    return means, stds


def _calculate_anomaly_scores(daily, features, history_days, min_history):
    """Calculate anomaly scores account by account."""
    scores = {f: np.zeros(len(daily), dtype=np.float64) for f in features}
    enough_history = np.zeros(len(daily), dtype=bool)
    account_groups = daily.groupby("account", sort=False).indices

    for positions in account_groups.values():
        positions = np.asarray(positions)
        enough_history[positions] = np.arange(len(positions)) >= min_history
        for feature in features:
            values = daily[feature].to_numpy(dtype=np.float64)[positions]
            means, stds = _calculate_history(values, history_days, min_history)
            m0 = np.nan_to_num(means, nan=0.0)
            scale = np.maximum(np.nan_to_num(stds, nan=0.0), m0 * 0.1 + 1)
            z = np.maximum(0, (values - m0) / scale)
            scores[feature][positions] = np.clip(z, 0, 5) / 5
    return scores, enough_history


def early_detection(df, names=None, max_transactions=500_000, history_days=7, min_history=3):
    """
    Early detection of unusual account transaction behaviour.

    Required columns: ts (timestamp), si (sender index), di (receiver index).
    The model does not use Is Laundering labels.
    max_transactions: cap on rows processed (None = all).
    history_days: number of previous active days used for comparison.
    """
    required = {"ts", "si", "di"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if df.empty:
        return pd.DataFrame()
    if min_history < 1 or history_days < min_history:
        raise ValueError("history_days must be >= min_history, and min_history must be at least 1.")

    original_count = len(df)
    work = (df[["ts", "si", "di"]].tail(max_transactions) if max_transactions is not None
            else df[["ts", "si", "di"]]).copy()
    processed_count = len(work)

    work["ts"] = _parse_timestamp(work["ts"])
    work.dropna(subset=["ts", "si", "di"], inplace=True)
    if work.empty:
        return pd.DataFrame()
    work["day"] = work["ts"].dt.floor("D")

    outgoing = (work.groupby(["day", "si"], sort=False, observed=True)
                .agg(out_tx=("di", "size"), out_partners=("di", "nunique"))
                .reset_index().rename(columns={"si": "account"}))
    incoming = (work.groupby(["day", "di"], sort=False, observed=True)
                .agg(in_tx=("si", "size"), in_partners=("si", "nunique"))
                .reset_index().rename(columns={"di": "account"}))
    del work

    daily = outgoing.merge(incoming, on=["day", "account"], how="outer", sort=False)
    del outgoing, incoming
    metric_cols = ["out_tx", "out_partners", "in_tx", "in_partners"]
    daily[metric_cols] = daily[metric_cols].fillna(0).astype(np.int32)
    daily["total_tx"] = daily["out_tx"] + daily["in_tx"]
    daily["unique_partners"] = daily["out_partners"] + daily["in_partners"]
    daily.sort_values(["account", "day"], inplace=True, ignore_index=True)

    features = ["total_tx", "unique_partners", "out_partners", "in_partners"]
    z_scores, enough_history = _calculate_anomaly_scores(daily, features, history_days, min_history)

    daily["Early Risk Score"] = (z_scores["total_tx"] * 40 + z_scores["unique_partners"] * 30
                                 + z_scores["out_partners"] * 15 + z_scores["in_partners"] * 15)
    daily.loc[~enough_history, "Early Risk Score"] = np.nan

    daily["Risk Level"] = np.select([daily["Early Risk Score"] >= 70, daily["Early Risk Score"] >= 45],
                                    ["HIGH", "WATCH"], default="LOW")
    daily.loc[~enough_history, "Risk Level"] = "INSUFFICIENT HISTORY"

    latest = daily.groupby("account", sort=False).tail(1).copy()

    if names is not None:
        def get_name(account):
            try:
                idx = int(account)
                if 0 <= idx < len(names):
                    return names[idx]
            except (ValueError, TypeError, OverflowError):
                pass
            return str(account)
        latest["Account Name"] = latest["account"].map(get_name)

    columns = ["account", "day", "Early Risk Score", "Risk Level", "total_tx", "unique_partners",
               "out_tx", "in_tx", "out_partners", "in_partners"]
    if names is not None:
        columns.insert(1, "Account Name")
    result = latest[columns].copy()
    result.rename(columns={"account": "Account ID", "day": "Latest Activity Date",
                           "total_tx": "Total Transactions", "unique_partners": "Directional Counterparties",
                           "out_tx": "Outgoing Transactions", "in_tx": "Incoming Transactions",
                           "out_partners": "Outgoing Counterparties", "in_partners": "Incoming Counterparties"},
                  inplace=True)
    result.sort_values("Early Risk Score", ascending=False, na_position="last", inplace=True)
    result.reset_index(drop=True, inplace=True)
    result.attrs["transactions_processed"] = processed_count
    result.attrs["transactions_truncated"] = max_transactions is not None and original_count > max_transactions
    return result
