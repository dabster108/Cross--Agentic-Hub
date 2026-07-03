"""Cleaning rules for the raw transactions table.

Every rule below cites the data-quality issue it addresses from the project
data dictionary. Functions are written to be *chunk-safe*: they operate on an
arbitrary slice of ``transactions_raw`` so the caller can stream 2M rows through
in bounded memory (see :mod:`ml.features.build_features`).
"""

from __future__ import annotations

import pandas as pd

# Explicit malformed / non-geolocatable IPs called out in the data dictionary
# (~0.2% of rows). Loopback + null route.
MALFORMED_IPS: frozenset[str] = frozenset({"127.0.0.1", "0.0.0.0"})

# RFC-1918 private range that should never appear as a public txn IP.
_PRIVATE_IP_PREFIX = "10."

# Nepal-time timestamps mostly use `YYYY-MM-DD HH:MM:SS.mmm` (UTC+5:45); a
# minority (older ATM logs) drop the millisecond component.
_TIMESTAMP_FORMAT_MS = "%Y-%m-%d %H:%M:%S.%f"
_TIMESTAMP_FORMAT_SEC = "%Y-%m-%d %H:%M:%S"

# Structuring thresholds (just below NRB reporting limits) + fraud merchants.
STRUCTURING_THRESHOLDS: tuple[int, ...] = (9_999, 49_999, 99_999)
STRUCTURING_TOLERANCE: float = 600.0
FRAUD_MERCHANT_IDS: frozenset[str] = frozenset({"MERCH-8812", "MERCH-9041", "MERCH-7712"})


def clean_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """Apply documented data-quality rules to a ``transactions_raw`` chunk.

    Parameters
    ----------
    df:
        Raw transactions DataFrame (a chunk is fine). The source is never
        mutated in place.

    Returns
    -------
    pd.DataFrame
        Cleaned copy with derived boolean flags and normalised fields.
    """
    out = df.copy()

    # --- device_id: ~8.1% null for WEB/branch — keep null, expose presence flag ---
    out["has_device_id"] = out["device_id"].notna()

    # --- merchant_category_code: ~4.2% null (QR payments) — impute sentinel ---
    out["merchant_category_code"] = out["merchant_category_code"].fillna("UNKNOWN")

    # --- terminal_id / session_id: channel-dependent nulls are expected — no imputation ---
    out["has_terminal_id"] = out["terminal_id"].notna()
    out["has_session_id"] = out["session_id"].notna()

    # --- fx_rate: null for ~94% NPR rows — keep null, add presence flag ---
    out["has_fx_rate"] = out["fx_rate"].notna()

    # --- notes: ~78% null — too sparse for features; keep only a presence flag ---
    out["has_notes"] = out["notes"].notna() if "notes" in out.columns else False
    if "notes" in out.columns:
        out = out.drop(columns=["notes"])

    # --- ip_address: flag malformed loopback/null-route and RFC-1918 private IPs ---
    ip = out["ip_address"].astype(str)
    out["is_malformed_ip"] = ip.isin(MALFORMED_IPS) | ip.str.startswith(_PRIVATE_IP_PREFIX)

    # --- timestamp: parse Nepal-time strings (with/without milliseconds) ---
    # TODO: ~0.9% of ATM records may be logged in UTC instead of NPT — normalise
    #       to NPT (UTC+5:45) if downstream analysis shows a systematic offset;
    #       we parse values as-is here to avoid over-correcting.
    out["timestamp"] = _parse_timestamps(out["timestamp"])

    # --- amount_npr: normalise mixed 2 vs 4 decimal precision to 2 dp ---
    out["amount_npr"] = pd.to_numeric(out["amount_npr"], errors="coerce").round(2)

    # --- amount_npr: flag non-positive amounts as invalid (do NOT drop) ---
    out["is_invalid_amount"] = out["amount_npr"].le(0) | out["amount_npr"].isna()

    # --- duplicate detection: flag (never drop) near-duplicate bursts ---
    out["is_possible_duplicate"] = _flag_possible_duplicates(out)

    # --- structuring-pattern amounts (just below reporting thresholds) ---
    out["is_structuring_amount"] = _is_structuring_amount(out["amount_npr"])

    # --- known high-risk merchant counterparties ---
    out["is_fraud_merchant"] = out["counterparty_id"].isin(FRAUD_MERCHANT_IDS)

    return out


def _parse_timestamps(series: pd.Series) -> pd.Series:
    """Parse timestamps that may or may not carry a millisecond component."""
    parsed = pd.to_datetime(series, format=_TIMESTAMP_FORMAT_MS, errors="coerce")
    missing = parsed.isna() & series.notna()
    if missing.any():
        fallback = pd.to_datetime(
            series[missing], format=_TIMESTAMP_FORMAT_SEC, errors="coerce"
        )
        parsed.loc[missing] = fallback
    return parsed


def _is_structuring_amount(amount: pd.Series) -> pd.Series:
    """Vectorised: True when the amount sits within tolerance of a threshold."""
    amt = pd.to_numeric(amount, errors="coerce")
    flag = pd.Series(False, index=amt.index)
    for threshold in STRUCTURING_THRESHOLDS:
        flag |= (amt - threshold).abs() <= STRUCTURING_TOLERANCE
    return flag.fillna(False)


def _flag_possible_duplicates(df: pd.DataFrame) -> pd.Series:
    """Mark rows sharing account_id + amount_npr within ±5 seconds.

    Vectorised (sort + neighbour diff) so it scales to large chunks. Detection is
    scoped to the rows passed in — cross-chunk duplicates at the exact boundary
    are rare and acceptable for a flag (never a drop).
    """
    flags = pd.Series(False, index=df.index)
    if "timestamp" not in df.columns or df["timestamp"].isna().all():
        return flags

    work = df.loc[
        df["timestamp"].notna(), ["account_id", "amount_npr", "timestamp"]
    ].sort_values(["account_id", "amount_npr", "timestamp"])
    if len(work) < 2:
        return flags

    same_group = (work["account_id"] == work["account_id"].shift()) & (
        work["amount_npr"] == work["amount_npr"].shift()
    )
    delta_s = work["timestamp"].diff().dt.total_seconds().abs()
    close = same_group & (delta_s <= 5)

    # Flag both members of each near-duplicate pair.
    dup_idx = work.index[close.to_numpy()]
    prev_idx = work.index[close.shift(-1, fill_value=False).to_numpy()]
    flags.loc[dup_idx] = True
    flags.loc[prev_idx] = True
    return flags


def clean_geo_events(df: pd.DataFrame) -> pd.DataFrame:
    """Light cleaning for geo_events (malformed IP flag + timestamp parse)."""
    out = df.copy()
    ip = out["ip_address"].astype(str)
    out["is_malformed_ip"] = ip.isin(MALFORMED_IPS) | ip.str.startswith(_PRIVATE_IP_PREFIX)
    if "timestamp" in out.columns:
        out["timestamp"] = _parse_timestamps(out["timestamp"])
    return out


def clean_otp_logs(df: pd.DataFrame) -> pd.DataFrame:
    """Parse datetime columns in sparse OTP logs."""
    out = df.copy()
    datetime_cols = [c for c in out.columns if c.endswith("_at")]
    for col in datetime_cols:
        out[col] = pd.to_datetime(out[col], errors="coerce")
    return out
