import pandas as pd

from etl.config import ALLOWED_VALUES, COLUMN_MAP, FLOAT_COLUMNS, INTEGER_COLUMNS, RANGE_RULES, YES_NO_COLUMNS


class SchemaError(ValueError):
    pass


def check_schema(frame: pd.DataFrame) -> None:
    expected = list(COLUMN_MAP)
    actual = [c.strip() for c in frame.columns]
    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    if missing or extra:
        raise SchemaError(f"Kolom tidak sesuai. Hilang: {missing}. Tambahan: {extra}.")


def validate(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (valid rows, rejected rows with reason). Input uses snake_case names, text values."""
    reasons: dict[int, list[str]] = {}

    def flag(mask: pd.Series, reason: str) -> None:
        for idx in frame.index[mask]:
            reasons.setdefault(idx, []).append(reason)

    ids = frame["customer_id"].str.strip()
    flag(ids.eq(""), "customer_id kosong")
    flag(ids.duplicated(keep=False) & ids.ne(""), "customer_id ganda")

    for col in YES_NO_COLUMNS:
        flag(~frame[col].str.strip().isin({"Yes", "No"}), f"{col} bukan Yes/No")

    for col in INTEGER_COLUMNS + FLOAT_COLUMNS:
        numbers = pd.to_numeric(frame[col].str.strip(), errors="coerce")
        flag(numbers.isna(), f"{col} bukan angka")
        if col in INTEGER_COLUMNS:
            flag(numbers.notna() & (numbers % 1 != 0), f"{col} bukan bilangan bulat")
        low, high = RANGE_RULES.get(col, (None, None))
        if low is not None:
            flag(numbers.notna() & (numbers < low), f"{col} < {low}")
        if high is not None:
            flag(numbers.notna() & (numbers > high), f"{col} > {high}")

    for col, allowed in ALLOWED_VALUES.items():
        flag(~frame[col].str.strip().isin(allowed), f"{col} di luar daftar nilai")

    tenure = pd.to_numeric(frame["tenure_in_months"], errors="coerce")
    monthly = pd.to_numeric(frame["monthly_charge"], errors="coerce")
    total = pd.to_numeric(frame["total_charges"], errors="coerce")
    flag(total.notna() & monthly.notna() & tenure.notna() & (total > monthly * tenure * 1.5 + 100),
         "total_charges jauh di atas monthly_charge x tenure")

    churn_yes = frame["churn_label"].str.strip().eq("Yes")
    status_churned = frame["customer_status"].str.strip().eq("Churned")
    flag(churn_yes != status_churned, "churn_label tidak cocok dengan customer_status")

    rejected_idx = sorted(reasons)
    rejects = pd.DataFrame(
        {
            "row_number": [int(i) + 2 for i in rejected_idx],
            "customer_id": [frame.at[i, "customer_id"] for i in rejected_idx],
            "reason": ["; ".join(reasons[i]) for i in rejected_idx],
        }
    )
    valid = frame.drop(index=rejected_idx)
    return valid, rejects
