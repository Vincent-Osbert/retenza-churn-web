import pandas as pd

from etl.config import COLUMN_MAP, FLOAT_COLUMNS, INTEGER_COLUMNS


def rename_columns(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame.columns = [c.strip() for c in frame.columns]
    return frame.rename(columns=COLUMN_MAP)


def clean(frame: pd.DataFrame) -> pd.DataFrame:
    """Expects validated text data with snake_case columns."""
    frame = frame.apply(lambda col: col.str.strip())

    frame["offer"] = frame["offer"].replace("None", "No Offer")
    frame["internet_type"] = frame["internet_type"].replace("None", "No Internet")
    for col in ["churn_category", "churn_reason"]:
        frame[col] = frame[col].replace("", None)

    for col in INTEGER_COLUMNS:
        frame[col] = pd.to_numeric(frame[col]).astype("int64")
    for col in FLOAT_COLUMNS:
        frame[col] = pd.to_numeric(frame[col]).astype("float64")

    frame["churn_label"] = frame["churn_label"].map({"No": 0, "Yes": 1}).astype("int64")
    return frame.reset_index(drop=True)
