import pandas as pd

from etl.config import TABLE_COLUMNS


def transform(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {table: frame[columns].copy() for table, columns in TABLE_COLUMNS.items()}
