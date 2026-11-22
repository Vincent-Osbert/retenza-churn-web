import hashlib
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract(path: Path) -> tuple[pd.DataFrame, dict]:
    # Read every cell as text and turn off pandas' NA parsing: the source uses the
    # literal string "None" in Offer and InternetType, which pandas would otherwise
    # silently convert to NaN.
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    meta = {
        "source_file": str(path.name),
        "source_sha256": file_sha256(path),
        "source_bytes": path.stat().st_size,
        "source_modified": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(),
    }
    return frame, meta
