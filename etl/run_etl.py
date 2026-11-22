"""Jalankan seluruh ETL: py -m etl.run_etl"""
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sqlalchemy import Engine, text

from etl.clean import clean, rename_columns
from etl.config import DB_PATH, RAW_CSV, REPORTS_DIR, SOURCE_URL
from etl.extract import extract
from etl.load import create_schema, get_engine, load_tables
from etl.transform import transform
from etl.validate import check_schema, validate

log = logging.getLogger("etl")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _start_run(engine: Engine) -> int:
    with engine.begin() as conn:
        result = conn.execute(
            text("INSERT INTO etl_runs (started_at, status) VALUES (:t, 'running')"), {"t": _now()}
        )
        return int(result.lastrowid)


def _finish_run(engine: Engine, run_id: int, **fields) -> None:
    fields["finished_at"] = _now()
    assignments = ", ".join(f"{k} = :{k}" for k in fields)
    with engine.begin() as conn:
        conn.execute(text(f"UPDATE etl_runs SET {assignments} WHERE run_id = :run_id"), {**fields, "run_id": run_id})


def quality_report(engine: Engine, raw: pd.DataFrame, rejects: pd.DataFrame, meta: dict) -> dict:
    with engine.connect() as conn:
        counts = {
            t: conn.execute(text(f"SELECT COUNT(*) FROM {t}")).scalar_one()
            for t in ["customers", "services", "billing", "churn_labels", "v_training"]
        }
        orphans = {
            t: conn.execute(
                text(f"SELECT COUNT(*) FROM {t} x LEFT JOIN customers c USING (customer_id) WHERE c.customer_id IS NULL")
            ).scalar_one()
            for t in ["services", "billing", "churn_labels"]
        }
        training = pd.read_sql("SELECT * FROM v_training", conn)

    raw_blank = {c: int((raw[c].str.strip() == "").sum()) for c in raw.columns if (raw[c].str.strip() == "").any()}
    raw_none_text = {c: int((raw[c].str.strip() == "None").sum()) for c in raw.columns if (raw[c].str.strip() == "None").any()}
    return {
        "source": {**meta, "url": SOURCE_URL},
        "rows_raw": int(len(raw)),
        "columns_raw": int(raw.shape[1]),
        "rows_rejected": int(len(rejects)),
        "table_counts": counts,
        "orphan_rows": orphans,
        "raw_blank_cells": raw_blank,
        "raw_literal_none_cells": raw_none_text,
        "v_training_columns": int(training.shape[1]),
        "v_training_null_cells": int(training.isna().sum().sum()),
        "v_training_churn_rate": round(float(training["churn_label"].mean()), 4),
    }


def write_quality_markdown(report: dict, path: Path) -> None:
    lines = [
        "# Laporan Kualitas Data ETL",
        "",
        f"- Sumber: {report['source']['source_file']} ({report['source']['source_bytes']:,} byte)",
        f"- SHA-256: `{report['source']['source_sha256']}`",
        f"- Baris mentah: {report['rows_raw']:,}, kolom: {report['columns_raw']}",
        f"- Baris ditolak validasi: {report['rows_rejected']}",
        f"- Proporsi churn di v_training: {report['v_training_churn_rate']:.1%}",
        f"- Sel kosong di v_training: {report['v_training_null_cells']}",
        "",
        "| Tabel | Baris | Baris tanpa pasangan di customers |",
        "|---|---|---|",
    ]
    for table, count in report["table_counts"].items():
        lines.append(f"| {table} | {count:,} | {report['orphan_rows'].get(table, '-')} |")
    lines += ["", "Sel kosong di data mentah:", ""]
    total = report["rows_raw"]
    lines += [f"- {c}: {n:,} ({n / total:.1%})" for c, n in report["raw_blank_cells"].items()] or ["- tidak ada"]
    lines += ["", "Sel berisi teks \"None\" di data mentah (diisi label saat cleaning):", ""]
    lines += [f"- {c}: {n:,} ({n / total:.1%})" for c, n in report["raw_literal_none_cells"].items()] or ["- tidak ada"]
    lines += ["", "Catatan: tanggal pada `source_modified` adalah waktu file terakhir diubah di disk, bukan tanggal unduh dari Kaggle."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(csv_path: Path = RAW_CSV, db_path: Path = DB_PATH, reports_dir: Path | None = REPORTS_DIR) -> dict:
    engine = get_engine(db_path)
    create_schema(engine)
    run_id = _start_run(engine)
    try:
        raw, meta = extract(csv_path)
        check_schema(raw)
        renamed = rename_columns(raw)
        valid, rejects = validate(renamed)
        tables = transform(clean(valid))
        load_tables(engine, tables)

        if len(rejects):
            rejects.assign(run_id=run_id).to_sql("etl_rejects", engine, if_exists="append", index=False)
        report = quality_report(engine, raw, rejects, meta)
        if reports_dir is not None:
            reports_dir.mkdir(parents=True, exist_ok=True)
            (reports_dir / "data_quality.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            write_quality_markdown(report, reports_dir / "data_quality.md")

        _finish_run(
            engine, run_id,
            source_file=meta["source_file"], source_sha256=meta["source_sha256"],
            rows_in=len(raw), rows_loaded=report["table_counts"]["customers"],
            rows_rejected=len(rejects), status="success", message=None,
        )
        log.info("ETL run %s selesai: %s masuk, %s dimuat, %s ditolak",
                 run_id, len(raw), report["table_counts"]["customers"], len(rejects))
        return {"run_id": run_id, **report}
    except Exception as exc:
        _finish_run(engine, run_id, status="failed", message=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        engine.dispose()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    result = run()
    print(json.dumps({k: result[k] for k in ["run_id", "rows_raw", "rows_rejected", "table_counts"]}, indent=2))
