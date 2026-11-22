import altair as alt
import pandas as pd
import streamlit as st

from config import FIELD_LABELS, FIELDS, RISK_ORDER, RISK_HIGH_THRESHOLD, RISK_MEDIUM_THRESHOLD, WEB_MODEL_PATH
from database import fetch_customers, fetch_history, fetch_last_etl_run
from ml.data import add_derived
from ml.predict import load_model, risk_label
from utils import format_probability, page_header, risk_color, risk_display, section, translate_frame

page_header(
    "Analitik pelanggan",
    "Siapa yang perlu",
    "dihubungi minggu ini.",
    "Seluruh pelanggan di database diberi skor oleh model yang sama dengan halaman Prediksi. "
    "Pakai daftar ini untuk memilih siapa yang dihubungi tim retensi.",
)

ORDER = RISK_ORDER


@st.cache_data(show_spinner="Menghitung risiko seluruh pelanggan...")
def score_customers(etl_run_id: int) -> pd.DataFrame:
    """etl_run_id hanya kunci cache: skor dihitung ulang otomatis setelah ETL baru dijalankan."""
    customers = fetch_customers()
    bundle = load_model(WEB_MODEL_PATH)
    pipeline, meta = bundle["pipeline"], bundle["metadata"]
    X = add_derived(customers[FIELDS])[meta["features"]]
    proba = pipeline.predict_proba(X)[:, 1]
    scored = customers[["customer_id", *FIELDS, "churn_label"]].copy()
    scored.insert(1, "churn_probability", proba)
    scored.insert(2, "risk_label", [risk_label(p, meta["risk_threshold"], meta["high_risk_probability"]) for p in proba])
    scored["status"] = scored["churn_label"].map({0: "Masih pelanggan", 1: "Sudah churn"})
    return scored.sort_values("churn_probability", ascending=False)


run = fetch_last_etl_run()
scored = score_customers(int(run["run_id"]) if run is not None else 0)
active = scored[scored["churn_label"] == 0]

tab_sum, tab_cust = st.tabs(["Ringkasan", "Daftar pelanggan berisiko"])

# ---------- Ringkasan ----------
with tab_sum:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Pelanggan di database", f"{len(scored):,}".replace(",", "."))
    c2.metric("Churn aktual", format_probability(scored["churn_label"].mean()))
    c3.metric("Pelanggan aktif risiko tinggi", f"{(active['risk_label'] == 'tinggi').sum():,}".replace(",", "."))
    c4.metric("Prediksi lewat form", len(fetch_history()))

    section("Sebaran risiko pelanggan yang masih aktif")
    dist = (
        active["risk_label"].map(risk_display).value_counts()
        .reindex(ORDER, fill_value=0)
        .rename_axis("Risiko").reset_index(name="Pelanggan")
    )
    chart = (
        alt.Chart(dist)
        .mark_bar()
        .encode(
            x=alt.X("Risiko:N", sort=ORDER, title=None),
            y=alt.Y("Pelanggan:Q"),
            color=alt.Color(
                "Risiko:N",
                scale=alt.Scale(domain=ORDER, range=[risk_color(r) for r in ORDER]),
                legend=None,
            ),
            tooltip=["Risiko", "Pelanggan"],
        )
        .properties(height=280, background="transparent")
        .configure_view(strokeWidth=0)
        .configure_axis(labelColor="#CFC6B5", titleColor="#CFC6B5", gridColor="#3A3833", domainColor="#4A4740",
                        labelFont="Geist Mono", titleFont="Geist Mono", labelFontSize=14, titleFontSize=13, labelAngle=0, labelLimit=0)
    )
    st.altair_chart(chart, width="stretch")
    st.caption(
        f"Risiko tinggi: peluang churn ≥ {RISK_HIGH_THRESHOLD:.0%}. "
        f"Risiko sedang: {RISK_MEDIUM_THRESHOLD:.0%} sampai di bawah {RISK_HIGH_THRESHOLD:.0%}. "
        "Batas diambil dari model."
    )

    section("Churn aktual per kategori risiko · seluruh pelanggan")
    check = (
        scored.assign(Risiko=scored["risk_label"].map(risk_display))
        .groupby("Risiko")["churn_label"].agg(["count", "mean"])
        .reindex(ORDER)
        .rename(columns={"count": "Pelanggan", "mean": "Churn aktual"})
    )
    check["Pelanggan"] = check["Pelanggan"].map(lambda n: f"{n:,}".replace(",", "."))
    check["Churn aktual"] = (check["Churn aktual"] * 100).round(1).map(lambda v: f"{v:.1f}%".replace(".", ","))
    st.dataframe(check, width="stretch")
    st.caption(
        "Sekitar 80% pelanggan ini dipakai melatih model, jadi angka di tabel ini lebih bagus "
        "daripada kenyataan. Angka evaluasi yang jujur ada di notebook (data uji)."
    )

    if run is not None:
        section("Sumber data")
        loaded_at = pd.Timestamp(run["finished_at"]).tz_convert("Asia/Jakarta").strftime("%d %b %Y, %H:%M WIB")
        loaded = f"{int(run['rows_loaded']):,}".replace(",", ".")
        s1, s2, s3 = st.columns(3)
        s1.metric("Data terakhir dimuat", loaded_at)
        s2.metric("Pelanggan dimuat", loaded)
        s3.metric("Baris ditolak validasi", int(run["rows_rejected"]))
        st.caption(
            f"File sumber: {run['source_file']}. Data pelanggan diperbarui lewat pipeline ETL "
            "(`py -m etl.run_etl`) saat ada file data baru dari sistem pelanggan. ETL mengganti tabel "
            "pelanggan, sedangkan riwayat prediksi dan akun tetap. Skor di halaman ini ikut dihitung ulang."
        )

# ---------- Daftar pelanggan berisiko ----------
with tab_cust:
    f1, f2 = st.columns(2)
    only_active = f1.toggle("Hanya pelanggan yang masih aktif", value=True)
    chosen = f2.multiselect("Kategori risiko", ORDER, default=[RISK_ORDER[0]])

    view = active if only_active else scored
    view = view[view["risk_label"].map(risk_display).isin(chosen)] if chosen else view

    table = translate_frame(view)
    table["churn_probability"] = (table["churn_probability"] * 100).round(1)
    table["risk_label"] = table["risk_label"].map(risk_display)
    table = table.drop(columns=["churn_label"]).rename(
        columns={
            "customer_id": "ID pelanggan",
            "churn_probability": "Churn (%)",
            "risk_label": "Risiko",
            "status": "Status",
            **FIELD_LABELS,
        }
    )
    st.markdown(f'<p class="ret-note"><b>{len(table):,}</b> pelanggan sesuai filter</p>'.replace(",", "."), unsafe_allow_html=True)
    st.dataframe(table, width="stretch", hide_index=True, height=420)
    st.download_button(
        "Unduh daftar (CSV)",
        table.to_csv(index=False).encode("utf-8"),
        "pelanggan_berisiko.csv",
        "text/csv",
        icon=":material/download:",
    )
