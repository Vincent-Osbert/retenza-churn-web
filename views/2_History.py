import io

import pandas as pd
import streamlit as st

from config import FIELD_LABELS, FIELDS, RISK_ORDER
from database import clear_history, delete_prediction, fetch_history, fetch_summary
from utils import format_probability, page_header, risk_display, section, translate_frame

page_header(
    "Riwayat",
    "Semua pelanggan yang",
    "pernah dicek.",
    "Setiap hasil dari halaman Prediksi tersimpan di database. Data pelanggan dan data latih "
    "tidak ikut berubah, karena hasil churn pelanggan baru belum diketahui.",
)

history = fetch_history()

if history.empty:
    st.markdown('<p class="ret-note">Belum ada riwayat. Jalankan prediksi dulu di halaman Prediksi.</p>',
                unsafe_allow_html=True)
    st.stop()

# Database menyimpan label kontrak (tinggi/sedang/rendah); halaman ini menampilkan versi tampilan.
history["risk_label"] = history["risk_label"].map(risk_display)

summary = fetch_summary().iloc[0]

section("Semua prediksi")
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Prediksi", int(summary["total_predictions"]))
c2.metric("Rata-rata peluang", format_probability(summary["avg_probability"] or 0))
c3.metric("Risiko tinggi", int(summary["high_risk"] or 0))
c4.metric("Risiko sedang", int(summary["medium_risk"] or 0))
c5.metric("Risiko rendah", int(summary["low_risk"] or 0))

section("Cari prediksi")
col_a, col_b = st.columns(2, gap="large")
with col_a:
    selected_risk = st.multiselect("Kategori risiko", RISK_ORDER, default=RISK_ORDER)
with col_b:
    min_p = st.slider("Peluang churn minimal (%)", 0, 100, 0)

risk_filtered = history[history["risk_label"].isin(selected_risk)] if selected_risk else history
view = risk_filtered[risk_filtered["churn_probability"] * 100 >= min_p]

st.markdown(f'<p class="ret-note"><b>{len(view)}</b> dari {len(history)} prediksi sesuai filter</p>',
            unsafe_allow_html=True)

display = translate_frame(view)[["id", "prediction_time", "created_by", "churn_probability", "risk_label", *FIELDS]].copy()
display["churn_probability"] = (display["churn_probability"] * 100).round(2)
display = display.rename(
    columns={
        "id": "ID",
        "prediction_time": "Waktu (WIB)",
        "created_by": "Oleh",
        "churn_probability": "Churn (%)",
        "risk_label": "Risiko",
        **FIELD_LABELS,
    }
)
st.dataframe(display, width="stretch", hide_index=True)

excel_buffer = io.BytesIO()
with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:
    display.to_excel(writer, index=False, sheet_name="Riwayat")

d1, d2, _ = st.columns([1, 1, 2])
d1.download_button(
    "Unduh CSV", display.to_csv(index=False).encode("utf-8"), "riwayat_prediksi.csv", "text/csv",
    icon=":material/download:", width="stretch",
)
d2.download_button(
    "Unduh Excel", excel_buffer.getvalue(), "riwayat_prediksi.xlsx",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    icon=":material/download:", width="stretch",
)

section("Kelola riwayat")
with st.expander("Hapus prediksi"):
    h1, h2 = st.columns(2, vertical_alignment="bottom")
    with h1:
        target = st.selectbox("Pilih ID prediksi", history["id"].tolist())
        if st.button("Hapus prediksi ini", icon=":material/delete:", width="stretch"):
            delete_prediction(target)
            st.rerun()
    with h2:
        if st.button("Hapus semua riwayat", icon=":material/delete_sweep:", width="stretch"):
            st.session_state["confirm_clear"] = True

    if st.session_state.get("confirm_clear"):
        st.warning("Hapus semua riwayat prediksi? Tindakan ini tidak bisa dibatalkan.")
        y, n = st.columns(2)
        if y.button("Ya, hapus semua", type="primary", width="stretch"):
            clear_history()
            st.session_state["confirm_clear"] = False
            st.rerun()
        if n.button("Batal", width="stretch"):
            st.session_state["confirm_clear"] = False
            st.rerun()
