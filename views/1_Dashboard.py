import html

import streamlit as st

from config import CONTRACT_OPTIONS, FIELD_LABELS, INTERNET_OPTIONS, WEB_MODEL_PATH
from database import insert_prediction
from ml.predict import predict
from utils import (
    format_probability, page_header, parse_result, render_feature_cards, risk_display, risk_key, section, show_value,
)

page_header(
    "Prediksi churn",
    "Cek satu pelanggan,",
    "dapat skor dan alasannya.",
    "Isi delapan data pelanggan. Kedelapannya adalah fitur yang paling berpengaruh ke model "
    "menurut permutation importance di data latih.",
)

ACTIONS = {
    "tinggi": "Hubungi pelanggan ini lebih dulu.",
    "sedang": "Masukkan ke daftar penawaran retensi.",
    "rendah": "Cukup dipantau.",
}

form_col, _, result_col = st.columns([1.05, 0.08, 1])

with form_col:
    section("Langganan dan tagihan")
    # Batas isian = rentang di data latih. Di luar rentang ini model menebak di luar
    # pengalamannya (contoh: referral 20 menghasilkan peluang 0%).
    a, b = st.columns(2)
    tenure_in_months = a.number_input(
        FIELD_LABELS["tenure_in_months"], min_value=1, max_value=72, value=12, step=1,
        help="Data latih: 1 sampai 72 bulan.",
    )
    contract = b.selectbox(
        FIELD_LABELS["contract"], CONTRACT_OPTIONS, format_func=show_value,
        help="Bulanan bisa berhenti kapan saja; 1 tahun dan 2 tahun terikat kontrak.",
    )
    c, d = st.columns(2)
    monthly_charge = c.number_input(
        FIELD_LABELS["monthly_charge"], min_value=18.0, max_value=119.0, value=70.0, step=1.0,
        help="Data latih: $18 sampai $119.",
    )
    number_of_referrals = d.number_input(
        FIELD_LABELS["number_of_referrals"], min_value=0, max_value=11, value=0, step=1,
        help="Berapa orang yang sudah diajak ikut berlangganan. Data latih: 0 sampai 11.",
    )

    section("Layanan yang dipakai")
    e, f = st.columns(2)
    phone_service = e.selectbox(FIELD_LABELS["phone_service"], ["Yes", "No"], format_func=show_value)
    internet_type = f.selectbox(FIELD_LABELS["internet_type"], INTERNET_OPTIONS, format_func=show_value)
    no_internet = internet_type == "No Internet"
    g, h = st.columns(2)
    online_security = g.selectbox(
        FIELD_LABELS["online_security"], ["No", "Yes"], format_func=show_value, disabled=no_internet,
        help="Hanya bisa dipilih bila pelanggan berlangganan internet.",
    )
    premium_tech_support = h.selectbox(
        FIELD_LABELS["premium_tech_support"], ["No", "Yes"], format_func=show_value, disabled=no_internet,
        help="Hanya bisa dipilih bila pelanggan berlangganan internet.",
    )

    st.write("")
    run = st.button("Hitung risiko churn", type="primary", icon=":material/arrow_forward:", width="stretch")

with result_col:
    section("Hasil")
    if not run:
        st.markdown(
            '<p class="ret-note">Hasil muncul di sini setelah tombol ditekan. '
            "Setiap hasil otomatis tersimpan ke Riwayat.</p>",
            unsafe_allow_html=True,
        )
    else:
        record = {
            "monthly_charge": float(monthly_charge),
            "tenure_in_months": int(tenure_in_months),
            "contract": contract,
            "number_of_referrals": int(number_of_referrals),
            "phone_service": phone_service,
            "internet_type": internet_type,
            # Di data latih, pelanggan tanpa internet selalu "No" di layanan tambahan internet.
            "premium_tech_support": "No" if no_internet else premium_tech_support,
            "online_security": "No" if no_internet else online_security,
        }
        try:
            with st.spinner("Menghitung..."):
                result = parse_result(predict(record, model_path=WEB_MODEL_PATH))
            probability = result["probability"]
            risk = result["risk_label"]
            key = risk_key(risk)
            width = min(max(probability, 0.0), 1.0) * 100

            st.markdown(
                f"""
                <div class="ret-result">
                    <div>
                        <div class="label">Peluang churn</div>
                        <div class="big">{format_probability(probability)}</div>
                        <div class="ret-meter"><i style="width:{width:.1f}%"></i></div>
                    </div>
                    <div>
                        <div class="label">Kategori</div>
                        <div class="ret-risk-name risk-{key}">{html.escape(risk_display(risk))}</div>
                        <div class="ret-risk-action">{ACTIONS.get(risk, "")}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            section("Yang paling menaikkan risiko")
            render_feature_cards(result["top_factors"])
            st.markdown(
                '<p class="ret-note">Angka = berapa poin persen peluang churn turun bila isian itu diganti '
                "ke nilai pelanggan tipikal (nilai tengah data latih). Ini cara model menilai, "
                "bukan sebab-akibat.</p>",
                unsafe_allow_html=True,
            )

            user = st.session_state.get("user")
            insert_prediction(
                record,
                probability=probability,
                risk_label=risk,
                top_factors=result["top_factors"],
                model_version=result["model_version"],
                created_by=user["username"] if user else None,
            )
            st.caption("Tersimpan ke Riwayat.")

        except FileNotFoundError as err:
            st.error(
                "Model tidak ditemukan di folder `models/`. Jalankan `py -m ml.experiments`.\n\n"
                f"Detail: {err}"
            )
        except Exception as err:
            st.exception(err)
