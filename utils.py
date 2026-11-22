import numpy as np
import pandas as pd

from config import RISK_DISPLAY, RISK_HIGH_THRESHOLD, RISK_MEDIUM_THRESHOLD


def risk_from_probability(p: float) -> str:
    """Cadangan bila predict() tidak mengirim label. Batasnya sama dengan model."""
    if p >= RISK_HIGH_THRESHOLD:
        return "tinggi"
    if p >= RISK_MEDIUM_THRESHOLD:
        return "sedang"
    return "rendah"


def risk_display(risk: str) -> str:
    """tinggi/sedang/rendah -> Risiko tinggi/sedang/rendah. Label lain dibiarkan apa adanya."""
    return RISK_DISPLAY.get(str(risk).lower(), str(risk))


def risk_key(risk: str) -> str:
    """high / medium / low, dipakai untuk kelas CSS risk-*. Menerima label mentah atau label tampilan."""
    r = str(risk).lower()
    if "tinggi" in r:
        return "high"
    if "sedang" in r:
        return "medium"
    return "low"


def show_value(value):
    """Terjemahan tampilan untuk nilai kategori (Yes -> Ya, Month-to-Month -> Bulanan, ...)."""
    from config import VALUE_LABELS

    return VALUE_LABELS.get(value, value)


def translate_frame(frame):
    """Terjemahkan kolom kategori di tabel tampilan. Nilai di database tidak berubah."""
    from config import CATEGORICAL_FIELDS

    frame = frame.copy()
    for col in CATEGORICAL_FIELDS:
        if col in frame:
            frame[col] = frame[col].map(show_value)
    return frame


def risk_color(risk: str) -> str:
    """Warna risiko untuk grafik Altair (tidak bisa membaca variabel CSS).
    Harus sama dengan --color-risk-* di style.css."""
    return {"high": "#E8684A", "medium": "#D9A441", "low": "#8DB38B"}[risk_key(risk)]


def page_header(kicker: str, title: str, accent: str = "", lede: str = ""):
    """Kepala halaman: label kecil bergaris, judul serif, kalimat pengantar."""
    import html

    import streamlit as st

    accent_html = f" <span>{html.escape(accent)}</span>" if accent else ""
    lede_html = f'<p class="ret-lede">{html.escape(lede)}</p>' if lede else ""
    st.markdown(
        f'<div class="ret-kicker">{html.escape(kicker)}</div>'
        f'<h1 class="ret-title">{html.escape(title)}{accent_html}</h1>{lede_html}',
        unsafe_allow_html=True,
    )


def section(label: str):
    """Judul seksi kecil dengan garis tipis di atasnya."""
    import html

    import streamlit as st

    st.markdown(f'<div class="ret-section">{html.escape(label)}</div>', unsafe_allow_html=True)


def format_probability(p: float) -> str:
    return f"{float(p) * 100:.2f}%"


def parse_result(result) -> dict:
    """Normalisasi output predict() jadi dict sederhana."""
    model_version = "-"
    if isinstance(result, pd.DataFrame):
        row = result.iloc[0]
        probability = float(row["churn_probability"])
        risk = str(row["risk_label"])
        factors = row.get("top_factors", "-")
        model_version = str(row.get("model_version", "-"))
    elif isinstance(result, dict):
        probability = float(result.get("churn_probability", 0.0))
        risk = str(result.get("risk_label") or risk_from_probability(probability))
        factors = result.get("top_factors", "-")
        model_version = str(result.get("model_version", "-"))
    else:
        probability = float(result)
        risk = risk_from_probability(probability)
        factors = "-"

    return {
        "probability": probability,
        "risk_label": risk,
        "top_factors": factors,
        "model_version": model_version,
    }


def render_top_factors(factors, top_n: int = 5):
    """Tampilkan top_factors, apa pun bentuknya (str / list / dict / Series)."""
    import streamlit as st

    if factors is None or (isinstance(factors, float) and np.isnan(factors)):
        st.info("Detail faktor tidak tersedia.")
        return

    if isinstance(factors, str):
        st.write(factors)
        return

    if isinstance(factors, dict):
        items = list(factors.items())
    elif isinstance(factors, (list, tuple, pd.Series, np.ndarray)):
        items = list(factors)
    else:
        st.write(factors)
        return

    rows = []
    for item in items[:top_n]:
        if isinstance(item, (list, tuple)) and len(item) == 2:
            rows.append({"Factor": item[0], "Value": item[1]})
        else:
            rows.append({"Factor": str(item), "Value": ""})

    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

def render_feature_cards(factors, top_n: int = 5):
    """Tampilan kartu untuk tiap faktor, lebih enak dilihat dari tabel."""
    import ast
    import json

    import streamlit as st

    if isinstance(factors, str):
        try:
            factors = json.loads(factors)
        except Exception:
            try:
                factors = ast.literal_eval(factors)
            except Exception:
                st.write(factors)
                return

    if isinstance(factors, dict):
        factors = [factors]

    from config import FIELD_LABELS

    def _effect(item) -> float:
        try:
            return float(item.get("effect", 0))
        except (TypeError, ValueError):
            return 0.0

    # Efek di bawah 0,1 poin persen tidak berarti (sering muncul saat peluang sudah ~0%).
    items = [f for f in (factors or []) if isinstance(f, dict) and _effect(f) >= 0.001]
    if not items:
        st.info(
            "Tidak ada isian yang menaikkan risiko secara berarti. "
            "Profil pelanggan ini sudah lebih aman daripada pelanggan tipikal."
        )
        return

    rows = []
    for item in items[:top_n]:
        feature = FIELD_LABELS.get(item.get("feature"), item.get("feature", "-"))
        value = show_value(item.get("value", "-"))
        typical = show_value(item.get("typical", "-"))
        if isinstance(typical, float) and typical.is_integer():
            typical = int(typical)
        e = _effect(item)
        rows.append(
            f'<div class="ret-factor"><strong>{feature}</strong>'
            f'<span class="delta">+{e * 100:.1f} poin</span>'
            f'<span class="detail">Pelanggan ini {value} · pelanggan tipikal {typical}</span></div>'
        )
    st.markdown("".join(rows), unsafe_allow_html=True)
