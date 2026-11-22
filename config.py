import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

DB_PATH = DATA_DIR / "telco.db"
STYLE_PATH = BASE_DIR / "style.css"

# Form web memakai model 8 fitur (notebook bagian B11): 8 grup fitur teratas
# dari permutation importance. Model lengkap 27 fitur tetap ada di models/churn_model.joblib.
WEB_MODEL_PATH = BASE_DIR / "models" / "churn_model_web.joblib"
WEB_MODEL_INFO_PATH = BASE_DIR / "models" / "churn_model_web.json"

APP_TITLE = "RETENZA"
APP_ICON = "📊"
APP_CAPTION = "Telecommunication Customer Churn Prediction"

# Batas risiko diambil dari model, bukan ditulis manual, supaya web selalu sama
# dengan hasil `py -m ml.experiments` terakhir.
WEB_MODEL_INFO = json.loads(WEB_MODEL_INFO_PATH.read_text(encoding="utf-8"))
RISK_HIGH_THRESHOLD = float(WEB_MODEL_INFO["high_risk_probability"])
RISK_MEDIUM_THRESHOLD = float(WEB_MODEL_INFO["risk_threshold"])

# predict() mengeluarkan label tinggi/sedang/rendah (kontrak data). Ini label tampilannya.
RISK_DISPLAY = {
    "tinggi": "Risiko tinggi",
    "sedang": "Risiko sedang",
    "rendah": "Risiko rendah",
}
RISK_ORDER = list(RISK_DISPLAY.values())

# Nilai kategori disimpan dan dikirim ke model dalam bahasa data latih (Inggris).
# Ini hanya terjemahan tampilannya.
VALUE_LABELS = {
    "Yes": "Ya",
    "No": "Tidak",
    "Month-to-Month": "Bulanan",
    "One Year": "1 tahun",
    "Two Year": "2 tahun",
    "Fiber Optic": "Fiber optik",
    "DSL": "DSL",
    "Cable": "Kabel",
    "No Internet": "Tanpa internet",
}
CATEGORICAL_FIELDS = ["contract", "phone_service", "internet_type", "premium_tech_support", "online_security"]

# Nilai kategori harus sama persis dengan data latih (lihat v_training).
INTERNET_OPTIONS = ["Fiber Optic", "DSL", "Cable", "No Internet"]
CONTRACT_OPTIONS = ["Month-to-Month", "One Year", "Two Year"]

# 8 isian form, urut dari yang paling berpengaruh ke model.
FIELDS = list(WEB_MODEL_INFO["form_fields"])

FIELD_LABELS = {
    "monthly_charge": "Tagihan bulanan ($)",
    "tenure_in_months": "Lama berlangganan (bulan)",
    "contract": "Kontrak",
    "number_of_referrals": "Jumlah referral",
    "phone_service": "Layanan telepon",
    "internet_type": "Jenis internet",
    "premium_tech_support": "Dukungan teknis premium",
    "online_security": "Keamanan online",
}

# Akun admin awal, dibuat otomatis di tabel users bila belum ada admin sama sekali.
# Ganti sebelum dipakai di luar demo kelas.
#
# Di Streamlit Cloud, isi Secrets (Settings > Secrets) agar kata sandi tidak tertulis di kode:
#   [admin]
#   username = "admin"
#   password = "kata-sandi-anda"
# Di komputer lokal tanpa secrets, nilai cadangan di bawah yang dipakai.
def _admin_secret(key: str, fallback: str) -> str:
    try:
        import streamlit as st

        return str(st.secrets["admin"][key])
    except Exception:
        return fallback


DEFAULT_ADMIN_USERNAME = _admin_secret("username", "admin")
DEFAULT_ADMIN_PASSWORD = _admin_secret("password", "retenza2026")
ADMIN_FROM_SECRETS = _admin_secret("password", "") != ""
