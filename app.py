import streamlit as st

from config import APP_TITLE, STYLE_PATH
from database import authenticate, init_db

st.set_page_config(
    page_title=f"{APP_TITLE} · Prediksi Churn",
    page_icon=":material/radar:",
    layout="wide",
    initial_sidebar_state="expanded",
)

with open(STYLE_PATH, encoding="utf-8") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


def check_library_versions():
    """Model .joblib hanya bisa dibuka scikit-learn versi yang sama dengan saat dilatih.
    Bila versinya beda, hentikan web dengan petunjuk yang jelas, bukan error panjang."""
    from importlib.metadata import PackageNotFoundError, version

    required = {"scikit-learn": "1.6.1", "joblib": "1.4.2"}
    wrong = []
    for package, needed in required.items():
        try:
            installed = version(package)
        except PackageNotFoundError:
            installed = "belum terpasang"
        if installed != needed:
            wrong.append(f"{package}: perlu {needed}, terpasang {installed}")
    if wrong:
        st.error(
            "Versi library di komputer ini tidak cocok dengan model RETENZA.\n\n"
            + "\n".join(f"- {w}" for w in wrong)
            + "\n\nCara memperbaiki: tutup web, lalu klik dua kali `jalankan.bat`, atau jalankan "
            "`pip install -r requirements.txt` di folder ini, lalu buka web lagi."
        )
        st.stop()


check_library_versions()
init_db()


def login_page():
    """Halaman pertama: hanya judul dan form masuk. Halaman lain baru muncul setelah login."""
    # Sidebar kosong sebelum login: sembunyikan tombol pembukanya.
    st.markdown(
        '<style>[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"]'
        "{display:none}</style>",
        unsafe_allow_html=True,
    )
    _, mid, _ = st.columns([1, 1.5, 1])
    with mid:
        st.markdown(f'<h1 class="ret-login-title">{APP_TITLE}<b>.</b></h1>', unsafe_allow_html=True)
        with st.form("login"):
            username = st.text_input("Nama pengguna")
            password = st.text_input("Kata sandi", type="password")
            submitted = st.form_submit_button("Masuk", type="primary", width="stretch")
        if submitted:
            found = authenticate(username, password)
            if found:
                st.session_state["user"] = found
                st.rerun()
            st.error("Nama pengguna atau kata sandi salah.")


user = st.session_state.get("user")

if not user:
    pages = st.navigation([st.Page(login_page, title="Masuk", icon=":material/login:")], position="hidden")
    pages.run()
    st.stop()

menu = [
    st.Page("views/1_Dashboard.py", title="Prediksi", icon=":material/query_stats:", default=True),
    st.Page("views/2_History.py", title="Riwayat", icon=":material/history:"),
    st.Page("views/3_Analitik.py", title="Analitik Pelanggan", icon=":material/groups:"),
    st.Page("views/4_Akun.py", title="Kelola Akun", icon=":material/manage_accounts:"),
]

pages = st.navigation(menu)

st.sidebar.markdown(f'<div class="ret-side-brand"><b>●</b> {APP_TITLE}</div>', unsafe_allow_html=True)
st.sidebar.divider()
st.sidebar.markdown(f'<div class="ret-side-user">Masuk sebagai <b>{user["username"]}</b></div>', unsafe_allow_html=True)
if st.sidebar.button("Keluar", icon=":material/logout:", width="stretch"):
    st.session_state.pop("user", None)
    st.rerun()

pages.run()
