import sqlite3

import streamlit as st

from database import add_user, fetch_users
from utils import page_header, section

page_header(
    "Kelola akun",
    "Siapa saja yang",
    "boleh masuk.",
    "Web ini dipakai admin perusahaan. Tambahkan akun untuk admin lain di tim retensi.",
)

section("Akun admin")
users_box = st.empty()

section("Tambah akun")
with st.form("add_user", clear_on_submit=True):
    new_name = st.text_input("Nama pengguna baru")
    new_pass = st.text_input("Kata sandi", type="password")
    if st.form_submit_button("Tambah"):
        if len(new_name.strip()) < 3 or len(new_pass) < 6:
            st.error("Nama pengguna minimal 3 karakter, kata sandi minimal 6 karakter.")
        else:
            try:
                add_user(new_name, new_pass)
                st.success(f"Akun {new_name.strip()} ditambahkan.")
            except sqlite3.IntegrityError:
                st.error("Nama pengguna sudah dipakai.")

users_box.dataframe(fetch_users(), width="stretch", hide_index=True)
