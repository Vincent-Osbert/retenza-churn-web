# RETENZA · Web Prediksi Churn

Web untuk admin tim retensi perusahaan telekomunikasi. Admin bisa mengecek risiko churn satu pelanggan, melihat riwayat pengecekan, dan melihat daftar pelanggan berisiko dari database.

Folder ini sudah lengkap: kode web, model terlatih, dan database. Notebook, laporan, dan kode pelatihan lengkap ada di folder backend (`RETENZA - Kirim`).

## Cara menjalankan

Butuh Python 3.10 atau lebih baru.

**Windows, cara cepat:** klik dua kali `jalankan.bat`. Pertama kali butuh beberapa menit untuk memasang library. Setelah itu browser terbuka di `http://localhost:8501`.

**Cara manual (Windows, macOS, Linux):** buka terminal di folder ini, lalu:

```
pip install -r requirements.txt
streamlit run app.py
```

Untuk mematikan web, tekan `Ctrl+C` di terminal.

## Login

Akun admin awal dibuat otomatis saat web pertama kali jalan:

- Nama pengguna: `admin`
- Kata sandi: `retenza2026`

Akun ini untuk demo kelas. Setelah masuk, buat akun untuk tiap orang di halaman **Kelola Akun**. Nilai akun awal ada di `config.py` (`DEFAULT_ADMIN_USERNAME`, `DEFAULT_ADMIN_PASSWORD`).

Me-refresh halaman membuat admin keluar. Pindah halaman lewat menu kiri.

## Isi web

| Halaman | Isi |
|---|---|
| Prediksi | Form 8 data pelanggan, hasil peluang churn, kategori risiko, dan isian yang paling menaikkan risiko. Hasil otomatis tersimpan ke Riwayat. |
| Riwayat | Semua prediksi yang pernah dibuat, siapa yang membuat, filter, unduh CSV/Excel, dan hapus. |
| Analitik Pelanggan | Ringkasan 7.043 pelanggan di database, sebaran risiko, daftar pelanggan berisiko yang bisa diunduh, dan info sumber data. |
| Kelola Akun | Tambah akun admin. |

Kategori risiko: tinggi jika peluang churn 60% ke atas, sedang jika 16% sampai di bawah 60%, rendah di bawah 16%. Kedua batas diambil dari model (`models/churn_model_web.json`).

## Isi folder

| Path | Fungsi |
|---|---|
| `app.py` | Halaman masuk dan menu |
| `views/` | Empat halaman web |
| `config.py`, `database.py`, `utils.py` | Pengaturan, akses database, fungsi tampilan |
| `style.css`, `.streamlit/config.toml` | Tampilan: warna, huruf, ukuran |
| `models/` | Model terlatih. Web memakai `churn_model_web.joblib` (8 fitur) |
| `data/telco.db` | Database SQLite hasil ETL: pelanggan, riwayat prediksi, akun |
| `data/raw/TelcoCustomerChurn.csv` | Data mentah dari Kaggle |
| `etl/`, `ml/` | Pipeline ETL dan fungsi prediksi |

## Memperbarui data pelanggan

Ganti `data/raw/TelcoCustomerChurn.csv` dengan file baru berformat sama, lalu jalankan:

```
python -m etl.run_etl
```

ETL mengganti tabel pelanggan. Riwayat prediksi dan akun tetap. Skor di halaman Analitik ikut dihitung ulang.

## Catatan

- Data adalah data fiktif contoh IBM (CC BY 4.0): https://www.kaggle.com/datasets/rhonarosecortez/telco-customer-churn
- Faktor risiko menunjukkan cara model menilai, bukan sebab-akibat.
- Sekitar 80% pelanggan di database dipakai melatih model, jadi angka di halaman Analitik lebih bagus daripada kenyataan. Evaluasi yang jujur ada di notebook backend (data uji).
