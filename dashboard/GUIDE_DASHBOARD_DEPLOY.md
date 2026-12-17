# Panduan Menjalankan Metabase Dashboard & Deploy Streamlit Community Cloud

## Bagian 1: Business Dashboard Metabase (`metabase.db.mv.db`) — SUDAH SIAP PAKAI!

Berkas **`metabase.db.mv.db`** di direktori root proyek sudah dibangun dan diekspor secara lengkap (*self-contained*, memuat 4.424 data mahasiswa, 4 KPI Cards, 7 Grafik Visualisasi, 1 Tabel Prioritas Intervensi, dan 5 Filter Interaktif — tanpa perlu setup Supabase/database eksternal!).

### Kredensial Login Metabase
- **Email:** `root@mail.com`
- **Password:** `root123`
- **Nama Dashboard:** `Jaya Jaya Institut — Student Performance & Dropout Early Warning Dashboard` (di koleksi *Jaya Jaya Institut - Student Performance*)

### Cara Membuka Dashboard Metabase (Lokal / Untuk Reviewer & Rekaman Video)
1. Pastikan **Docker Desktop** sedang menyala.
2. Jika container `metabase-jji` Anda sedang aktif di port `3001`, langsung buka:
   **`http://localhost:3001/dashboard/2`**
3. Untuk menjalankan dari nol menggunakan berkas ekspor `metabase.db.mv.db` (persis seperti yang dilakukan Reviewer):
   ```powershell
   docker run -d -p 3000:3000 -v "${PWD}/metabase.db.mv.db:/metabase.db/metabase.db.mv.db" --name metabase-review metabase/metabase:latest
   ```
   Tunggu ±1 menit lalu buka **`http://localhost:3000`** dan login dengan `root@mail.com` / `root123`.

---

## Bagian 2: Deploy Prototipe ke Streamlit Community Cloud (±3 Menit)

1. Buat repositori **Publik** baru di **GitHub** (misalnya `jaya-jaya-institut-dropout-prediction`).
2. Unggah (*push*) seluruh berkas proyek ini ke branch `main` (`.gitignore` sudah mengecualikan folder `.venv/`):
   - Wajib ada di GitHub: `app.py`, `utils.py`, `requirements.txt`, `data.csv`, `notebook.ipynb`, `README.md`, `metabase.db.mv.db`, folder `model/`, dan folder `dashboard/`.
3. Buka [Streamlit Community Cloud](https://share.streamlit.io/) → login dengan GitHub → klik **Create app / New app**.
4. Pilih repositori GitHub Anda → Branch: `main` → Main file path: **`app.py`** → klik **Deploy!**.
5. Tunggu ±2–3 menit sampai aplikasi aktif, lalu salin URL `https://<nama-app>.streamlit.app` dan tempelkan ke bagian `## Menjalankan Sistem Machine Learning` pada `README.md`.
