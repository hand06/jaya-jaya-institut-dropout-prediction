# Proyek Akhir: Menyelesaikan Permasalahan Perusahaan Edutech

## Business Understanding

**Jaya Jaya Institut** adalah institusi pendidikan tinggi yang telah berdiri sejak tahun 2000 dan berhasil mencetak banyak lulusan bereputasi unggul. Namun, di balik keberhasilan tersebut, institusi ini menghadapi persoalan serius berupa tingginya angka mahasiswa yang tidak menyelesaikan pendidikan (**dropout**). Berdasarkan data historis sebanyak **4.424 mahasiswa**, tercatat **1.421 mahasiswa (32,1%) mengalami dropout** — hampir 1 dari setiap 3 mahasiswa berhenti sebelum lulus.

Tingginya tingkat *dropout* menimbulkan dampak multidimensional bagi Jaya Jaya Institut: menurunnya reputasi akademik dan akreditasi kampus, hilangnya potensi pendapatan biaya kuliah (*tuition revenue*), serta terhambatnya masa depan mahasiswa. Oleh karena itu, Jaya Jaya Institut membutuhkan sistem **Early Warning** berbasis *machine learning* dan **Business Dashboard** interaktif agar tim akademik serta manajemen dapat mendeteksi mahasiswa berisiko *dropout* sedini mungkin dan memberikan bimbingan khusus maupun dukungan finansial secara tepat sasaran.

### Permasalahan Bisnis

Berdasarkan latar belakang di atas, proyek ini berfokus menjawab empat permasalahan bisnis utama:
1. **Identifikasi Akar Penyebab Dropout:** Faktor akademik, finansial, demografi, dan program studi apa saja yang paling kuat mendorong mahasiswa melakukan *dropout*?
2. **Pemantauan Performa Secara Terpadu:** Bagaimana menyajikan metrik performa akademik, kondisi pembayaran SPP, dan profil risiko mahasiswa dalam satu *Business Dashboard* yang informatif dan mudah dipahami oleh manajemen?
3. **Deteksi Dini Berbasis Machine Learning:** Bagaimana membangun model klasifikasi *machine learning* berdaya deteksi tinggi (*high recall* & *ROC-AUC*) untuk memprediksi probabilitas *dropout* serta memetakan tingkat risiko pada **794 mahasiswa aktif (`Enrolled`)** saat ini?
4. **Rekomendasi Intervensi Berbasis Data:** Langkah strategis (*action items*) konkret apa yang perlu dijalankan Jaya Jaya Institut untuk menekan angka *dropout* secara berkelanjutan?

### Cakupan Proyek

Proyek ini mencakup siklus *data science* secara penuh (*end-to-end* CRISP-DM):
- **Data Understanding & Exploratory Data Analysis (EDA):** Audit kualitas data (4.424 baris × 37 kolom, 0 *missing values*, 0 duplikat, deteksi anomali kurikulum 180 mahasiswa `Animation and Multimedia Design`), uji signifikansi statistik (*Chi-Square* & *Mann-Whitney U*), serta visualisasi terkurasi dalam [notebook.ipynb](notebook.ipynb).
- **Data Preparation & Leak-Free Feature Engineering:** Pemisahan *Resolved Cohort* (`Dropout` vs `Graduate`, $n = 3.630$) dari *Active Cohort* (`Enrolled`, $n = 794$) untuk menghindari *right-censoring label noise*, pembagian *stratified train/test* 80:20 sebelum transformasi, serta pembangunan 16 fitur rekayasa domain (*approval rate*, tren nilai Sem 1 → Sem 2, *financial risk score*) di dalam `scikit-learn Pipeline` ([utils.py](utils.py)).
- **Modeling, Tuning & Evaluasi Ketat:** *Benchmarking* 6 algoritma (*Dummy Baseline*, *Logistic Regression*, *Random Forest*, *HistGradientBoosting*, *XGBoost*, *LightGBM*) via *5-Fold Stratified Cross-Validation*, *hyperparameter tuning*, optimasi *decision threshold* pada *Out-of-Fold* ($t = 0{,}28$), evaluasi *Holdout Test Set* dengan **95% Bootstrap Confidence Intervals**, *Calibration Curve*, *Permutation Feature Importance*, dan *Slice-Based Error Analysis*.
- **Business Dashboard:** Pembuatan *dashboard* eksekutif **Metabase** yang sudah diekspor lengkap ke [metabase.db.mv.db](metabase.db.mv.db) (*self-contained* memuat seluruh 4.424 data mahasiswa, 12 kartu KPI/visualisasi, dan 5 filter interaktif tanpa perlu database eksternal), pratinjau eksekutif ([dashboard/dashboard-preview.png](dashboard/dashboard-preview.png)), serta tab *Executive Dashboard* terintegrasi di Streamlit.
- **Deployment Prototype Machine Learning:** Pengembangan aplikasi web interaktif menggunakan **Streamlit** ([app.py](app.py)) yang siap dijalankan lokal maupun di **Streamlit Community Cloud**.

### Persiapan

**Sumber data:** [Students' Performance Dataset — Dicoding Academy (UCI Higher Education Dropout Dataset)](https://github.com/dicodingacademy/dicoding_dataset/blob/main/students_performance/README.md) (`data.csv`, 4.424 baris × 37 kolom, pemisah `;`).

**Struktur Proyek:**
```text
student_performance/
├── app.py                                      # Prototipe Streamlit (Dashboard + Early Warning + Predictor)
├── utils.py                                    # FeatureEngineer & pemetaan label resmi (bebas leakage)
├── notebook.ipynb                              # Notebook CRISP-DM end-to-end (terdokumentasi lengkap)
├── data.csv                                    # Dataset mentah Jaya Jaya Institut (4.424 mahasiswa)
├── requirements.txt                            # Dependensi Python (kompatibel Streamlit Community Cloud)
├── README.md                                   # Laporan proyek akhir sesuai templat Dicoding
├── VIDEO_SCRIPT.md                             # Panduan naskah presentasi video (<5 menit)
├── model/
│   ├── dropout_model.joblib                    # Pipeline XGBoost (Tuned) terlatih (96,6 KB)
│   └── model_metadata.json                     # Metrik evaluasi, threshold operasional, & default fitur
├── metabase.db.mv.db                           # Database instance Metabase siap pakai (12 visualisasi + 5 filter)
└── dashboard/
    ├── student_performance_dashboard.csv       # Dataset bersih + label ramah baca + skor Early Warning
    ├── dashboard-preview.png                   # Pratinjau visualisasi Executive Dashboard
    ├── generate_dashboard_preview.py           # Skrip pembangkit pratinjau dashboard
    └── GUIDE_DASHBOARD_DEPLOY.md               # Panduan menjalankan Metabase & deploy Streamlit Cloud
```

**Setup environment:**
```bash
# 1. Buat dan aktifkan virtual environment
python -m venv .venv

# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# 2. Instal seluruh dependensi proyek
pip install -r requirements.txt
```

---

## Business Dashboard

*Business Dashboard* **Jaya Jaya Institut — Student Performance & Dropout Early Warning Dashboard** dirancang menerapkan prinsip desain visualisasi yang bersih, ramah buta warna, hierarkis, dan berintegritas (menampilkan ukuran sampel `n` di samping persentase agar tidak menyesatkan pengambil keputusan).

![Jaya Jaya Institut Student Performance & Early Warning Dashboard](dashboard/dashboard-preview.png)

Komponen utama yang ditampilkan pada *dashboard*:
1. **KPI Executive Cards:** Total Mahasiswa (`4.424`), Tingkat Dropout Keseluruhan (`32,1%` / `1.421` mahasiswa), Risiko Dropout SPP Menunggak (`86,6%` vs `24,7%`), dan Jumlah Mahasiswa Aktif *High Risk* (`301` mahasiswa / `37,9%` dari `794` mahasiswa aktif).
2. **Faktor Risiko Finansial & Demografi:** Membandingkan persentase *dropout* berdasarkan Status SPP, Status *Debtor*, Status Beasiswa, Gender, dan Jadwal Kuliah (*Daytime* vs *Evening*) lengkap dengan garis referensi rata-rata kampus (`32,1%`).
3. **Lintasan Kelulusan Mata Kuliah (Semester 1 → Semester 2):** Menunjukkan jurang performa akademik antara *Graduate* (`90,3% → 90,0%`), *Enrolled* (`68,8% → 64,9%`), dan *Dropout* (`38,4% → 29,3%`).
4. **Peta Tingkat Dropout Antar Program Studi:** Memetakan seluruh 17 program studi dari risiko tertinggi (*Equinculture* `55,3%`, *Informatics Engineering* `54,1%`, *Management Evening* `50,7%`) hingga retensi terbaik (*Nursing* `15,4%`, *Social Service* `18,3%`).
5. **Lonjakan Risiko Berdasarkan Usia Mendaftar & Early Warning 794 Mahasiswa Aktif:** Memetakan risiko lintas kelompok usia serta segmentasi *High Risk* (`301`), *Medium Risk* (`195`), dan *Low Risk* (`298`) untuk tim konseling.

**Akses Business Dashboard (Metabase):**
Dashboard telah dibangun menggunakan **Metabase** dan diekspor ke dalam berkas [metabase.db.mv.db](metabase.db.mv.db) di direktori root proyek. Seluruh 4.424 data mahasiswa, 12 kartu KPI & visualisasi, serta 5 filter interaktif (*Program Studi*, *Status SPP*, *Status Beasiswa*, *Jadwal Kuliah*, *Gender*) sudah tersimpan mandiri (*self-contained*) di dalamnya sehingga langsung dapat dibuka tanpa memerlukan koneksi database eksternal.

- **Email:** `root@mail.com`
- **Password:** `root123`
- **Nama Dashboard:** `Jaya Jaya Institut — Student Performance & Dropout Early Warning Dashboard` (Koleksi: *Jaya Jaya Institut - Student Performance*)

**Cara Menjalankan Dashboard Metabase:**

1. **Menjalankan dari berkas ekspor `metabase.db.mv.db` (pertama kali / di komputer lain / untuk Reviewer):**
   Pastikan **Docker Desktop** sedang menyala (*Engine running*), buka terminal di direktori root proyek, lalu jalankan:
   ```bash
   # Windows (PowerShell) / macOS / Linux:
   docker run -d -p 3000:3000 -v "${PWD}/metabase.db.mv.db:/metabase.db/metabase.db.mv.db" --name metabase metabase/metabase:latest
   ```
   *(Jika port `3000` sudah dipakai container lain, ganti `-p 3000:3000` menjadi `-p 3001:3000` lalu akses `http://localhost:3001`.)*
   Tunggu sekitar **30–60 detik** hingga Metabase siap, lalu buka `http://localhost:3000`, login dengan `root@mail.com` / `root123`, dan buka dashboard pada koleksi **Jaya Jaya Institut - Student Performance**.

2. **Menyalakan kembali setelah Docker ditutup atau komputer di-restart:**
   Buka kembali **Docker Desktop** hingga status *Engine running*, lalu nyalakan container yang sudah ada:
   ```bash
   docker start metabase
   ```
   *(Atau jika memakai container `metabase-jji` di port `3001`: jalankan `docker start metabase-jji`, lalu buka `http://localhost:3001/dashboard/2`. Alternatif tanpa perintah terminal: buka Docker Desktop → menu **Containers** → klik tombol **Play (▶)** pada container Metabase.)*

3. **Mengekspor ulang `metabase.db.mv.db` (jika ada perubahan pada dashboard):**
   ```bash
   docker stop metabase
   docker cp metabase:/metabase.db/metabase.db.mv.db ./metabase.db.mv.db
   ```

*(Versi dashboard interaktif tambahan juga tersedia langsung pada tab **📊 Executive Dashboard** dan **🚨 Early Warning** di aplikasi Streamlit.)*

---

## Menjalankan Sistem Machine Learning

Solusi *machine learning* terbaik yang dipilih setelah membandingkan 6 model (*5-Fold Stratified CV* & *Hyperparameter Tuning*) adalah **XGBoost (Tuned)** yang dibungkus bersama `FeatureEngineer` dan `ColumnTransformer` dalam satu *pipeline* terpadu (`model/dropout_model.joblib`, ukuran `96,6 KB`, latensi inferensi `29,6 ms` per 100 mahasiswa).

**Ringkasan Performa pada Holdout Test Set ($n = 726$, Threshold Operasional $= 0{,}28$):**

| Metrik Evaluasi | Skor Holdout Test Set | Keterangan Bisnis |
| :--- | :---: | :--- |
| **ROC-AUC** | **0,9700** | Daya pemeringkatan risiko sangat tinggi |
| **PR-AUC (Average Precision)** | **0,9707** | Sangat presisi dalam memisahkan kandidat *dropout* |
| **Accuracy** | **90,77%** | Akurasi klasifikasi keseluruhan |
| **Recall (Dropout)** | **93,66%** | Menangkap ~94% mahasiswa yang benar-benar akan *dropout* |
| **Precision (Dropout)** | **84,44%** | Meminimalkan alarm palsu bagi tim konselor akademik |
| **F1-Score (Dropout)** | **0,8881** | Keseimbangan optimal antara *Recall* dan *Precision* |

**Fitur Aplikasi Prototype (`app.py`):**
1. **📊 Executive Dashboard:** Eksplorasi visual interaktif seluruh 4.424 mahasiswa dengan filter Program Studi, Jadwal Kuliah, Status SPP, dan Beasiswa.
2. **🚨 Early Warning (Mahasiswa Aktif):** Daftar prioritas 794 mahasiswa berstatus `Enrolled` yang telah diurutkan berdasarkan probabilitas *dropout*, lengkap dengan tombol unduh CSV untuk konselor.
3. **🔮 Prediksi Risiko Individual:** Form simulasi mahasiswa dengan **3 profil demo sekali klik** (*Risiko Tinggi*, *Risiko Menengah*, *Risiko Rendah*), *gauge chart* probabilitas, penjelasan pemicu risiko, dan rekomendasi tindak lanjut personal.
4. **📂 Prediksi Batch (CSV):** Unggah berkas CSV berisi banyak mahasiswa sekaligus dan unduh hasil klasifikasi risikonya secara instan.

**Cara Menjalankan Prototype secara Lokal:**
```bash
# Pastikan virtual environment aktif dan dependensi sudah terinstal
streamlit run app.py
```
Aplikasi akan terbuka otomatis di peramban pada alamat `http://localhost:8501`.

**Tautan Prototype Streamlit Community Cloud:**
- **Live App URL:** `[Lampirkan tautan https://<nama-app>.streamlit.app Anda di sini — ikuti langkah 3 menit di dashboard/GUIDE_DASHBOARD_DEPLOY.md]`

---

## Conclusion

Berdasarkan analisis menyeluruh pada 4.424 mahasiswa Jaya Jaya Institut serta evaluasi model *machine learning*, dapat ditarik empat kesimpulan utama:
1. **Masalah Dropout Bersifat Struktural dan Terkonsentrasi:** Tingkat *dropout* keseluruhan mencapai **32,1% (1.421 mahasiswa)**, dengan konsentrasi risiko tertinggi pada prodi **Equinculture (55,3%)**, **Informatics Engineering (54,1%)**, dan **Management Evening (50,7%)**. Sebaliknya, prodi **Nursing (15,4%, $n=766$)** dan **Social Service (18,3%, $n=355$)** menjadi *benchmark* retensi terbaik di internal kampus.
2. **Kegagalan Akademik Tahun Pertama adalah Sinyal Prediktor Terkuat:** Hasil *EDA* dan *Permutation Importance* konsisten menunjukkan bahwa jumlah dan rasio mata kuliah yang lulus pada **Semester 1 dan Semester 2** merupakan penentu utama kelulusan. Mahasiswa *dropout* hanya meluluskan rata-rata **38,4%** mata kuliah di Semester 1 dan merosot ke **29,3%** di Semester 2 (dibandingkan **90,3% → 90,0%** pada mahasiswa *Graduate*).
3. **Tekanan Finansial & Profil Non-Tradisional Memperparah Risiko Secara Eksponensial:** Mahasiswa yang menunggak SPP mencatat tingkat *dropout* ekstrem sebesar **86,6%** (**3,5x lebih tinggi** dari mahasiswa yang lancar membayar SPP sebesar 24,7%), status *Debtor* mencapai **62,0%**, sedangkan penerima **Beasiswa** hanya **12,2%** (**3,2x lebih rendah** dari non-beasiswa 38,7%). Selain itu, mahasiswa **laki-laki (45,1%)**, **kelas malam (42,9%)**, dan **usia mendaftar ≥23 tahun (46,0%–58,0%)** jauh lebih rentan dibandingkan kelompok usia ≤19 tahun (21,0%).
4. **Sistem Early Warning Siap Digunakan untuk Menyelamatkan Mahasiswa Aktif:** Model **XGBoost (Tuned)** mencapai **ROC-AUC 0,9700** dan **Recall Dropout 93,66%** pada *Holdout Test Set* dengan performa adil lintas segmen demografi. Saat diterapkan pada **794 mahasiswa aktif (`Enrolled`)**, model berhasil memetakan **301 mahasiswa (37,9%) berstatus *High Risk* (≥70%)** dan **195 mahasiswa (24,6%) berstatus *Medium Risk*** — dengan konsentrasi *High Risk* terbesar berada di prodi *Management* (52 siswa), *Informatics Engineering* (42 siswa), dan *Veterinary Nursing* (36 siswa).

### Rekomendasi Action Items

Untuk menurunkan angka *dropout* Jaya Jaya Institut secara terukur pada semester berjalan dan mendatang, berikut rekomendasi *action items* prioritas:

- **Aktivasi Intervensi Early Warning Segera pada 301 Mahasiswa Aktif *High Risk*:** Gunakan daftar prioritas dari tab *Early Warning* (`app.py` / `dashboard/student_performance_dashboard.csv`) untuk menjadwalkan sesi konseling wajib bersama dosen wali dalam 2 minggu pertama semester baru, dimulai dari prodi dengan jumlah *High Risk* terbanyak (*Management*, *Informatics Engineering*, dan *Veterinary Nursing*).
- **Skema Relaksasi SPP, Pengingat Proaktif, & Mikro-Beasiswa Retensi:** Karena tunggakan SPP memicu risiko *dropout* hingga **86,6%** sementara beasiswa menekan *dropout* hingga **12,2%**, bagian keuangan perlu meluncurkan program cicilan SPP fleksibel, sistem pengingat sebelum jatuh tempo, serta mikro-beasiswa darurat bagi mahasiswa berstatus *Debtor/Overdue* yang masih menunjukkan komitmen akademik.
- **Klinik Akademik Wajib & *Peer-Tutoring* Akhir Semester 1:** Tetapkan aturan intervensi otomatis setiap kali rasio kelulusan mata kuliah mahasiswa di Semester 1 berada di bawah **60%** — sebelum terjadi penurunan tajam di Semester 2. Fokuskan tutor sebaya pada mata kuliah dasar di prodi *Informatics Engineering*, *Equinculture*, dan *Management (Evening)*, sembari mengadopsi pola pendampingan prodi *Nursing* (*dropout* 15,4%).
- **Program Dukungan Fleksibel bagi Mahasiswa Kelas Malam & Usia ≥23 Tahun:** Mengingat tingkat *dropout* kelompok usia ≥23 tahun mencapai **46%–58%** dan kelas malam **42,9%**, sediakan materi perkuliahan *hybrid*/rekaman video, jadwal konsultasi akademik malam hari/akhir pekan, serta modul manajemen waktu khusus mahasiswa pekerja.
- **Integrasi Berkala Sistem Prediksi ke SIAKAD Kampus:** Jadwalkan pembaruan prediksi *batch* (menggunakan fitur *Batch CSV* di `app.py`) setiap akhir UTS dan UAS agar pimpinan fakultas selalu memperoleh pembaruan *dashboard* risiko retensi secara real-time setiap semester.
