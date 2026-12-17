# Naskah Video Presentasi Proyek Akhir (Target Durasi: 4 Menit 15 Detik)

> **Tips Rekaman untuk Penilaian Bintang 5/5:**
> - Rekam layar (*screen recording*) dalam resolusi 1080p dengan audio mikrofon yang jernih (bisa menggunakan OBS Studio / Loom).
> - Siapkan 2 tab terbuka sebelum mulai merekam: (1) **Dashboard Metabase** (`http://localhost:3001/dashboard/2`), dan (2) tab **Prediksi Risiko Individual & Early Warning** di aplikasi Streamlit Community Cloud Anda.
> - Durasi maksimal adalah **5 menit** — naskah di bawah ini dirancang ~4 menit agar santai, padat, dan tidak terburu-buru.

---

## 00:00 – 00:35 | Pembukaan & Konteks Permasalahan (35 detik)
*(Tampilkan: Cover / README.md atau Halaman Awal Dashboard)*

> "Halo, perkenalkan nama saya **[Nama Anda]**. Hari ini saya akan mempresentasikan proyek akhir Data Science untuk membantu **Jaya Jaya Institut** mengatasi permasalahan tingginya angka *dropout* mahasiswa.
>
> Dari total **4.424 mahasiswa** dalam data historis, sebanyak **1.421 mahasiswa atau 32,1%** mengalami *dropout* — artinya hampir satu dari tiga mahasiswa berhenti sebelum lulus. Tujuan proyek ini adalah membangun **Business Dashboard** untuk memantau faktor penyebab *dropout* serta **Sistem Early Warning Machine Learning** agar kampus dapat mendeteksi mahasiswa berisiko sedini mungkin dan memberikan bimbingan khusus."

---

## 00:35 – 01:55 | Penjelasan Business Dashboard & Temuan Kunci (1 menit 20 detik)
*(Tampilkan: Dashboard Metabase di `http://localhost:3001/dashboard/2` — gerakkan kursor ke KPI, filter interaktif, & grafik)*

> "Mari kita lihat **Business Dashboard** yang telah saya bangun. Di bagian atas terdapat ringkasan KPI utama: total 4.424 mahasiswa, tingkat dropout 32,1%, risiko dropout ekstrem pada mahasiswa yang menunggak SPP sebesar **86,6%**, serta hasil pemetaan Early Warning kami yang menemukan **301 mahasiswa aktif** saat ini berada di kategori *High Risk*.
>
> Dari visualisasi ini, ada tiga temuan terpenting bagi manajemen Jaya Jaya Institut:
> 1. **Pertama, Faktor Finansial adalah pemicu paling tajam.** Mahasiswa yang menunggak SPP memiliki tingkat dropout **86,6%** dibanding hanya **24,7%** pada yang lancar — **3,5 kali lebih berisiko**. Sebaliknya, penerima beasiswa hanya mengalami dropout **12,2%**, jauh lebih rendah dari non-beasiswa sebesar **38,7%**.
> 2. **Kedua, Krisis Akademik terlihat sangat jelas sejak Semester 1 ke Semester 2.** Pada grafik lintasan kelulusan mata kuliah, mahasiswa *Graduate* konsisten meluluskan **90%** mata kuliah di kedua semester. Namun mahasiswa *Dropout* sudah tertinggal di **38,4%** pada Semester 1 dan merosot ke **29,3%** di Semester 2.
> 3. **Ketiga, Disparitas antar Program Studi dan Demografi.** Prodi seperti *Equinculture* (55,3%), *Informatics Engineering* (54,1%), dan *Management Evening* (50,7%) mencatat risiko tertinggi, sementara *Nursing* hanya 15,4%. Selain itu, mahasiswa laki-laki (45,1%), kelas malam (42,9%), dan mahasiswa usia 23 tahun ke atas (46% hingga 58%) memiliki kerentanan jauh lebih tinggi."

---

## 01:55 – 03:20 | Penjelasan Solusi Machine Learning & Demo Prototype (1 menit 25 detik)
*(Tampilkan: Tab `🚨 Early Warning (Mahasiswa Aktif)` lalu Tab `🔮 Prediksi Risiko Individual` di Streamlit)*

> "Untuk menjawab kebutuhan deteksi dini, saya membangun *pipeline machine learning* end-to-end yang bebas *data leakage*. Mahasiswa aktif (`Enrolled`, 794 siswa) dipisahkan terlebih dahulu dari data latih agar tidak menimbulkan *label noise*, sementara 3.630 mahasiswa dengan status akhir (*Dropout* vs *Graduate*) dibagi secara terstratifikasi 80:20 dan dilengkapi 16 fitur rekayasa domain seperti rasio kelulusan mata kuliah dan skor risiko finansial.
>
> Setelah membandingkan enam algoritma melalui *5-Fold Stratified Cross-Validation* dan melakukan *hyperparameter tuning*, model terbaik yang terpilih adalah **XGBoost (Tuned)**. Pada *Holdout Test Set* dengan *threshold* operasional 0,28, model ini mencapai **ROC-AUC 0,970**, **Accuracy 90,8%**, dan **Recall Dropout sebesar 93,7%** — artinya hampir 94% mahasiswa yang berpotensi dropout berhasil terdeteksi sejak dini, dengan ukuran model sangat ringan hanya 96 KB.
>
> *(Klik Tab Early Warning)* Ketika model ini diterapkan pada **794 mahasiswa aktif saat ini**, sistem langsung mengidentifikasi **301 mahasiswa High Risk** dan **195 mahasiswa Medium Risk**, lengkap dengan daftar prioritas yang bisa diunduh CSV oleh konselor akademik.
>
> *(Klik Tab Prediksi Risiko Individual & klik 1 tombol Preset Risiko Tinggi lalu Risiko Rendah)* Pada halaman simulator individual, konselor juga bisa menguji profil mahasiswa baru secara instan. Contohnya pada profil dengan tunggakan SPP dan kelulusan MK rendah ini, sistem menampilkan skor probabilitas risiko pada *gauge chart*, memaparkan faktor pemicu utamanya, serta langsung memberikan rekomendasi tindakan intervensi personal."

---

## 03:20 – 04:15 | Conclusion & Rekomendasi Action Items (55 detik)
*(Tampilkan: Bagian Conclusion & Action Items di README.md atau ringkasan slide)*

> "Sebagai kesimpulan, tingginya dropout di Jaya Jaya Institut terutama didorong oleh kombinasi penurunan kelulusan mata kuliah pada dua semester pertama, kendala pembayaran SPP, serta tantangan adaptasi pada prodi tertentu, kelas malam, dan mahasiswa dewasa.
>
> Untuk menurunkan angka dropout secara nyata, saya merekomendasikan empat **Action Items** prioritas:
> 1. **Segera jalankan konseling wajib** bagi **301 mahasiswa aktif *High Risk***, dengan prioritas awal pada prodi *Management*, *Informatics Engineering*, dan *Veterinary Nursing*.
> 2. **Luncurkan skema relaksasi/cicilan SPP dan mikro-beasiswa retensi** untuk menekan risiko 86,6% pada mahasiswa yang menunggak.
> 3. **Bangun klinik akademik dan *peer-tutoring* wajib** bagi mahasiswa yang tingkat kelulusan mata kuliah Semester 1-nya di bawah 60%, dengan mengadopsi praktik pendampingan sukses dari prodi *Nursing*.
> 4. **Sediakan materi *hybrid* dan jam konsultasi fleksibel** bagi mahasiswa kelas malam dan pekerja usia 23 tahun ke atas, serta lakukan pembaruan prediksi *batch* setiap akhir semester melalui aplikasi Streamlit ini.
>
> Sekian presentasi proyek akhir saya. Terima kasih atas perhatiannya!"
