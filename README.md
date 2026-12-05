# Deteksi Transaksi Fraud Kartu Kredit Menggunakan Metode Klasifikasi

Proyek Akhir Praktikum Data Science 2026/2027, kelas IF-A, Program Studi Informatika, Universitas Pembangunan Nasional "Veteran" Yogyakarta.

**Dosen pengampu:** Dhimas Arief Dharmawan.

## Ringkasan

Proyek membandingkan SVM linear dan Random Forest untuk membantu analis memprioritaskan pemeriksaan transaksi yang berisiko fraud. **Laporan akhir utama adalah [notebook 04](04_proyek_akhir_100000_svm_random_forest.ipynb)**, dengan alur Business Understanding, Data Gathering, EDA, Cleaning, Preprocessing, Seleksi Fitur, Modeling dan Tuning, Evaluasi, serta Kesimpulan.

Eksperimen utama memakai sampel stratified acak 100.000 transaksi dari sumber yang sudah dideduplikasi. Data dibagi menjadi **80.000 train dan 20.000 test**, dengan proporsi fraud tetap mendekati sumber. Model dipilih berdasarkan rata-rata PR-AUC validasi silang 5-fold pada data latih. **Random Forest terpilih**; penghematan finansial dan kesiapan operasional belum dibuktikan.

[Notebook 03](03_proyek_akhir_svm_random_forest.ipynb) menyimpan eksperimen pendahuluan 1k. [Notebook 00](00_perbandingan_model_1k_100k_dataset_full.ipynb) adalah lampiran prediksi seluruh dataset bersih memakai dua model pilihan yang sudah tersimpan. Hasil lampiran bukan pengganti hasil test terpisah pada notebook 04.

## Eksperimen lanjutan di branch codex/eksperimen-fraud-rf-svm

Branch ini menambahkan percobaan ukuran latih, seleksi fitur, tuning RF/SVM, dan penjelasan PR-AUC. **Acuan proyek tetap RF Notebook 04 dari main**. RF 180k dari Notebook 05 memberi hasil test historis tertinggi sejauh ini.

| Hasil pada test yang sama | PR-AUC | Precision | Recall | Fraud ditemukan | Terlewat | Alarm keliru |
|---|---:|---:|---:|---:|---:|---:|
| Acuan main — RF Notebook 04 | 0,7872 | 95,83% | 69,70% | 23 | 10 | 1 |
| **RF 180k / 30 fitur / bobot asli — Notebook 05** | **0,8045** | **96,30%** | **78,79%** | **26** | **7** | **1** |
| RF 180k / 30 fitur / hasil tuning — Notebook 08 | 0,7905 | 92,86% | 78,79% | 26 | 7 | 2 |
| RF penuh / konfigurasi Notebook 08 — Notebook 10 dan 11 | 0,7908 | 92,86% | 78,79% | 26 | 7 | 2 |

[Baca perubahan per notebook, rincian tuning, dan kesimpulan](docs/eksperimen-lanjutan.md) · [Lihat kurva PR/ROC](docs/figures/kurva-pr-dan-roc.png) · [Unduh CSV metrik test](hasil_eksperimen_lanjutan/ringkasan_test.csv).

![Perbandingan PR-AUC, alarm keliru, dan fraud terlewat](docs/figures/perbandingan-hasil-test.png)

## Anggota tim dan kontribusi

| Nama | NIM | Tanggung jawab materi | Cakupan |
|---|---|---|---|
| Raflin Madani | 123240078 | Business Understanding | Permasalahan fraud, stakeholder, rumusan masalah, tujuan dan metrik keberhasilan, manfaat bisnis, risiko, serta batasan proyek. |
| Farabian Nabil Alauzi | 123240058 | Data Understanding dan Data Preprocessing | Sumber dan karakteristik dataset, arti fitur, EDA, audit kualitas dan cleaning sebelum/sesudah, pembagian data, scaling, penanganan imbalance, serta alasan seleksi fitur. |
| Raihan Buono Putra | 123240090 | Modelling | Alasan pemilihan SVM dan Random Forest, parameter model, cross-validation, hyperparameter tuning, proses training, serta penyimpanan model dan preprocessing. |
| Waladi Lintang Novianto | 123240065 | Evaluation dan Conclusion | Precision, recall, F1-score, PR-AUC/AP, confusion matrix dan grafik evaluasi, perbandingan serta dasar pemilihan model, interpretasi hasil bisnis, kesimpulan, keterbatasan, dan tindak lanjut. |

## Pertanyaan proyek

1. Bagaimana distribusi, kualitas, dan keterbatasan data transaksi?
2. Fitur dan persiapan data apa yang digunakan beserta alasannya?
3. Bagaimana SVM linear dan Random Forest bekerja pada data yang sangat tidak seimbang, serta apa pengaruh undersampling data latih?
4. Model mana yang dipilih berdasarkan validasi, dan bagaimana precision, recall, F1-score, serta PR-AUC-nya pada data uji?

Pertanyaan ini merupakan rumusan penelitian. Penjelasan serta jawaban terdapat dalam Business Understanding dan kesimpulan notebook 04.

## Sumber data dan ketentuan penggunaan

- **Dataset:** [Credit Card Fraud Detection, Kaggle — ULB Machine Learning Group](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).
- **Cakupan:** transaksi kartu kredit di Eropa selama dua hari pada September 2013.
- **Sumber asli:** 284.807 transaksi, terdiri dari 492 fraud dan 284.315 normal (sekitar 0,173% fraud).
- **Setelah deduplikasi:** 283.726 transaksi unik, terdiri dari 473 fraud dan 283.253 normal. Penghapusan mengasumsikan baris identik adalah salinan; ID transaksi asli tidak tersedia.
- **Ketentuan penggunaan:** mengikuti informasi lisensi database dan konten pada halaman sumber Kaggle (Open Database / Database Contents). Data digunakan dengan atribusi untuk proyek akademik.
- **Sitasi:** Andrea Dal Pozzolo, Olivier Caelen, Reid A. Johnson, dan Gianluca Bontempi. *Calibrating Probability with Undersampling for Unbalanced Classification*. IEEE Symposium on Computational Intelligence and Data Mining, 2015.

### Data dictionary

| Kolom | Tipe / unit | Deskripsi |
|---|---|---|
| `Time` | Numerik, detik | Waktu relatif sejak transaksi pertama pada sumber. |
| `Amount` | Numerik, EUR | Nilai transaksi sesuai dokumentasi sumber. |
| `V1`–`V28` | Numerik | Komponen PCA yang sudah disediakan sumber; variabel bisnis aslinya anonim. |
| `Class` | Biner | Target: 0 normal, 1 fraud. Tidak digunakan sebagai fitur input. |

Terdapat **31 kolom: 30 fitur input dan 1 target**. Proyek tidak menghitung ulang PCA atau membuat fitur turunan dari komponen anonim.

## Struktur repository

| File / folder | Fungsi |
|---|---|
| [04_proyek_akhir_100000_svm_random_forest.ipynb](04_proyek_akhir_100000_svm_random_forest.ipynb) | Laporan akhir utama; eksperimen 100k dengan test terpisah. |
| [03_proyek_akhir_svm_random_forest.ipynb](03_proyek_akhir_svm_random_forest.ipynb) | Laporan eksperimen pendahuluan 1k. |
| [00_perbandingan_model_1k_100k_dataset_full.ipynb](00_perbandingan_model_1k_100k_dataset_full.ipynb) | Lampiran prediksi seluruh dataset; memuat model tersimpan tanpa training ulang. |
| `01_eda.ipynb`, `02_feature_selection.ipynb`, `setupV2.ipynb` | Riwayat EDA, seleksi fitur, dan persiapan data. Keputusan akhir mengacu notebook 04. |
| `01_eda_representativitas_bias_uts.ipynb` | Studi terpisah sampel acak untuk tugas UTS; bukan evaluasi sampel modeling 04. |
| `creditcard_100000.csv` | Sampel kerja 100k: 99.833 normal dan 167 fraud. |
| `creditcard_1000.csv` | Subset awal: 508 normal dan 492 fraud sebelum deduplikasi. |
| `creditcard_full_clean.csv.gz` | Seluruh 283.726 transaksi bersih, dikompres tanpa mengubah isi CSV. |
| `hasil_03_1k/`, `hasil_04_100k/` | Paket model/scaler `.joblib` dan tabel hasil eksperimen asal. |
| `hasil_00_full/` | Audit cleaning dan ringkasan evaluasi prediksi dataset penuh. |
| `rujukan/panduan proyek/`, `rujukan/ppt/`, `rujukan/modul/` | Panduan proyek, PPT progres, dan modul praktikum. |
| `arsip/` | Salinan isi GitHub sebelum penyelarasan laporan akhir; versi lama tetap dipertahankan. |
| `requirements.txt`, `.gitignore` | Dependensi dan pengecualian berkas lokal/keluaran yang dapat dibuat ulang. |

## Cara menjalankan

### 1. Siapkan lingkungan

Gunakan **Python 3.12**. Lingkungan hasil tersimpan memakai Python 3.12.10 dan scikit-learn 1.9.1. Versi library analisis dan penyimpanan model dicantumkan pada `requirements.txt`.

```bash
git clone https://github.com/RaflinMadani/Credit-Card-Fraud-Detection.git
cd Credit-Card-Fraud-Detection
python -m pip install -r requirements.txt
python -m jupyter notebook
```

Notebook juga dapat dibuka melalui VS Code dengan kernel Python yang berisi dependensi tersebut. File data 100k dan data penuh disiapkan secara lokal. Ikuti [langkah reproduksi](docs/eksperimen-lanjutan.md#reproduksi-eksperimen) untuk membuat kedua CSV dari sumber.

### 2. Laporan utama: notebook 04

1. Buka `04_proyek_akhir_100000_svm_random_forest.ipynb` dari folder repository.
2. Pastikan `creditcard_100000.csv` berada di folder yang sama.
3. Gunakan **Restart Kernel and Run All** untuk mereproduksi training, validasi, tuning, dan evaluasi.
4. Tabel/grafik hasil eksekusi yang sudah tersimpan dapat dibaca tanpa mengulang training.

Buat CSV 100k dengan [script persiapan](scripts/siapkan_data_lanjutan.py) atau gunakan CSV eksperimen yang sudah kamu simpan. Sel `buat_sampel_ulang = False` dilewati secara default. Untuk mereproduksi pembuatan sampel dari sumber, unduh `creditcard.csv` asli dari Kaggle, letakkan pada `../archive/creditcard.csv`, lalu aktifkan sel tersebut. Kode menghapus duplikat, mengambil 100.000 transaksi secara stratified dengan seed 42, kemudian menyimpan CSV kerja.

### 3. Lampiran prediksi: notebook 00

1. Buka `00_perbandingan_model_1k_100k_dataset_full.ipynb`.
2. Pastikan `creditcard_full_clean.csv.gz` dan folder `hasil_03_1k/` serta `hasil_04_100k/` tersedia.
3. Jalankan **Run All**. Pandas membaca file `.csv.gz` secara langsung, tanpa ekstraksi manual.

Notebook 00 **tidak melatih atau melakukan tuning**. Ia memuat SVM pilihan dari 03 dan Random Forest pilihan dari 04, memakai scaler/fitur tersimpan, lalu memprediksi seluruh 283.726 baris yang sama. Prediksi per baris dibuat menjadi `hasil_00_full/hasil_prediksi_full.csv`; keluaran ini dapat dibuat ulang dan tidak wajib disertakan dalam Git. File model asal tidak ditulis ulang. Gunakan lingkungan dependensi yang sama untuk memuat model `.joblib` milik proyek.

### 4. Eksperimen awal dan studi tambahan

Notebook 03 memakai `creditcard_1000.csv`; setelah 19 duplikat fraud dihapus tersisa 981 transaksi, dibagi menjadi 784 train dan 197 test. Data awal diperkaya fraud sehingga proporsinya berbeda dari sumber. Model pilihan asal adalah SVM berdasarkan validasi.

Notebook `01_eda_representativitas_bias_uts.ipynb` berisi studi sampel acak tersendiri dengan SMD, statistik KS, dan interval Wilson, serta memerlukan sumber penuh. Studi ini tidak membuktikan representativitas subset 1k maupun sampel stratified baru pada notebook 04. SMD lama sekitar 0,0044 tidak dipakai sebagai bukti sampel modeling baru. Klaim p-value KS tanpa output pendukung tidak digunakan dalam laporan utama.

## Alur pengerjaan dan keputusan utama notebook 04

### Cleaning, sampling, dan pembagian data

| Tahap | Jumlah transaksi | Normal | Fraud |
|---|---:|---:|---:|
| Sumber asli | 284.807 | 284.315 | 492 |
| Setelah deduplikasi | 283.726 | 283.253 | 473 |
| Sampel kerja stratified | 100.000 | 99.833 | 167 |
| Train (80%) | 80.000 | 79.866 | 134 |
| Test (20%) | 20.000 | 19.967 | 33 |

Sampel kerja memiliki nol missing value dan nol duplikat tersisa. Imputasi tidak diperlukan. Kandidat outlier dan Amount nol dipertahankan karena belum ada bukti salah input. Stratifikasi mempertahankan proporsi kelas mendekati sumber setelah deduplikasi; itu tidak otomatis menjamin semua pola transaksi terwakili. Tidak semua fraud sumber masuk sampel 100k.

### Preprocessing dan penanganan ketidakseimbangan

- Semua input numerik, sehingga encoding tambahan tidak diperlukan.
- SVM memakai RobustScaler untuk Amount dan StandardScaler untuk Time/V1–V28; scaler di-fit hanya pada bagian latih terkait.
- RF memakai fitur asli tanpa scaling.
- Bandingkan distribusi train asli, fraud:normal 1:10, dan 1:20. Undersampling hanya mengambil sebagian normal dan mempertahankan semua fraud dalam bagian latih yang bersangkutan.
- Undersampling diulang di bagian latih setiap fold; validasi dan test tetap berdistribusi alami. Pada parameter awal, strategi distribusi asli mendapat PR-AUC validasi tertinggi untuk kedua model.

### Seleksi fitur

Audit menggunakan Pearson terhadap Class, mutual information, dan redundansi antar-fitur pada data latih. Korelasi negatif bukan alasan otomatis menghapus fitur; hubungan linear kecil tidak meniadakan kemungkinan interaksi/nonlinearitas.

Pembanding fitur memakai RF 100 pohon, max_depth=5, rasio train 1:20, serta pemilihan fitur ulang dalam setiap train fold:

| Set fitur | Rata-rata PR-AUC validasi |
|---|---:|
| 30 fitur | 0,7377 |
| Top 10 Pearson | 0,7540 |
| Top 10 setelah pemeriksaan redundansi | 0,7540 |

Tidak ada pasangan kandidat melewati batas |r| > 0,90, sehingga versi ringkas tetap 10 fitur dalam pembanding ini. **Eksperimen utama mempertahankan 30 fitur sebagai keputusan awal tim**, bukan karena 30 mendapat skor tertinggi pada uji terbatas tersebut. Optimasi set fitur bersama parameter merupakan tindak lanjut; tidak dibuat fitur turunan dari komponen PCA anonim.

### Modeling dan pencarian parameter

Lima fold stratified dibentuk dari 80.000 train. Setiap putaran memakai 64.000 latih fold dan 16.000 validasi fold; 20.000 test tetap disisihkan. Modul 6 menjadi rujukan SVM dan Modul 7 menjadi rujukan RF.

Pencarian bertahap membandingkan strategi sampling pada parameter awal, lalu melakukan tuning pada strategi terpilih untuk setiap model. Ini bukan pencarian seluruh kombinasi parameter dan strategi. Pemakaian CV berulang untuk memilih konfigurasi dapat membuat skor pilihan optimistis; hasil holdout dilaporkan terpisah.

| Model | Parameter tuning | Konfigurasi akhir | PR-AUC CV |
|---|---|---|---:|
| SVM linear | C = 0,01; 0,1; 1 | C=0,01; distribusi train asli | 0,7323 |
| Random Forest | 100/300 pohon; depth 5/None | 100 pohon; depth=None; distribusi train asli | **0,8344** |

`random_state=42` mengatur keacakan agar dapat diulang; tidak dituning. Model akhir dilatih pada seluruh 80.000 train sesuai konfigurasi pilihan. Tidak ada penyesuaian berdasarkan hasil test.

## Hasil utama pada test notebook 04

| Metrik | SVM linear | Random Forest |
|---|---:|---:|
| PR-AUC validasi terbaik | 0,7323 | **0,8344** |
| SD PR-AUC antar-fold | 0,0974 | 0,0732 |
| PR-AUC test | 0,6736 | **0,7872** |
| Average Precision (AP) test | 0,6763 | **0,7818** |
| Precision fraud | 80,00% | **95,83%** |
| Recall fraud | **72,73%** | 69,70% |
| F1 fraud | 0,7619 | **0,8070** |
| Fraud ditemukan (TP) | **24** | 23 |
| Fraud terlewat (FN) | **9** | 10 |
| Normal salah mendapat alarm (FP) | 6 | **1** |

**RF dipilih berdasarkan PR-AUC CV**, bukan karena memaksimalkan recall. Pada test, RF melewatkan satu fraud lebih banyak daripada SVM, dengan lima alarm keliru lebih sedikit. Threshold operasional dan biaya kesalahan belum ditetapkan. Test hanya berisi 33 fraud, sehingga satu kasus mengubah recall sekitar 3,03 poin persentase.

Precision = TP/(TP+FP); recall = TP/(TP+FN); F1 adalah rata-rata harmonik keduanya. PR-AUC dihitung dengan integrasi trapesium kurva precision–recall, sedangkan AP menggunakan pembobotan kenaikan recall. Keduanya bukan persentase prediksi benar. PR-AUC trapesium baseline skor konstan dapat sekitar 0,5 karena interpolasi titik ujung; AP baseline sama dengan prevalensi, yaitu 0,00165 pada test ini.

Grafik pada laporan meliputi confusion matrix, kurva PR, dan feature importance RF. Importance menggambarkan pengurangan impurity pohon, bukan sebab terjadinya fraud atau makna bisnis asli komponen PCA.

## Lampiran prediksi seluruh dataset: notebook 00

| Model tersimpan | Precision | Recall | F1 | PR-AUC | FP |
|---|---:|---:|---:|---:|---:|
| SVM dari eksperimen 1k | 9,10% | **88,58%** | 0,1650 | 0,4112 | 4.187 |
| RF dari eksperimen 100k | **96,04%** | 82,03% | **0,8848** | **0,8777** | **16** |

Keduanya memprediksi seluruh 283.726 transaksi bersih, termasuk 473 fraud, tanpa training ulang. **Dataset ini mencakup data latih lama**, sehingga tabel bukan evaluasi pada test independen. Algoritma dan parameter juga berbeda; selisih hasil tidak membuktikan pengaruh ukuran data latih saja. Angka lampiran tidak menggantikan hasil test notebook 04.

## Keterbatasan dan tindak lanjut

- Sumber hanya dua hari pada 2013; split acak tidak mensimulasikan prediksi periode mendatang.
- Contoh fraud train/test terbatas walaupun total baris besar; estimasi kinerja memiliki ketidakpastian.
- Anonimisasi PCA membatasi interpretasi. Identitas kartu dan atribut sensitif tidak tersedia, sehingga ketergantungan transaksi dan fairness kelompok belum dapat diperiksa penuh.
- Kebenaran label mengikuti penyedia dataset. Deduplikasi mengasumsikan baris identik adalah salinan.
- Pencarian bertahap dan keputusan mempertahankan 30 fitur belum membuktikan konfigurasi optimal.
- Skor SVM/RF belum dikalibrasi sebagai probabilitas operasional. Penentuan threshold harus menggunakan validasi dan kebutuhan biaya/kapasitas analis, bukan test.
- Hasil belum membuktikan penghematan finansial atau kesiapan penerapan pada transaksi saat ini.

## Rujukan dan kelengkapan pengumpulan

Notebook 04 memuat pemetaan bab ke panduan proyek akhir. Materi sumber pada riwayat proyek berada pada `rujukan/panduan proyek/`, `rujukan/ppt/`, dan `rujukan/modul/`. PPT Progress 1 dan 2 mendokumentasikan tahap awal; laporan akhir memakai hasil eksperimen 100k pada notebook 04.

Riwayat proyek menyimpan versi lama di `arsip/` beserta riwayat Git. Arsip tersebut adalah catatan historis dan dapat mengandung klaim atau konfigurasi lama yang sudah dikoreksi pada laporan utama. Rujukan teknis: [SVC](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html), [Random Forest](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html), [resampling dan leakage](https://imbalanced-learn.org/stable/common_pitfalls.html), dan [penyimpanan model](https://scikit-learn.org/stable/model_persistence.html).

## Kesimpulan eksperimen lanjutan

**Acuan utama tetap RF 80k dari Notebook 04 di main.** Pada test historis yang sama, **RF 180k, 30 fitur, dan bobot asli** merupakan hasil terbaik sejauh ini: **PR-AUC 0,8045, precision 96,30%, recall 78,79%, dan F1 0,8667**. Model menemukan 26 fraud, melewatkan 7, dan menghasilkan satu alarm keliru. Dibanding acuan, ada tiga fraud tambahan yang tertangkap dengan jumlah alarm keliru yang sama.

**Pemenang validasi grid RF** pada ukuran 180k adalah Notebook 08 (PR-AUC CV 0,8595). Pengujian lanjut pada ukuran penuh di Notebook 10 dan reproduksi di Notebook 11 memperoleh PR-AUC test 0,7908. Target 0,90 belum tercapai. Evaluasi calon akhir sebaiknya memakai data uji baru karena hasil di branch ini berbagi satu test historis.

[Lihat penjelasan, ROC-AUC, tabel lengkap, dan langkah reproduksi](docs/eksperimen-lanjutan.md).
