# Eksperimen lanjutan deteksi fraud kartu kredit

**Data Science IF-A · UPN "Veteran" Yogyakarta**

| Nama | NIM |
|---|---|
| Farabian Nabil Alauzi | 123240058 |
| Waladi Lintang Novianto | 123240065 |
| Raflin Madani | 123240078 |
| Raihan Buono Putra | 123240090 |

**Model pilihan eksperimen ini adalah Random Forest 180k dari Notebook 05.** Pada test historis yang sama, model ini mencapai **PR-AUC 0,8045**, menemukan **26 dari 33 fraud**, melewatkan **7 fraud**, dan menghasilkan **1 alarm keliru**. Dibanding RF dari Notebook 04, model ini menemukan **3 fraud tambahan** dengan jumlah alarm keliru yang sama.

[Branch `main`](https://github.com/RaflinMadani/Credit-Card-Fraud-Detection/tree/main) mendokumentasikan percobaan lanjutan dengan Notebook 04 sebagai acuan awal.

## Struktur direktori

- `04_*.ipynb` – `12_*.ipynb`: notebook inti eksperimen dan evaluasi (penomoran mengikuti urutan eksperimen aktif; draf perantara tidak disertakan).
- [model_rf_180k_terbaik.joblib](model_rf_180k_terbaik.joblib): model Random Forest 180k terpilih dari Notebook 05.
- `hasil_04_100k/`: model, scaler, dan hasil evaluasi acuan dari Notebook 04.
- `archive/`: notebook, data sampel 1k, dan hasil eksperimen awal sebelum pengembangan 100k/180k.
- [requirements.txt](requirements.txt): daftar dependensi Python yang digunakan.

## Notebook dan cakupan percobaan

| Notebook | Percobaan | Cakupan |
|---|---|---|
| [04](04_proyek_akhir_100000_svm_random_forest.ipynb) | Acuan SVM linear dan Random Forest pada sampel 100k | 80.000 latih dan 20.000 test. Mencoba distribusi asli dan dua rasio undersampling, lalu tuning 3 nilai C untuk SVM dan 4 kombinasi pohon/kedalaman untuk RF pada 5 fold. |
| [05](05_eksperimen_fitur_dan_pr_auc_100k.ipynb) | Uji 10 vs 30 fitur, pembobotan, model alternatif, ambang, dan ukuran data | 9 konfigurasi model dilatih pada 5 fold. Skor 1 ensemble dibuat dari dua model yang sudah dilatih. Ada 15 ambang, 2 skenario komposisi latih, dan 3 ukuran latih pada uji terpisah. |
| [07](07_grid_svm_ukuran_data_dan_fitur.ipynb) | Grid LinearSVC sepanjang 3 ukuran latih dan set 9, 10, serta 30 fitur | **135 konfigurasi × 5 fold = 675 skor validasi.** Satu pemenang per pasangan ukuran dan fitur diuji, sehingga ada 9 hasil test. |
| [08](08_grid_rf_200k.ipynb) | Grid RF pada 180.000 latih untuk set 9, 10, dan 30 fitur | **216 konfigurasi × 5 fold = 1.080 skor validasi.** Satu pemenang per set fitur diuji, sehingga ada 3 hasil test. |
| [12](12_rf_180k_terbaik_nb05_prediksi_full.ipynb) | Verifikasi dan perbandingan model tersimpan dari 04 dan 05 | Memuat dua model. Mengulang penilaian test lama, menilai data di luar latih masing-masing, dan membandingkan keduanya pada transaksi yang sama-sama belum dipakai untuk melatih model. |

Satu konfigurasi berarti satu kombinasi parameter, ukuran latih, dan set fitur sesuai grid. Lima fold memberi lima skor validasi untuk setiap konfigurasi. Kandidat 9 dan 10 fitur dipilih dari korelasi Pearson absolut terhadap `Class` pada bagian latih tiap fold. Set 30 fitur berisi `Time`, `Amount`, dan `V1`–`V28`.

## Notebook 05 dan konfigurasi yang dipilih

1. **Jumlah fitur.** Pada RF dasar dengan setelan sama, 30 fitur memperoleh PR-AUC CV **0,8344**, sedangkan 10 fitur **0,8127**. Di test historis, 30 fitur mendapat PR-AUC **0,7872** dan menemukan 23 fraud. Sepuluh fitur mendapat PR-AUC **0,7853** dan menemukan 24 fraud. Keduanya menghasilkan satu alarm keliru.
2. **Model alternatif dan ambang.** Percobaan mencakup RF berbobot fraud 5×, Extra Trees, Histogram Gradient Boosting, serta gabungan skor RF dan boosting. Pemenang CV tahap ini adalah RF 30 fitur berbobot 5× dengan PR-AUC **0,8451**. PR-AUC test-nya **0,7849**. Pada test, menaikkan ambang kandidat ini dari 0,50 ke 0,65 mengurangi fraud yang ditemukan dari **26 ke 24**, dengan satu alarm keliru pada kedua ambang.
3. **Pengayaan fraud A/B.** A memakai 80.000 transaksi latih asli dengan **134 fraud**. B mengganti 306 transaksi normal dengan 306 fraud unik dari luar sampel 100k, sehingga ada **440 fraud** dalam 80.000 latih. PR-AUC CV berubah dari **0,8344 ke 0,8468**, sementara PR-AUC test berubah dari **0,7872 ke 0,7801**. B menemukan 3 fraud tambahan dan menambah 3 alarm keliru pada test lama.
4. **Ukuran latih.** Dari data B, ditambahkan transaksi normal untuk membandingkan tiga ukuran dengan pengaturan RF tetap. Semua hasil di bawah memakai test yang sama, yaitu 20.000 transaksi dengan 33 fraud.

| Ukuran latih | Fraud latih | PR-AUC test | Fraud ditemukan | Fraud terlewat | Alarm keliru |
|---|---:|---:|---:|---:|---:|
| 80.000 diperkaya | 440 | 0,7801 | 26 dari 33 | 7 | 4 |
| **180.000 diperkaya** | **440** | **0,8045** | **26 dari 33** | **7** | **1** |
| 263.726 diperkaya | 440 | 0,7992 | 26 dari 33 | 7 | 1 |

**Model pilihan** berasal dari uji ukuran latih 180k yang dikembangkan dari data B. Model ini memakai **30 fitur**, **100 pohon**, `max_depth=None`, `max_features="sqrt"`, `min_samples_leaf=1`, `class_weight=None` (bobot awal 1×), dan `random_state=42`. Alarm dihitung saat skor fraud **lebih besar dari 0,50**. Model tersedia di [model_rf_180k_terbaik.joblib](model_rf_180k_terbaik.joblib).

## Notebook 07 dan 08

**Notebook 07.** LinearSVC mencoba nilai C **0,001 / 0,01 / 0,1 / 1 / 10** serta bobot **asli / 5× / balanced** pada 80.000, 180.000, dan 263.726 transaksi latih. Pemenang CV memakai 80k, 30 fitur, C = 0,1, serta bobot 5× dan mendapat PR-AUC CV **0,7670**. Pada test, varian 30 fitur dari tiga ukuran sama-sama menemukan 25 dari 33 fraud. Menambah data latih menekan alarm keliru dari 13 menjadi 5.

| LinearSVC, 30 fitur | PR-AUC test | Precision | Recall | Fraud ditemukan | Fraud terlewat | Alarm keliru |
|---|---:|---:|---:|---:|---:|---:|
| 80k, terbaik di CV | 0,6883 | 65,79% | 75,76% | 25 dari 33 | 8 | 13 |
| 180k, terbaik di PR-AUC test SVM | 0,6884 | 80,65% | 75,76% | 25 dari 33 | 8 | 6 |
| 263.726 latih | 0,6884 | 83,33% | 75,76% | 25 dari 33 | 8 | 5 |

**Notebook 08.** Grid mencoba 100/300 pohon, kedalaman 5/None, `max_features` sqrt/0,6/1,0, `min_samples_leaf` 1/2/4, dan bobot fraud 1×/5×. Kombinasi itu menghasilkan **72 pengaturan per set fitur**. Kandidat terbaik tiap set fitur dipilih lewat rata-rata PR-AUC validasi dan baru dinilai pada test historis.

| RF 180k berdasarkan set fitur | Pohon | Min. sampel per daun | Bobot fraud | PR-AUC CV | PR-AUC test | Precision | Fraud ditemukan | Fraud terlewat | Alarm keliru |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **30 fitur** | **100** | **1** | **5×** | **0,8595** | **0,7905** | **92,86%** | **26 dari 33** | **7** | **2** |
| 9 fitur | 100 | 2 | 5× | 0,8423 | 0,7454 | 83,87% | 26 dari 33 | 7 | 5 |
| 10 fitur | 300 | 1 | 5× | 0,8402 | 0,7364 | 86,67% | 26 dari 33 | 7 | 4 |

Ketiga kandidat RF di tabel memakai `max_depth=None`, `max_features="sqrt"`, dan mencapai recall **78,79%**. Set 30 fitur menghasilkan paling sedikit alarm keliru di grid. Pada test historis, RF 180k Notebook 05 juga menemukan 26 fraud dan menghasilkan **1 alarm keliru**, dengan PR-AUC **0,8045**. Target eksperimen PR-AUC **0,90** belum tercapai pada test tersebut.

## Notebook 12 dan hasil model pilihan

### Test historis yang sama

| Model | PR-AUC | AP | ROC-AUC | Precision | Recall | F1 | Fraud ditemukan | Fraud terlewat | Alarm keliru |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RF Notebook 04 · 80k latih asli | 0,7872 | 0,7818 | 0,8915 | 95,83% | 69,70% | 0,8070 | 23 dari 33 | 10 | 1 |
| **RF Notebook 05 · 180k latih diperkaya** | **0,8045** | **0,7998** | **0,9063** | **96,30%** | **78,79%** | **0,8667** | **26 dari 33** | **7** | **1** |

Kedua model menilai 20.000 transaksi, termasuk 19.967 normal. Notebook 04 menghasilkan 24 alarm dan Notebook 05 menghasilkan 27 alarm. Ketiga alarm tambahan itu menandai fraud.

### Uji setelah baris latih masing-masing dikeluarkan

| Model dan kelompok uji | Transaksi | PR-AUC | Precision | Recall | Fraud ditemukan | Fraud terlewat | Alarm keliru |
|---|---:|---:|---:|---:|---:|---:|---:|
| RF 04 · seluruh data di luar latih 04 | 203.726 | 0,8235 | 94,07% | 74,93% | 254 dari 339 | 85 | 16 |
| RF 04 · di luar sampel 100k, tanpa test lama | 183.726 | 0,8275 | 93,90% | 75,49% | 231 dari 306 | 75 | 15 |
| RF 05 · seluruh data di luar latih 05 | 103.726 | 0,7645 | 76,47% | 78,79% | 26 dari 33 | 7 | 8 |
| RF 05 · seluruh dataset bersih, termasuk latih | 283.726 | 0,9845 | 98,31% | 98,52% | 466 dari 473 | 7 | 8 |

Sampel 100k Notebook 04 memiliki **167 fraud**, terbagi menjadi **134 latih** dan **33 test lama**. Ada **306 fraud** lagi di luar sampel. Karena model 05 memakai 306 fraud itu saat training, kedua model menghadapi jumlah fraud yang berbeda pada kelompok di luar latih masing-masing. Skor **0,9845** mencakup 180.000 transaksi yang pernah dilihat RF 05 dan melaporkan hasil prediksi seluruh dataset.

### Uji langsung pada transaksi yang sama

| Model | Transaksi | PR-AUC | Precision | Recall | Fraud ditemukan | Fraud terlewat | Alarm keliru |
|---|---:|---:|---:|---:|---:|---:|---:|
| RF Notebook 04 | 103.581 | 0,7376 | 79,31% | 69,70% | 23 dari 33 | 10 | 6 |
| **RF Notebook 05** | **103.581** | **0,7645** | **76,47%** | **78,79%** | **26 dari 33** | **7** | **8** |

Kedua model belum melihat 103.581 transaksi ini saat training. RF 05 menemukan **3 fraud tambahan** dengan biaya **2 alarm keliru tambahan**. Kami memilih RF 05 sebagai hasil eksperimen karena prioritasnya menangkap lebih banyak fraud dan PR-AUC-nya lebih tinggi pada data yang sama. Perbandingan ini masih mencakup test historis yang dipakai dalam pengembangan. Penilaian lanjutan memerlukan test baru yang belum pernah digunakan untuk memilih model.

## Menjalankan Notebook 12

1. Pasang dependensi dari [requirements.txt](requirements.txt). Model tersimpan memakai scikit-learn **1.9.1** dan joblib **1.6.0**.
2. Siapkan `creditcard_full_clean.csv` dan `creditcard_100000.csv` di root proyek. Jika perlu membuat ulang CSV, sumbernya adalah [Credit Card Fraud Detection di Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud). Cara membuat dataset bersih dan sampel 100k dengan seed 42 ada pada bagian persiapan [Notebook 12](12_rf_180k_terbaik_nb05_prediksi_full.ipynb).
3. Buka Notebook 12 dan **Run All** dengan `LATIH_ULANG = False`. Notebook memuat [model RF 05](model_rf_180k_terbaik.joblib) dan [paket model 04](hasil_04_100k/model_dan_scaler.joblib), lalu membuat tabel evaluasi dan CSV prediksi lokal. Hasil yang sudah tersimpan di notebook bisa dibaca langsung.
