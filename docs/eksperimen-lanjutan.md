# Perbandingan RF dan SVM setelah laporan utama

**Acuan proyek adalah Random Forest Notebook 04 di branch main.** Acuan tersebut memakai 80.000 transaksi latih dengan 134 fraud. **Hasil test historis tertinggi pada eksperimen lanjutan adalah Random Forest 180.000 transaksi dari Notebook 05**, memakai 30 fitur dan bobot asli. **Pemenang validasi grid RF 180k** adalah model berbobot fraud 5x di Notebook 08. Dua sebutan ini memakai kriteria yang berbeda.

| Pertanyaan | Jawaban berdasarkan hasil yang tersedia |
|---|---|
| Seberapa bagus hasil awal dari main? | PR-AUC test 0,7872, precision 95,83%, recall 69,70%, 23 fraud ditemukan, 10 terlewat, dan 1 alarm keliru. |
| Model mana yang punya hasil test historis terbaik? | RF 180k dari Notebook 05 dengan 30 fitur. PR-AUC 0,8045, precision 96,30%, recall 78,79%, 26 fraud ditemukan, 7 terlewat, dan 1 alarm keliru. |
| Model mana yang menang pada grid RF 180k? | RF 30 fitur dengan bobot 5x, PR-AUC CV 0,8595. Pada test PR-AUC-nya 0,7905, dengan 26 fraud ditemukan dan 2 alarm keliru. |
| Apakah target PR-AUC 0,90 tercapai? | Belum pada hasil test yang dibandingkan di sini. |

## Dasar pembagian data dan metrik

- Data bersih berisi 283.726 transaksi dan 473 fraud. Sampel 100k dari proyek digunakan untuk mempertahankan pembagian lama. **Holdout selalu berisi 20.000 transaksi yang sama, 19.967 normal dan 33 fraud.**
- **80k asli** terdiri dari 79.866 transaksi normal dan 134 fraud. **80k diperkaya** mengganti 306 normal latih dengan 306 fraud unik dari luar sampel 100k. Train akhir punya **79.560 normal dan 440 fraud**.
- **180k** berarti 180.000 train dan 20.000 test. Train berisi 179.560 normal dan 440 fraud. **Dataset penuh** berarti 263.726 train dan 20.000 test, dengan 263.286 normal dan 440 fraud di train. Pada perbandingan ketiga ukuran itu, tambahan baris berupa transaksi normal.
- Selama 5-fold CV, validasi bergantian pada bagian asli dan tidak menerima tambahan fraud. Pemilihan fitur dan scaling untuk SVM dihitung dari bagian latih tiap fold. Test dikeluarkan dari semua ukuran train. RF memakai fitur tanpa scaling.

| Metrik | Cara membaca |
|---|---|
| Precision | Dari semua alarm fraud, berapa yang benar. Rumusnya TP / (TP + FP). |
| Recall | Dari semua fraud asli, berapa yang ditemukan. Rumusnya TP / (TP + FN). |
| F1 | Rata-rata harmonik precision dan recall. |
| PR-AUC | Luas kurva precision–recall melalui berbagai ambang. Di sini dihitung dengan aturan trapesium. |
| AP | Average Precision, ringkasan precision berbobot kenaikan recall. |
| ROC-AUC | Luas kurva recall terhadap false positive rate, yaitu FP / jumlah normal. |
| TP, FP, FN, TN | Fraud ditemukan, alarm keliru, fraud terlewat, dan normal dikenali benar. |

Precision, recall, F1, dan hitungan alarm pada tabel memakai ambang keputusan masing-masing eksperimen: skor **> 0,50** untuk RF dan decision score **> 0** untuk model SVM. PR-AUC, AP, dan ROC-AUC memakai skor sebelum pembentukan label 0/1. Pada test yang hanya memiliki 33 fraud, satu kasus mengubah recall sekitar **3,03 poin persentase**.

Acuan paling sederhana pada main memprediksi semua transaksi sebagai normal. Ia melewatkan **33 fraud** dengan **0 alarm keliru**. AP acuannya **0,00165**, sama dengan prevalensi fraud. PR-AUC trapesiumnya **0,500825** muncul dari interpolasi titik ujung kurva konstan; gunakan AP/prevalensi saat menjelaskan acuan acak untuk PR.

## Apa yang ditambahkan dibanding branch main

| Notebook | Apa yang dijalankan | Temuan dan keterbatasan |
|---|---|---|
| [04](../04_proyek_akhir_100000_svm_random_forest.ipynb) — acuan di main | SVM linear mencoba C 0,01/0,1/1. RF mencoba 100/300 pohon dan depth 5/None. Alur membandingkan distribusi asli dengan dua rasio undersampling pada konfigurasi awal. | RF 30 fitur terpilih dengan 100 pohon, depth None, dan PR-AUC CV 0,8344. Hasil ini menjadi titik awal proyek. |
| [05](../05_eksperimen_fitur_dan_pr_auc_100k.ipynb) | Uji 10 vs 30 fitur pada setelan RF yang sama. Coba bobot fraud, Extra Trees, histogram gradient boosting, dan ambang alarm. Bandingkan 80k asli dengan 80k diperkaya, lalu 80k/180k/penuh dengan RF 30 fitur berbobot asli. | 30 fitur lebih tinggi pada uji CV RF dasar, 0,8344 vs 0,8127. Bobot 5x di train 80k asli menemukan tiga fraud tambahan dengan alarm keliru tetap satu, tetapi PR-AUC test sedikit turun. Uji ukuran menghasilkan PR-AUC test 0,7801 / 0,8045 / 0,7992 (80k/180k/penuh). |
| [06](../06_grid_rf_ukuran_data_dan_fitur.ipynb) — RF 100k | Grid per ukuran memakai 9/10/30 fitur pada 80.000 train diperkaya. | Kode tersedia. Belum ada hasil test grid final di snapshot ini. Acuan 100k di tabel tetap hasil Notebook 04/05 yang selesai. |
| [07](../07_grid_svm_ukuran_data_dan_fitur.ipynb) — SVM | LinearSVC untuk 3 ukuran train dan 3 set fitur. Uji 5 nilai C dan 3 opsi bobot; **135 konfigurasi × 5 fold = 675 skor**. | Pemenang CV adalah 80k dengan 30 fitur, C=0,1 dan bobot 5x (0,7670). Pada test menghasilkan 13 alarm keliru. SVM penuh dengan 30 fitur menemukan jumlah fraud yang sama dengan 5 alarm keliru. |
| [08](../08_grid_rf_200k.ipynb) — RF 200k | Train 180k. Grid 72 setelan untuk tiap set 9/10/30 fitur, sehingga **216 konfigurasi × 5 fold = 1.080 skor**. | 30 fitur, 100 pohon, depth None, sqrt, min_leaf=1, dan bobot 5x menang di CV (0,8595) serta memberi hasil test terbaik di antara tiga set fitur NB 08. |
| [09](../09_grid_rf_dataset_penuh.ipynb) — RF penuh | Rancangan grid RF yang sama pada 263.726 baris latih. | Checkpoint lokal terakhir yang diperiksa berisi 416/1.080 skor. Grid ini belum menghasilkan test final. Notebook 10 memeriksa satu konfigurasi dengan biaya komputasi yang lebih kecil. |
| [10](../10_rf_dataset_penuh_parameter_terbaik.ipynb) | Pindahkan konfigurasi pemenang CV dari NB 08 ke train penuh. Satu fit dan evaluasi, tanpa pencarian ulang. | PR-AUC test 0,7908, 26 fraud ditemukan, 7 terlewat, 2 alarm keliru. Tangkapan layar run asli melaporkan sekitar 1,3 menit. |
| [11](../11_rf_dataset_penuh_langkah_pr_auc.ipynb) | Ulangi pengaturan serta pembagian NB 10. Kode menyimpan model dengan joblib, mengecek skor sesudah reload, menurunkan ambang satu per satu, menghitung luas trapesium, dan menggambar PR/ROC. | Reproduksi untuk laporan mengulang **fit dan evaluasi**. Hasil cocok dengan NB 10 hingga empat desimal untuk PR-AUC, AP, precision, recall, dan F1; TP/FP/FN juga sama. File joblib dibuat saat pengguna menjalankan cell penyimpanan. |

Pada percobaan 9/10 fitur, kandidat berupa nilai absolut Pearson terbesar terhadap Class dari bagian latih yang bersangkutan. Set 30 memasukkan Time, Amount, dan V1–V28. Bobot 5x memberi contoh fraud lebih banyak pengaruh saat fit; pengayaan baris memasukkan contoh fraud tambahan. Kedua perubahan dilacak terpisah.

### Pengaturan tuning yang diuji

| Model | Nilai yang dicoba |
|---|---|
| RF NB 06/08/09 | 100 atau 300 pohon; max_depth 5 atau None; max_features sqrt, 0,6, atau 1,0; min_samples_leaf 1, 2, atau 4; bobot fraud 1x atau 5x. |
| SVM NB 07 | C 0,001 / 0,01 / 0,1 / 1 / 10; bobot asli, 5x, atau balanced. LinearSVC memakai L2, squared hinge, dual=False. |
| Persiapan SVM | RobustScaler untuk Amount jika terpilih, StandardScaler untuk fitur lainnya. |
| Model referensi NB 05 | RF 100 pohon, max_depth=None, max_features=sqrt, min_samples_leaf=1, bobot asli, seed 42. Ukuran 180k adalah hasil test historis tertinggi dari tiga ukuran. |

Dalam grid, pemenang tiap pasangan ukuran/fitur dipilih berdasarkan **rata-rata PR-AUC validasi**. AP validasi dipakai sebagai pemecah seri. Model pemenang dilatih ulang pada ukuran train akhir dan baru dinilai pada test. Bobot fraud 5x yang terpilih pada NB 08 menaikkan skor validasi dibanding konfigurasi lain dalam grid, tetapi hasil test NB 08 berada di bawah NB 05.

## Perbandingan test

| Eksperimen | PR-AUC test | AP | Precision | Recall | F1 | TP | FN | FP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Main NB 04 — RF 80k asli** | 0,7872 | 0,7818 | 95,83% | 69,70% | 0,8070 | 23 | 10 | 1 |
| Main NB 04 — SVM 80k asli | 0,6736 | 0,6763 | 80,00% | 72,73% | 0,7619 | 24 | 9 | 6 |
| NB 05 — RF 80k asli, bobot 5x | 0,7849 | 0,7808 | 96,30% | 78,79% | 0,8667 | 26 | 7 | 1 |
| NB 05 — RF 80k diperkaya, bobot 1x | 0,7801 | 0,7777 | 86,67% | 78,79% | 0,8254 | 26 | 7 | 4 |
| **NB 05 — RF 180k, 30 fitur, bobot 1x** | **0,8045** | **0,7998** | **96,30%** | **78,79%** | **0,8667** | **26** | **7** | **1** |
| NB 05 — RF dataset penuh, bobot 1x | 0,7992 | 0,7926 | 96,30% | 78,79% | 0,8667 | 26 | 7 | 1 |
| NB 07 — LinearSVC 80k, 30 fitur | 0,6883 | 0,6907 | 65,79% | 75,76% | 0,7042 | 25 | 8 | 13 |
| NB 07 — LinearSVC 180k, 30 fitur | 0,6884 | 0,6910 | 80,65% | 75,76% | 0,7812 | 25 | 8 | 6 |
| NB 07 — LinearSVC penuh, 30 fitur | 0,6884 | 0,6909 | 83,33% | 75,76% | 0,7937 | 25 | 8 | 5 |
| NB 08 — RF 180k, 30 fitur | 0,7905 | 0,7862 | 92,86% | 78,79% | 0,8525 | 26 | 7 | 2 |
| NB 08 — RF 180k, 9 fitur | 0,7454 | 0,7315 | 83,87% | 78,79% | 0,8125 | 26 | 7 | 5 |
| NB 08 — RF 180k, 10 fitur | 0,7364 | 0,7262 | 86,67% | 78,79% | 0,8254 | 26 | 7 | 4 |
| NB 10/11 — RF penuh, 30 fitur, bobot 5x | 0,7908 | 0,7859 | 92,86% | 78,79% | 0,8525 | 26 | 7 | 2 |

[CSV ringkasan test dan asal setiap angka](../hasil_eksperimen_lanjutan/ringkasan_test.csv) · [Grid SVM NB 07](../hasil_eksperimen_lanjutan/svm_nb07_cv.csv) · [Sembilan hasil test SVM](../hasil_eksperimen_lanjutan/svm_nb07_test.csv) · [Grid RF NB 08](../hasil_eksperimen_lanjutan/rf_nb08_cv.csv) · [Tiga hasil test RF 180k](../hasil_eksperimen_lanjutan/rf_nb08_test.csv).

![PR-AUC dan jumlah transaksi salah klasifikasi untuk model terpilih](figures/perbandingan-hasil-test.png)

**Cara membaca hasilnya**

- **Tambahan transaksi normal membantu hingga ukuran 180k pada uji tetap NB 05.** Dari 80k diperkaya ke 180k, FP turun **4 ke 1** dan FN tetap **7**. Menambah seluruh normal yang tersisa mempertahankan jumlah kesalahan itu, tetapi PR-AUC turun sedikit dari 0,8045 ke 0,7992.
- **Di NB 08, 30 fitur menyaring alarm lebih baik daripada 9 atau 10.** Ketiganya menemukan 26 fraud. Jumlah FP masing-masing 2, 5, dan 4. Perbandingan ini berlaku untuk kandidat terpilih dari grid dan split ini.
- **Bobot 5x masih punya kompromi.** NB 10/11 dan NB 08 menggunakan setelan yang sama dan jumlah fraud latih yang sama. Train penuh menambahkan 83.726 normal. PR-AUC test berubah sekitar 0,0003, dengan FN 7 dan FP 2 pada kedua ukuran.
- **Di antara hasil SVM**, train 180k dan penuh punya PR-AUC test yang sama hingga empat desimal. SVM penuh lebih hemat satu alarm keliru pada recall yang sama. Keduanya tetap di bawah RF 180k NB 05 pada PR-AUC, recall, dan jumlah FP.

## Kurva PR dan ROC

![Kurva precision–recall dan ROC pada test yang sama untuk acuan dan dua kandidat RF](figures/kurva-pr-dan-roc.png)

| RF pada grafik | PR-AUC | ROC-AUC |
|---|---:|---:|
| Main NB 04 | 0,7872 | 0,8915 |
| NB 05 — RF 180k, bobot asli | 0,8045 | 0,9063 |
| NB 11 — RF penuh, bobot 5x | 0,7908 | 0,9056 |

Kurva memakai skor test dari artefak RF di main dan dari dua fit reproduksi dengan konfigurasi yang sudah ditetapkan. Nilai ROC-AUC dihitung ulang dari skor tersebut. [Titik agregat kurva](../hasil_eksperimen_lanjutan/titik_kurva_pr_roc.csv).

Di Notebook 11, skor transaksi diurutkan. Setiap skor unik menjadi satu ambang. Setelah itu, precision dan recall dihitung pada setiap ambang, luas trapesium dijumlahkan, dan hasilnya dicek ke scikit-learn. ROC memakai **FP dibagi 19.967 normal** pada sumbu mendatar. Karena normal jauh lebih banyak daripada fraud, ROC dan PR dapat memberi gambaran yang berbeda. Sesuai tujuan mendeteksi kelas langka dan beban analis, **PR-AUC, FP, dan FN dibaca bersama**.

## Reproduksi eksperimen

1. Siapkan Python dan dependensi dari [requirements.txt](../requirements.txt).
2. Ambil sumber [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud). Letakkan CSV sumber di `../archive/creditcard.csv` atau tunjukkan path sumber saat menjalankan script.
3. Dari root repo, jalankan `python scripts/siapkan_data_lanjutan.py --source ../archive/creditcard.csv`. Script membuat `creditcard_100000.csv` dan `creditcard_full_clean.csv`. Notebook 05 dan 07 juga mengambil sumber mentah di `../archive/creditcard.csv` saat dijalankan dengan pengaturan lokal.
4. Buka Notebook 10 atau 11 untuk percobaan satu fit cepat. Notebook 07 dan 08 digunakan untuk mengulang tuning lengkap. Hasil CSV di laporan sudah dapat dibaca tanpa mengulang grid.
5. Di Google Colab, aktifkan blok komentar Drive untuk notebook RF yang menyediakannya. Gunakan folder `MyDrive/ProjekDS`. Notebook 05 dan 07 memakai path relatif sehingga folder kerja dan lokasi sumber perlu disesuaikan.

## Kesimpulan

Acuan proyek tetap **RF Notebook 04 dari main**. Dibanding acuan itu, **RF 180k, 30 fitur, bobot asli dari Notebook 05** menaikkan PR-AUC test dari **0,7872 ke 0,8045** dan recall dari **69,70% ke 78,79%**. Model menemukan **26 dari 33 fraud**, melewatkan **7**, dan menghasilkan **1 alarm keliru**, sehingga precision-nya **96,30%**. Ini kandidat yang paling kuat secara deskriptif pada test historis yang tersedia.

Untuk keputusan model formal, NB 08 tetap menjadi bukti **pemilihan berdasarkan validasi**: konfigurasi 30 fitur berbobot 5x menang di grid 180k. NB 10/11 menunjukkan bahwa memindahkan konfigurasi ini ke seluruh data latih memberi perubahan kecil pada test. **PR-AUC 0,90 belum tercapai.**

Test yang sama telah digunakan dalam beberapa eksperimen, dan 33 kasus fraud berasal dari dataset historis yang hanya mencakup dua hari. Pemilihan akhir dan evaluasi untuk transaksi baru sebaiknya memakai holdout baru atau split berbasis waktu. Ambang operasional perlu dipilih lewat validasi dengan mempertimbangkan beban pemeriksaan dan biaya fraud terlewat.
