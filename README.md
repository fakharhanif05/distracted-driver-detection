# Deteksi Perilaku Pengemudi Terdistraksi

Aplikasi web untuk mengenali 10 perilaku pengemudi dari satu foto kamera dasbor, misalnya mengetik di HP, menelepon, atau minum. Modelnya MobileNetV2, EfficientNetB0, dan gabungan keduanya (ensemble).

![Python](https://img.shields.io/badge/Python-3.11--3.12-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-Web-000000?logo=flask&logoColor=white)
![PDM](https://img.shields.io/badge/PDM-package%20manager-AC75D7)

**Live demo:** https://fakharhanif05.github.io/distracted-driver-detection/

Dibuat oleh Fakhar Hanif.

## Daftar Isi
1. [Deskripsi Proyek](#1-deskripsi-proyek)
2. [Live Demo](#2-live-demo)
3. [Fitur Web](#3-fitur-web)
4. [Instalasi](#4-instalasi)
5. [Dataset](#5-dataset)
6. [Model](#6-model)
7. [Hasil dan Analisis](#7-hasil-dan-analisis)
8. [Struktur Folder](#8-struktur-folder)
9. [Referensi](#9-referensi)

## 1. Deskripsi Proyek

### Latar belakang
WHO mencatat sekitar 1,19 juta orang meninggal akibat kecelakaan lalu lintas setiap tahun [1]. Di Indonesia, Korlantas Polri mencatat sekitar 150 ribu kecelakaan sepanjang 2024 dengan 26.839 korban meninggal [2][3].

Salah satu penyebabnya adalah pengemudi yang tidak fokus, misalnya karena bermain HP, minum, atau menoleh ke penumpang. Menurut WHO, risiko kecelakaan pengemudi yang memakai HP sekitar 4 kali lebih tinggi [4]. Di Amerika Serikat, 3.275 orang meninggal pada 2023 dalam kecelakaan yang melibatkan pengemudi terdistraksi [5].

Mengawasi hal ini lewat rekaman kamera kabin butuh waktu lama kalau ditonton satu per satu. Proyek ini mencoba mengenali perilakunya dari foto, supaya pengelola armada bus, travel, atau truk cukup memeriksa rekaman yang mencurigakan.

### Tujuan
1. Mengklasifikasikan 10 perilaku pengemudi dari foto.
2. Membandingkan MobileNetV2, EfficientNetB0, dan ensemble dari akurasi, F1-score, ukuran, dan kecepatannya.
3. Menampilkan bagian foto yang memengaruhi tebakan model dengan Grad-CAM [9].
4. Membuat web supaya modelnya bisa dicoba siapa saja.

## 2. Live Demo
Web ini bisa langsung dicoba di [fakharhanif05.github.io/distracted-driver-detection](https://fakharhanif05.github.io/distracted-driver-detection/), tanpa instalasi. Pakai foto pengemudi yang diambil dari sisi penumpang, karena model dilatih dengan foto dari sudut itu.

Kedua model dijalankan di browser dengan [TensorFlow.js](https://www.tensorflow.org/js), jadi foto tidak dikirim ke server. Saat pertama dibuka, browser mengunduh kedua model sebesar 13 MB.

## 3. Fitur Web
Halaman Deteksi:
- Pilih foto dengan klik, seret, atau Ctrl+V, lalu pilih modelnya: MobileNetV2, EfficientNetB0, atau ensemble.
- Hasil tampil sebagai rambu lalu lintas: merah untuk bahaya, kuning untuk waspada, biru untuk aman.
- Grad-CAM tiap model yang bisa dibandingkan dengan foto aslinya, dan tabel probabilitas 10 perilaku.
- Peringatan kalau kedua model tidak sepakat atau keyakinannya di bawah 50%.
- Mode mobil setir kanan: foto dibalik dulu, lalu label tangan kiri dan kanan ditukar.

Halaman Analisis berisi perbandingan model, confusion matrix yang tiap kotaknya bisa ditunjuk, hasil tuning, dan analisis kesalahan. Angkanya dibaca dari `models/metrics.json` dan `models/error_analysis.json`.

## 4. Instalasi

### Menjalankan web di komputer sendiri
Butuh Python 3.11 atau 3.12 dan [PDM](https://pdm-project.org). Model hasil training sudah ada di folder `models/`.

```bash
git clone https://github.com/fakharhanif05/distracted-driver-detection.git
cd distracted-driver-detection
pip install pdm
pdm install
pdm run web
```

Di Windows, simpan proyek di folder yang alamatnya pendek, misalnya `C:\proyek`. Nama file di dalam TensorFlow panjang, jadi `pdm install` gagal kalau alamat folder proyek lebih dari 71 karakter.

Setelah itu buka `http://localhost:5000`. Fiturnya sama dengan live demo, tapi modelnya dijalankan oleh Python (Flask dan TensorFlow), bukan oleh browser.

### Mengulang training di Kaggle
1. Buka [halaman kompetisi](https://www.kaggle.com/competitions/state-farm-distracted-driver-detection), klik Join Competition, dan setujui aturannya.
2. Buat notebook dari tab Code, lalu import `notebooks/02_training_kaggle_v2.ipynb`.
3. Pilih GPU T4 x2 dan nyalakan Internet (keduanya butuh akun yang nomor HP-nya sudah diverifikasi).
4. Jalankan semua sel. Prosesnya sekitar 2 jam.
5. Simpan `mobilenetv2.keras`, `efficientnetb0.keras`, dan `metrics.json` ke `models/`, dan isi folder `figures/` ke `reports/figures/`.

Untuk error analysis, import `notebooks/03_error_analysis.ipynb` dan tambahkan output notebook training lewat Add Input. GPU tidak diperlukan. Simpan `error_analysis.json` ke `models/`.

### Memperbarui live demo
Live demo disajikan GitHub Pages dari folder `docs/`. Isinya dibuat dari `app/` dan `models/`, jadi kalau salah satunya berubah, buat ulang sebelum push:

```bash
pdm run docs
```

Bobot model di `docs/` disimpan 16-bit supaya ukuran unduhannya setengah. Karena itu persentase di live demo bisa sedikit berbeda dari web yang dijalankan di komputer sendiri. Pada 10 foto yang dicoba, selisihnya paling besar 0,07 poin, atau 0,71 poin kalau pilihan Mobil setir kanan dicentang.

## 5. Dataset

Dataset yang dipakai adalah [State Farm Distracted Driver Detection](https://www.kaggle.com/competitions/state-farm-distracted-driver-detection/data) dari Kaggle [6]. Isinya 22.424 foto berlabel dari 26 pengemudi, berukuran 640×480 piksel. Sebelum masuk ke model, foto diubah ke 224×224.

| Kode | Perilaku | Jumlah gambar | Tingkat risiko* |
|---|---|---|---|
| c0 | Mengemudi dengan aman | 2.489 | Aman |
| c1 | Mengetik di HP (tangan kanan) | 2.267 | Bahaya |
| c2 | Menelepon (tangan kanan) | 2.317 | Bahaya |
| c3 | Mengetik di HP (tangan kiri) | 2.346 | Bahaya |
| c4 | Menelepon (tangan kiri) | 2.326 | Bahaya |
| c5 | Mengoperasikan radio/audio | 2.312 | Waspada |
| c6 | Minum | 2.325 | Waspada |
| c7 | Meraih barang di belakang | 2.002 | Bahaya |
| c8 | Merapikan rambut / berdandan | 1.911 | Waspada |
| c9 | Mengobrol dengan penumpang | 2.129 | Waspada |
| | **Total** | **22.424** | |

\*Tingkat risiko dibuat khusus untuk aplikasi ini dan tidak ada di dataset aslinya.

Jumlah foto tiap kelas hampir seimbang (1.911 sampai 2.489), jadi tidak perlu *class weight* atau *oversampling*. Augmentasi dilakukan secara acak saat training dan tidak menambah jumlah foto per epoch.

### Pembagian data
| Bagian | Pengemudi | Foto | Dipakai untuk |
|---|---|---|---|
| Train | 18 | 15.538 | Melatih model |
| Validasi | 4 | 3.361 | Memilih pengaturan dan jumlah epoch, lalu ikut melatih model akhir |
| Uji | 4 | 3.525 | Mengukur hasil akhir |

Data dibagi berdasarkan pengemudi. Foto di dataset ini diambil dari video, jadi foto orang yang sama hampir kembar. Kalau dibagi acak, orang yang sama muncul di data latih dan data uji, lalu akurasinya terlihat tinggi karena model hafal orangnya. Pada percobaan singkat di notebook, akurasi validasi dengan pembagian acak 95,4%, sedangkan dengan pembagian per pengemudi 56,7%.

Dataset tidak disertakan di repository ini karena aturan kompetisi melarangnya. Foto dataset di output notebook juga dihapus.

## 6. Model

Kedua model memakai *transfer learning* dari ImageNet dengan susunan yang sama:

```
Input 224×224×3 (piksel 0-255)
  -> normalisasi
  -> MobileNetV2 atau EfficientNetB0
  -> GlobalAveragePooling2D
  -> Dropout (0.3 di MobileNetV2, 0.5 di EfficientNetB0)
  -> Dense(10, softmax)
```

- MobileNetV2 [7] (2,27 juta parameter) memakai *depthwise separable convolution* dan *inverted residual*, sehingga ringan dijalankan di CPU.
- EfficientNetB0 [8] (4,06 juta parameter) adalah model dasar dari keluarga EfficientNet. Bloknya mirip MobileNetV2 (*inverted residual*), ditambah *squeeze-and-excitation* untuk memberi bobot pada tiap channel.
- Ensemble merata-rata probabilitas kedua model dengan bobot 50:50. Bobotnya tidak di-tuning karena data validasi hanya berisi 4 pengemudi.

### Training
Tiap model dilatih dengan dua pengaturan, lalu pengaturan dengan F1 validasi tertinggi dilatih ulang memakai data train + validasi (22 pengemudi).

| | Sedang | Kuat |
|---|---|---|
| Augmentasi | Rotasi, zoom, translasi, kontras, kecerahan | Sama tapi lebih besar, ditambah saturasi, grayscale, dan *random erasing* |
| Gabung dua foto dari kelas yang sama | Tidak | 50% foto |
| Dropout | 0,3 | 0,5 |
| Label smoothing | 0,05 | 0,10 |
| Weight decay | 0,01 | 0,05 |

Setiap training punya dua tahap. Tahap pertama melatih lapisan klasifikasi saja selama 3 epoch (AdamW, learning rate 1e-3). Tahap kedua melatih seluruh backbone kecuali BatchNormalization, maksimal 15 epoch (AdamW, learning rate 1e-4 dengan *warmup* dan *cosine decay*). Batch size-nya 32, dan saat tuning training berhenti kalau `val_loss` tidak membaik selama 5 epoch.

Augmentasi tidak memakai *horizontal flip* karena foto yang dibalik mengubah tangan kanan menjadi tangan kiri, padahal keduanya kelas yang berbeda.

## 7. Hasil dan Analisis

Hasil pada data uji (4 pengemudi yang fotonya tidak dipakai saat training):

| Model | Akurasi | Precision | Recall | F1-score | Ukuran file | Waktu per foto (CPU) |
|---|---|---|---|---|---|---|
| MobileNetV2 | 90,1% | 90,6% | 89,7% | 89,5% | 9,7 MB | 191 ms |
| EfficientNetB0 | 85,8% | 87,4% | 85,0% | 84,3% | 17,1 MB | 324 ms |
| Ensemble | **91,5%** | **91,5%** | **91,0%** | **90,6%** | 26,8 MB | 515 ms |

Precision, recall, dan F1 adalah rata-rata dari 10 kelas (*macro average*). Waktu diukur di CPU Kaggle, tanpa Grad-CAM. Waktu ensemble adalah jumlah waktu kedua model.

Ensemble paling akurat, jadi dipakai sebagai pilihan awal di web. Selisihnya dengan MobileNetV2 hanya 1,4 poin, sedangkan waktunya 2,7 kali lebih lama. Untuk perangkat kecil di dalam mobil, MobileNetV2 lebih cocok.

EfficientNetB0 kalah dari MobileNetV2 walaupun parameternya lebih banyak. Selisih terbesarnya ada di pengemudi p050 (kode pengemudi di dataset): 70,5% dibanding 87,5%.

Kedua model sepakat di 86,9% foto uji, dan akurasi ensemble di situ 94,5%. Saat tebakan keduanya berbeda, akurasinya turun ke 72,1%. Karena itu web memberi peringatan kalau kedua model tidak sepakat.

### Hasil ensemble tiap perilaku
| Perilaku | Foto uji | Precision | Recall | F1-score |
|---|---|---|---|---|
| Mengemudi dengan aman | 410 | 81,7% | 88,0% | 84,7% |
| Mengetik di HP (tangan kanan) | 329 | 99,4% | 97,9% | 98,6% |
| Menelepon (tangan kanan) | 353 | 95,4% | 99,7% | 97,5% |
| Mengetik di HP (tangan kiri) | 387 | 92,7% | 98,4% | 95,5% |
| Menelepon (tangan kiri) | 382 | 97,1% | 95,0% | 96,0% |
| Mengoperasikan radio/audio | 376 | 99,5% | 98,1% | 98,8% |
| Minum | 375 | 99,7% | 85,9% | 92,3% |
| Meraih barang di belakang | 332 | 97,9% | 99,4% | 98,7% |
| Merapikan rambut / berdandan | 285 | 71,9% | 98,6% | 83,1% |
| Mengobrol dengan penumpang | 296 | 79,8% | 49,3% | 61,0% |

![Confusion matrix ketiga model](reports/figures/confusion_matrix.png)

### Tuning
Hasil di data validasi:

| Model | Pengaturan | Akurasi | F1-score | Epoch terbaik | Dipakai |
|---|---|---|---|---|---|
| MobileNetV2 | Sedang | 93,9% | 93,3% | 11 | Ya |
| MobileNetV2 | Kuat | 93,7% | 92,9% | 12 | Tidak |
| EfficientNetB0 | Sedang | 89,6% | 88,3% | 9 | Tidak |
| EfficientNetB0 | Kuat | 90,5% | 89,4% | 7 | Ya |

Epoch terbaik dipilih dari `val_loss` terendah dan sudah termasuk 3 epoch tahap pertama.

![Kurva akurasi dan loss](reports/figures/kurva_training.png)

Setelah tuning, jarak akurasi training dan validasi 6,0 poin di MobileNetV2 dan 8,7 poin di EfficientNetB0. Model masih sedikit overfitting.

### Perbandingan dengan versi 1
Model yang dipakai sekarang adalah hasil training kedua (versi 2). Pada training pertama (versi 1), akurasi training sekitar 96% tapi validasinya hanya 62% (MobileNetV2) dan 76% (EfficientNetB0). Versi 2 memakai cara fine-tuning yang berbeda, augmentasi dan regularisasi yang lebih kuat, tuning, dan latih ulang dengan 22 pengemudi. Data ujinya sama.

| Model | Akurasi versi 1 | Akurasi versi 2 | F1 versi 1 | F1 versi 2 |
|---|---|---|---|---|
| MobileNetV2 | 64,9% | 90,1% | 64,0% | 89,5% |
| EfficientNetB0 | 63,4% | 85,8% | 63,7% | 84,3% |
| Ensemble | 68,9% | 91,5% | 68,5% | 90,6% |

Semua perubahan itu dilakukan sekaligus, jadi pengaruh tiap perubahan belum diketahui.

### Error analysis
Notebook `03_error_analysis.ipynb` memeriksa 298 foto uji yang salah ditebak ensemble. Lima pasangan ini mencakup 219 di antaranya:

| Perilaku asli | Ditebak | Foto | Dugaan sebab |
|---|---|---|---|
| Mengobrol dengan penumpang | Berdandan | 71 | 70 foto dari pengemudi p050. Pada contohnya, Grad-CAM menyorot jendela dan spion. |
| Mengobrol dengan penumpang | Mengemudi dengan aman | 70 | Kedua tangan tetap di setir, bedanya hanya arah kepala. 51 foto dari p002. |
| Mengemudi dengan aman | Mengobrol dengan penumpang | 34 | 33 foto dari p026. Di beberapa foto ia tersenyum atau menoleh sedikit. |
| Minum | Mengetik di HP (tangan kiri) | 23 | Semua dari p050. Gelasnya di depan dada, mirip posisi memegang HP. |
| Minum | Berdandan | 21 | Tangan sama-sama di dekat wajah. 15 foto dari p002. |

![Tingkat kesalahan tiap pengemudi dan perilaku](reports/figures/kesalahan_per_pengemudi.png)

Kesalahannya terkumpul di orang tertentu. Mengobrol dengan penumpang salah di semua foto p002 dan p050, tapi benar di 79% foto p026 dan 90% foto p075. Menambah pengemudi di data latih kemungkinan lebih membantu daripada mengganti model. Untuk pasangan yang bedanya kecil, gambar yang lebih besar atau potongan khusus area wajah dan tangan juga bisa dicoba.

Foto bahaya yang ditebak aman ada 2 (0,1%), dan foto aman yang ditebak bahaya ada 10 (2,4%).

Peringatan "model ragu" muncul di 15,0% foto uji dan menangkap 50,3% dari semua kesalahan. Akurasi foto tanpa peringatan 95,1%, dan dengan peringatan 71,6%.

| Keyakinan model | Foto uji | Salah | Akurasi |
|---|---|---|---|
| Rendah (di bawah 60%) | 646 | 184 | 71,5% |
| Sedang (60% sampai 80%) | 602 | 83 | 86,2% |
| Tinggi (80% ke atas) | 2.277 | 31 | 98,6% |

Beberapa label di dataset juga meragukan. Contohnya, ada foto berlabel menelepon yang HP-nya dipegang di depan badan, dan foto berlabel mengoperasikan radio yang kedua tangannya di setir.

### Keterbatasan
- Semua foto berasal dari mobil setir kiri dengan kamera di dasbor sisi penumpang. Foto dari sudut lain kemungkinan besar salah ditebak.
- Data uji hanya 4 orang dan hasilnya berbeda jauh antar orang (MobileNetV2: 80,8% sampai 96,2%).
- Versi 2 dibuat setelah hasil uji versi 1 diketahui, dan data ujinya sama, jadi angkanya mungkin sedikit terlalu bagus.
- Mode setir kanan di web belum diuji dengan foto mobil setir kanan sungguhan.

Langkah berikutnya adalah menambah foto pengemudi di mobil setir kanan, terutama dari Indonesia, lalu mencoba deteksi dari video.

## 8. Struktur Folder
```
app/                web untuk dijalankan di komputer sendiri (Flask)
  app.py            routing halaman dan API
  inference.py      prediksi, ensemble, Grad-CAM
  analisis.py       isi halaman Analisis
  labels.py         nama kelas, tingkat risiko, saran
  templates/        HTML
  static/           CSS, JavaScript, font, ikon tab, dan TensorFlow.js untuk live demo
docs/               live demo, dibuat oleh scripts/buat_docs.py
models/             model hasil training dan metriknya (v1/ = versi 1)
notebooks/          training versi 1, training versi 2, error analysis
reports/            grafik hasil training (v1/ = versi 1)
scripts/            membuat isi docs/ dari app/ dan models/
pyproject.toml      daftar library dan perintah pdm
```

## 9. Referensi
1. World Health Organization (2023). [*Global status report on road safety 2023*](https://www.who.int/publications/i/item/9789240086517).
2. CNN Indonesia (15 Desember 2024). [Kakorlantas: Setiap 1 Jam Ada Korban Meninggal Kecelakaan di Jalan](https://www.cnnindonesia.com/nasional/20241215210849-12-1177642/kakorlantas-setiap-1-jam-ada-korban-meninggal-kecelakaan-di-jalan).
3. JawaPos. [Kakorlantas sebut angka kecelakaan lalu lintas pada 2025 menurun](https://www.jawapos.com/nasional/2512300277/kakorlantas-sebut-angka-kecelakaan-lalu-lintas-pada-2025-menurun-segini-penurunannya) (memuat data korban meninggal 2024).
4. World Health Organization (2011). [*Mobile phone use: a growing problem of driver distraction*](https://www.who.int/publications/i/item/mobile-phone-use-a-growing-problem-of-driver-distraction).
5. NHTSA (2025). [*Distracted Driving in 2023*](https://crashstats.nhtsa.dot.gov/Api/Public/ViewPublication/813703), Research Note DOT HS 813 703.
6. State Farm (2016). [*State Farm Distracted Driver Detection*](https://www.kaggle.com/competitions/state-farm-distracted-driver-detection), Kaggle.
7. Sandler, M., dkk. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks*. CVPR.
8. Tan, M., & Le, Q. V. (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*. ICML.
9. Selvaraju, R. R., dkk. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*. ICCV.
