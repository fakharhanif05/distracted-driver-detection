# Sistem Deteksi Perilaku Pengemudi Terdistraksi

**Klasifikasi 10 perilaku pengemudi dari citra kamera dasbor berbasis web, menggunakan MobileNetV2, EfficientNetB0, ensemble, dan Grad-CAM**

![Python](https://img.shields.io/badge/Python-3.10--3.12-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-Web-000000?logo=flask&logoColor=white)
![PDM](https://img.shields.io/badge/PDM-package%20manager-AC75D7)

| | |
|---|---|
| Nama | Fakhar Hanif |
| NIM | 202310370311127 |
| Kelas | A |
| Live demo | Menyusul setelah deploy ke Hugging Face Spaces |

---

## Daftar Isi
1. [Deskripsi Proyek](#1-deskripsi-proyek)
2. [Dataset](#2-dataset)
3. [Deskripsi Model](#3-deskripsi-model)
4. [Hasil dan Analisis](#4-hasil-dan-analisis)
5. [Fitur Web](#5-fitur-web)
6. [Langkah Instalasi](#6-langkah-instalasi)
7. [Cara Pakai](#7-cara-pakai)
8. [Live Demo](#8-live-demo)
9. [Struktur Folder](#9-struktur-folder)
10. [Teknologi](#10-teknologi)
11. [Pengembangan Selanjutnya](#11-pengembangan-selanjutnya)
12. [Referensi](#12-referensi)

---

## 1. Deskripsi Proyek

### Latar belakang
Kecelakaan lalu lintas masih menjadi masalah besar. WHO mencatat sekitar **1,19 juta orang meninggal** akibat kecelakaan lalu lintas setiap tahun [1]. Di Indonesia, Korlantas Polri mencatat sekitar **150 ribu kecelakaan** sepanjang 2024 dengan **26.839 korban meninggal** [2][3], atau rata-rata sekitar 3 orang setiap jam.

Salah satu penyebabnya adalah pengemudi yang tidak fokus (*distracted driving*): bermain HP, menelepon, minum, berdandan, atau menoleh ke penumpang. Menurut WHO, pengemudi yang memakai HP **sekitar 4 kali lebih berisiko** mengalami kecelakaan, dan risikonya hampir sama untuk HP yang dipegang maupun *hands-free* [4]. Di Amerika Serikat, NHTSA mencatat **3.275 orang meninggal** pada 2023 dalam kecelakaan yang melibatkan pengemudi terdistraksi [5].

Perilaku seperti ini sulit diawasi secara manual. Mengecek rekaman kamera kabin berarti harus menontonnya satu per satu, sehingga tidak praktis untuk banyak kendaraan. Model *deep learning* bisa mengenali perilaku berbahaya dari satu foto secara otomatis. Hasilnya bisa dipakai untuk memberi peringatan lebih cepat atau menyaring rekaman yang perlu dicek, misalnya di armada bus, travel, dan truk logistik.

### Tujuan
1. Mengklasifikasikan 10 perilaku pengemudi dari satu foto kamera dasbor.
2. Membandingkan dua model *deep learning* (MobileNetV2 dan EfficientNetB0) dari sisi akurasi, F1-score, ukuran model, dan kecepatan inferensi.
3. Menggabungkan kedua model dengan ensemble (rata-rata probabilitas) dan mengecek apakah hasilnya lebih baik dari model tunggal.
4. Menjelaskan keputusan model dengan Grad-CAM, supaya terlihat bagian gambar yang menjadi dasar prediksi.
5. Menyediakan aplikasi web yang bisa dipakai langsung.

### Konteks akademik
- **Mata kuliah:** Praktikum Machine Learning
- **Institusi:** Universitas Muhammadiyah Malang
- **Jenis proyek:** Ujian Akhir Praktikum (UAP) 2026
- **Tema:** Transportation

### Sorotan proyek
- Dua model *transfer learning* (MobileNetV2 dan EfficientNetB0) + ensemble
- Data dibagi **per pengemudi**, sehingga akurasi diukur pada orang yang belum pernah dilihat model
- Grad-CAM untuk melihat area gambar yang diperhatikan model
- Web custom (Flask + HTML/CSS/JS) yang responsif di HP
- Opsi mobil setir kanan (Indonesia), eksperimental

---

## 2. Dataset

### Informasi dataset
| | |
|---|---|
| Sumber | [State Farm Distracted Driver Detection (Kaggle)](https://www.kaggle.com/competitions/state-farm-distracted-driver-detection/data) |
| Jumlah gambar berlabel | 22.424 |
| Jumlah pengemudi | 26 orang |
| Ukuran gambar asli | 640×480 piksel, RGB |
| Ukuran input model | 224×224 piksel |
| Jumlah kelas | 10 |

### Distribusi kelas
| Kode | Perilaku | Jumlah gambar | Level risiko di aplikasi* |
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

\*Level risiko ditentukan sendiri untuk keperluan aplikasi, bukan bagian dari dataset.

**Keseimbangan kelas:** jumlah gambar per kelas berkisar 1.911–2.489. Selisihnya kecil, jadi tidak perlu *class weight* atau *oversampling*. Jumlah data juga sudah jauh di atas syarat minimal (5.000 gambar), sehingga augmentasi hanya dipakai untuk variasi, bukan untuk menambah jumlah data.

### Pembagian data per pengemudi
| Bagian | Jumlah pengemudi | Fungsi |
|---|---|---|
| Train | 18 | Melatih model |
| Validasi | 4 | Memilih checkpoint terbaik dan *early stopping* |
| Uji | 4 | Mengukur performa akhir pada pengemudi yang belum pernah dilihat |

Foto-foto dalam dataset diambil dari potongan video, sehingga foto orang yang sama sangat mirip satu sama lain. Kalau dibagi acak, foto orang yang sama masuk ke data latih dan data uji sekaligus, sehingga akurasi terlihat hampir sempurna padahal model hanya "hafal orangnya". Karena itu pembagian dilakukan berdasarkan ID pengemudi (`GroupShuffleSplit`). Jumlah gambar tiap bagian tercetak di notebook dan disimpan di `models/metrics.json`.

> Sesuai aturan kompetisi, dataset **tidak** di-upload ke repository ini. Unduh sendiri dari Kaggle (lihat [Langkah Instalasi](#6-langkah-instalasi)).

---

## 3. Deskripsi Model

Kedua model memakai *transfer learning* dari bobot ImageNet dengan kepala klasifikasi yang sama:

```
Input 224×224×3 (piksel 0–255)
    ↓
Normalisasi (di dalam model)
    ↓
Backbone (MobileNetV2 / EfficientNetB0, bobot ImageNet)
    ↓
GlobalAveragePooling2D
    ↓
Dropout(0.3)
    ↓
Dense(10, softmax)
```

Normalisasi diletakkan di dalam model, sehingga web cukup mengirim gambar mentah dan tidak mungkin beda cara normalisasi antara training dan web.

### MobileNetV2
- **Ide utama:** *depthwise separable convolution* dan *inverted residual*, sehingga jumlah komputasinya kecil dan cocok untuk perangkat dengan sumber daya terbatas.
- **Normalisasi:** `Rescaling` dari 0..255 ke -1..1.
- **Jumlah parameter:** 2.270.794 (±2,27 juta)
- **Lapisan Grad-CAM:** `out_relu`

### EfficientNetB0
- **Ide utama:** *compound scaling*, yaitu lebar, kedalaman, dan resolusi jaringan diperbesar secara seimbang. Di ImageNet, akurasinya lebih tinggi dari MobileNetV2 dengan jumlah parameter yang masih kecil.
- **Normalisasi:** sudah ada di dalam model.
- **Jumlah parameter:** 4.062.381 (±4,06 juta)
- **Lapisan Grad-CAM:** `top_activation`

### Konfigurasi training
| | Tahap 1: head saja | Tahap 2: fine-tuning |
|---|---|---|
| Lapisan yang dilatih | Hanya kepala klasifikasi, backbone dibekukan | 40 lapisan teratas backbone (BatchNormalization tetap beku) + kepala |
| Optimizer | Adam, learning rate 1e-3 | Adam, learning rate 1e-5 |
| Epoch maksimal | 5 | 10 |

- **Loss:** *sparse categorical crossentropy*
- **Batch size:** 32
- **Callback:** `ModelCheckpoint` (simpan model dengan val_loss terendah), `EarlyStopping` (patience 3), `ReduceLROnPlateau` (faktor 0,3, patience 2)
- **Augmentasi:** rotasi kecil (±3%), zoom 10%, translasi 5%, kontras 20%, kecerahan 20%
- **Tanpa horizontal flip:** membalik gambar membuat "tangan kanan" terlihat seperti "tangan kiri", sehingga label c1↔c3 dan c2↔c4 akan tertukar.

### Ensemble (soft voting)
Setelah kedua model dilatih, probabilitas keluaran keduanya **dirata-rata** untuk setiap gambar, lalu kelas dengan rata-rata tertinggi dipilih. Tidak ada training tambahan.

- **Bobot sama (50:50), tidak di-tuning.** Data validasi hanya berisi 4 pengemudi, sehingga bobot hasil tuning mudah terlalu cocok dengan 4 orang itu.
- **Ensemble hanya membantu kalau kedua model salah di gambar yang berbeda.** Notebook menghitung seberapa sering hal itu terjadi (grafik `ensemble_analisis.png`).
- **Biayanya dua kali lipat:** di web, kedua model dijalankan untuk setiap gambar, sehingga latensinya adalah jumlah latensi kedua model.
- Grad-CAM tidak dihitung untuk ensemble karena tiap model punya *feature map* sendiri. Web menampilkan Grad-CAM tiap model.

### Perbandingan karakteristik
| Model | Kelebihan | Kekurangan | Cocok untuk |
|---|---|---|---|
| MobileNetV2 | Paling ringan dan cepat, file kecil | Akurasi ImageNet lebih rendah dari EfficientNetB0 | Web di server CPU gratis, perangkat mobile |
| EfficientNetB0 | Akurasi ImageNet lebih tinggi dengan parameter tetap kecil | Inferensi di CPU lebih lambat dari MobileNetV2 | Kalau akurasi lebih penting dari kecepatan |
| Ensemble | Bisa menutupi kesalahan satu model dengan model lainnya | Latensi dan ukuran = jumlah kedua model | Kalau kedua model sering salah di gambar yang berbeda |

Tabel di atas berdasarkan karakteristik arsitektur. Hasil sebenarnya pada dataset ini ada di bagian [Hasil dan Analisis](#4-hasil-dan-analisis).

---

## 4. Hasil dan Analisis

> Angka di bagian ini diisi dari `models/metrics.json` setelah notebook selesai dijalankan di Kaggle.

### Perbandingan model (data uji: 4 pengemudi yang belum pernah dilihat model)
| Model | Akurasi | F1-score (macro) | Parameter | Ukuran file | Latensi CPU / gambar |
|---|---|---|---|---|---|
| MobileNetV2 | - | - | 2,27 jt | - | - |
| EfficientNetB0 | - | - | 4,06 jt | - | - |
| Ensemble (rata-rata) | - | - | 6,33 jt | - | - |

### Grafik
Semua grafik dibuat otomatis oleh notebook dan disimpan di `reports/figures/`:
- Kurva akurasi dan loss: `kurva_training.png`
- Confusion matrix ketiga model: `confusion_matrix.png`
- F1-score per kelas: `f1_per_kelas.png`
- Kesalahan kedua model sama atau berbeda: `ensemble_analisis.png`
- Contoh Grad-CAM tiap kelas: `gradcam.png`

### Analisis
Diisi setelah training, menjawab pertanyaan berikut:
- Model mana yang paling akurat dan mana yang paling cepat? Model mana yang dipakai sebagai default di web, dan kenapa?
- Apakah ensemble lebih akurat dari model terbaik? Seberapa sering kedua model beda pendapat, dan apakah tambahan akurasinya sepadan dengan latensi yang dua kali lipat?
- Kelas apa yang paling sering tertukar di confusion matrix, dan kenapa masuk akal (misalnya c0 aman vs c9 mengobrol, karena posisi tangan sama-sama di setir)?
- Apa yang terlihat di Grad-CAM: apakah model melihat tangan, HP, dan kepala, atau malah latar belakang?

### Keterbatasan
- Semua foto berasal dari mobil setir kiri (Amerika) dengan posisi kamera tetap di dasbor sisi penumpang. Foto dari sudut lain, misalnya webcam laptop dari depan, kemungkinan besar diprediksi salah.
- Hanya 26 pengemudi, sehingga variasi orang, pakaian, dan mobil terbatas.
- Opsi "Mobil setir kanan (Indonesia)" di web membalik gambar lalu menukar label kiri↔kanan. Fitur ini eksperimental dan belum diuji dengan data mobil setir kanan sungguhan.

---

## 5. Fitur Web
- **Unggah foto** (klik atau *drag & drop*), lalu prediksi 10 perilaku lengkap dengan level risiko dan saran
- **Grafik probabilitas** semua kelas, diurutkan dari yang tertinggi
- **Grad-CAM:** heatmap area gambar yang paling memengaruhi keputusan model
- **Mode ensemble:** hasil gabungan kedua model, ditampilkan bersama hasil dan Grad-CAM tiap model sehingga bisa langsung dibandingkan
- **Opsi mobil setir kanan** (eksperimental)
- **Tabel performa model** dari hasil training
- Tampilan responsif di desktop dan HP

---

## 6. Langkah Instalasi

### a. Menjalankan web secara lokal
Butuh Python 3.10–3.12 dan [PDM](https://pdm-project.org).

```bash
git clone https://github.com/fakharhanif05/distracted-driver-detection.git
cd distracted-driver-detection
pip install pdm
pdm install
pdm run web
```

Buka `http://localhost:5000`.

File model (`models/mobilenetv2.keras`, `models/efficientnetb0.keras`, `models/metrics.json`) didapat dari hasil training di Kaggle (lihat bagian b). Kalau model belum ada dan hanya ingin mengetes tampilan web, buat model dummy (bobot acak, prediksinya asal):

```bash
pdm run dummy
```

### b. Training model (Kaggle Notebook)
1. Login Kaggle, buka [halaman kompetisi](https://www.kaggle.com/competitions/state-farm-distracted-driver-detection), lalu klik **Late Submission** / **Join Competition** dan setujui aturannya.
2. Di tab **Code**, klik **New Notebook**. Dataset kompetisi otomatis terpasang di `/kaggle/input`.
3. **File → Import Notebook**, pilih `notebooks/01_training_kaggle.ipynb`.
4. **Settings → Accelerator → GPU T4 x2** atau **GPU P100** (akun Kaggle harus sudah verifikasi nomor HP).
5. **Run All**. Setelah selesai, unduh dari panel **Output**:
   - `mobilenetv2.keras`, `efficientnetb0.keras`, `metrics.json` → simpan ke folder `models/`
   - folder `figures/` → simpan ke `reports/figures/`
6. Samakan versi TensorFlow di `pyproject.toml` dan `requirements.txt` dengan versi yang tercetak di sel pertama notebook.

### c. (Opsional) Unduh dataset ke laptop
Training di laptop tanpa GPU akan sangat lambat. Bagian ini hanya untuk yang ingin melihat datanya secara lokal.

1. Setujui aturan kompetisi di web Kaggle dulu. Kalau belum, download akan gagal dengan error 403.
2. Kaggle → **Settings → API → Create New Token**, lalu simpan `kaggle.json` ke `C:\Users\<user>\.kaggle\`.
3. Jalankan:

```bash
pip install kaggle
kaggle competitions download -c state-farm-distracted-driver-detection -p data
```

4. Ekstrak `data/state-farm-distracted-driver-detection.zip` ke `data/state-farm/` (sekitar 4 GB, sebagian besar berisi gambar test tanpa label). Folder `data/` sudah masuk `.gitignore`.

---

## 7. Cara Pakai
1. Buka web, lalu unggah foto pengemudi yang diambil dari dasbor sisi penumpang.
2. Pilih model: **MobileNetV2**, **EfficientNetB0**, atau **Ensemble**.
3. Aktifkan **Mobil setir kanan** kalau fotonya dari mobil setir kanan.
4. Klik **Deteksi perilaku**. Hasil prediksi, level risiko, grafik probabilitas, dan Grad-CAM akan muncul di panel hasil.

---

## 8. Live Demo
Menyusul setelah deploy ke Hugging Face Spaces.

### Deploy ke Hugging Face Spaces
1. Buat Space baru dan pilih SDK **Docker**.
2. Push isi repo ini ke Space tersebut (file `.keras` di atas 10 MB perlu Git LFS: `git lfs track "*.keras"`).
3. Space otomatis build memakai `Dockerfile` dan berjalan di port 7860.

---

## 9. Struktur Folder
```
distracted-driver-detection/
├── app/
│   ├── app.py            # Flask: routing halaman dan API
│   ├── inference.py      # load model, preprocessing, prediksi, ensemble, Grad-CAM
│   ├── labels.py         # nama kelas, level risiko, saran
│   ├── templates/index.html
│   └── static/           # css, js, gambar contoh
├── models/               # file .keras + metrics.json hasil training
├── notebooks/
│   └── 01_training_kaggle.ipynb
├── reports/figures/      # grafik hasil training
├── scripts/
│   └── buat_model_dummy.py
├── Dockerfile
├── pyproject.toml
└── requirements.txt
```

---

## 10. Teknologi
| Kebutuhan | Yang dipakai |
|---|---|
| Deep learning | TensorFlow, Keras |
| Web | Flask, HTML, CSS, JavaScript |
| Pengolahan data | pandas, NumPy, scikit-learn, Pillow |
| Visualisasi | Matplotlib, Seaborn |
| Manajemen paket | PDM |
| Deploy | Docker, Hugging Face Spaces |
| Training | Kaggle Notebook (GPU) |

---

## 11. Pengembangan Selanjutnya
- Melatih ulang dengan data mobil setir kanan dari Indonesia supaya tidak perlu trik membalik gambar.
- Menambah variasi pengemudi, mobil, dan kondisi cahaya (malam hari, kamera inframerah).
- Deteksi dari video secara *real-time* dengan kamera yang dipasang di posisi yang sama seperti dataset.
- Mengonversi model ke TensorFlow Lite supaya bisa berjalan langsung di perangkat di dalam mobil.

---

## 12. Referensi
1. World Health Organization (2023). [*Global status report on road safety 2023*](https://www.who.int/publications/i/item/9789240086517).
2. CNN Indonesia (15 Desember 2024). [Kakorlantas: Setiap 1 Jam Ada Korban Meninggal Kecelakaan di Jalan](https://www.cnnindonesia.com/nasional/20241215210849-12-1177642/kakorlantas-setiap-1-jam-ada-korban-meninggal-kecelakaan-di-jalan).
3. JawaPos. [Kakorlantas sebut angka kecelakaan lalu lintas pada 2025 menurun](https://www.jawapos.com/nasional/2512300277/kakorlantas-sebut-angka-kecelakaan-lalu-lintas-pada-2025-menurun-segini-penurunannya) (memuat data korban meninggal 2024).
4. World Health Organization (2011). [*Mobile phone use: a growing problem of driver distraction*](https://www.who.int/publications/i/item/mobile-phone-use-a-growing-problem-of-driver-distraction).
5. NHTSA (2025). [*Distracted Driving in 2023*](https://crashstats.nhtsa.dot.gov/Api/Public/ViewPublication/813703), Research Note DOT HS 813 703.
6. State Farm (2016). [*State Farm Distracted Driver Detection*](https://www.kaggle.com/competitions/state-farm-distracted-driver-detection), Kaggle.
7. Sandler, M., dkk. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks*. CVPR.
8. Tan, M., & Le, Q. V. (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*. ICML.
9. Selvaraju, R. R., dkk. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*. ICCV.

---

## Pembuat
**Fakhar Hanif** (202310370311127)
GitHub: [@fakharhanif05](https://github.com/fakharhanif05)

Dibuat untuk UAP Praktikum Machine Learning 2026, Universitas Muhammadiyah Malang.
