# Model

| File | Isi |
|---|---|
| `mobilenetv2.keras` | MobileNetV2 |
| `efficientnetb0.keras` | EfficientNetB0 |
| `metrics.json` | Hasil training dan pengujian |
| `error_analysis.json` | Ringkasan foto yang salah ditebak |

Bagian `driver_photos` dan `confusion` di `error_analysis.json` dihitung dari `tebakan_uji.csv`, output `notebooks/03_error_analysis.ipynb`. File CSV-nya tidak disertakan karena berisi nama file dan label dari dataset.

Folder `v1/` berisi hasil training versi 1. Web hanya memakai model di luar folder itu.
