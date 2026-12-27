"""Menyusun isi halaman Analisis dari metrics.json hasil training.

Angkanya dihitung dari file itu. CATATAN ditulis manual dari hasil membaca grafik, satu untuk tiap versi model.
"""
import json
from pathlib import Path

from labels import CLASSES

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"
GRAFIK = ("confusion_matrix.png", "kurva_training.png", "kesalahan_per_pengemudi.png")

CATATAN = {
    2: {
        "versi": "Model yang dipakai di web ini adalah versi 2. Versi 1 terlalu hafal foto pengemudi di data latih, jadi training diulang dengan augmentasi yang lebih kuat, tuning, dan data latih dari 22 pengemudi (sebelumnya 18).",
        "tuning": "Tiap model dilatih dengan dua pengaturan. Pengaturan kuat memakai augmentasi, dropout, dan regularisasi yang lebih besar daripada pengaturan sedang.",
        "confusion": [
            "Mengobrol dengan penumpang masih paling sulit: hanya 49% ditebak benar, 24% ditebak mengemudi dengan aman, dan 24% ditebak berdandan. Kemungkinan karena posisi tangannya mirip menyetir biasa dan bedanya terutama di arah kepala.",
            "Minum ditebak benar di 86% foto. Sisanya kebanyakan ditebak berdandan (6%) atau mengetik di HP dengan tangan kiri (6%).",
            "Mengemudi dengan aman ditebak mengobrol dengan penumpang di 8% foto. Jadi kedua perilaku ini saling tertukar.",
        ],
        "kurva": [
            "Grafik ini dari tahap tuning. Setelah itu, pengaturan terpilih dilatih ulang dengan data training dan validasi, jadi model akhirnya tidak punya kurva validasi.",
            "Akurasi training mencapai lebih dari 99%, sedangkan validasi terbaik 93,9% (MobileNetV2) dan 90,5% (EfficientNetB0). Model masih sedikit overfitting, tapi jaraknya jauh lebih kecil dari versi 1.",
            "Akurasi validasi naik tajam begitu fine-tuning dimulai, lalu mendatar. Setelah epoch terbaik, loss validasi tidak turun lagi, jadi training dihentikan lebih awal.",
        ],
        "pasangan": {  # (asli, tebakan): (dugaan sebab, solusi), ditulis setelah melihat fotonya di notebook 03
            ("c9", "c8"): (
                "70 dari 71 foto ini berasal dari satu pengemudi (p050), dan semua foto mengobrolnya salah ditebak. Pada contoh yang diperiksa, Grad-CAM menyorot jendela dan spion",
                "Tambah variasi pengemudi, dan potong gambar ke area pengemudi supaya latar tidak ikut dipelajari"),
            ("c9", "c0"): (
                "Kedua tangan tetap di setir, jadi bedanya hanya arah kepala. 51 dari 70 foto berasal dari p002, dan Grad-CAM pada contohnya menyorot lengan dan pintu",
                "Tambah masukan khusus area wajah, supaya arah kepala lebih diperhatikan"),
            ("c0", "c9"): (
                "33 dari 34 foto berasal dari p026. Di beberapa foto ia tersenyum atau menoleh sedikit, padahal labelnya mengemudi dengan aman",
                "Periksa ulang label foto yang meragukan, atau pakai beberapa frame berurutan sebagai masukan"),
            ("c6", "c3"): (
                "Semuanya foto p050. Gelasnya dipegang di depan dada, belum sampai ke mulut, sehingga posisi tangannya mirip sedang memegang HP",
                "Tambah contoh minum saat gelas jauh dari mulut, dan pakai ukuran gambar lebih besar supaya bendanya lebih jelas"),
            ("c6", "c8"): (
                "Tangan sama-sama terangkat ke dekat wajah. 15 dari 21 foto berasal dari p002, dan gelasnya sebagian tertutup tangan",
                "Pakai ukuran gambar lebih besar supaya gelas lebih terlihat"),
        },
        "kesalahan": [
            "Kesalahan sangat bergantung pada orangnya. Mengobrol dengan penumpang salah di semua foto p002 dan p050, tapi benar di 79% foto p026 dan 90% foto p075.",
            "Beberapa kesalahan mungkin berasal dari labelnya. Contohnya, ada foto berlabel menelepon yang HP-nya dipegang di depan badan, dan foto berlabel mengoperasikan radio yang kedua tangannya di setir. Dataset ini berasal dari video, jadi sebagian foto bisa saja diambil saat gerakannya baru mulai atau sudah selesai.",
        ],
    },
}


def pas(nilai, n):
    """File JSON menyimpan 4 desimal. Kembalikan ke jumlah foto benar / jumlah foto,
    supaya 3227 dari 3525 tampil 91,5%, bukan 91,6% karena dibulatkan dua kali."""
    return round(nilai * n) / n if n else nilai


def akurasi_pas(metrics):
    for m in metrics.get("models", {}).values():
        m["accuracy"] = pas(m["accuracy"], metrics.get("split", {}).get("n_test"))
    return metrics


def angka(nilai, desimal=0):
    """1234.5 -> '1.234,5' (format Indonesia)."""
    # 1e-9: supaya 68,85 dibulatkan ke 68,9 (float menyimpannya sedikit di bawah 68,85)
    return f"{nilai + 1e-9:,.{desimal}f}".translate(str.maketrans(",.", ".,"))


def pct(nilai, desimal=1):
    return f"{angka(nilai * 100, desimal)}%"


def kecil(label):
    """Huruf depan saja, supaya "HP" tetap besar."""
    return label[0].lower() + label[1:]


def _baca_versi_1():
    path = REPORTS_DIR / "v1" / "metrics.json"
    return akurasi_pas(json.loads(path.read_text(encoding="utf-8"))) if path.exists() else None


def _baca_kesalahan(metrics):
    """Hasil notebook 03_error_analysis. Hanya dipakai kalau berasal dari model yang sedang terpasang."""
    path = MODELS_DIR / "error_analysis.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    ens = metrics["models"].get("ensemble")
    if not ens or data["version"] != metrics.get("version", 1) or abs(data["accuracy"] - ens["accuracy"]) > 0.01:
        return None
    kelas = {c["code"]: c for c in CLASSES}
    manual = CATATAN.get(data["version"], {}).get("pasangan", {})
    for p in data["pairs"]:
        p["asli"], p["tebakan"] = kelas[p["true"]], kelas[p["pred"]]
        # Catatan manual lebih spesifik daripada dugaan otomatis dari notebook
        p["cause"], p["solution"] = manual.get((p["true"], p["pred"]), (p["cause"], p["solution"]))
        p["share_of_class"] = pas(p["share_of_class"], round(p["count"] / p["share_of_class"]))
        p["share_of_errors"] = pas(p["share_of_errors"], data["n_wrong"])
    data["matriks"] = _matriks(data["confusion"]) if data["n_wrong"] and data.get("confusion") else None
    return data


def _matriks(jumlah):
    """Confusion matrix ensemble dengan kalimat untuk tiap kotak. Baris = asli, kolom = tebakan."""
    baris = []
    for i, asli in enumerate(CLASSES):
        total = sum(jumlah[i])
        sel = []
        for j, tebakan in enumerate(CLASSES):
            n, bagian = jumlah[i][j], jumlah[i][j] / total
            akhir = "ditebak benar" if i == j else f"ditebak {kecil(tebakan['label'])}"
            hasil = f"{angka(n)} ({pct(bagian)}) {akhir}" if n else f"tidak ada yang {akhir}"
            sel.append({
                "teks": f"Dari {angka(total)} foto {kecil(asli['label'])}, {hasil}.",
                "persen": "" if not n else "<1" if bagian < 0.005 else ">99" if 0.995 <= bagian < 1 else angka(bagian * 100),
                "jenis": "benar" if i == j else "salah" if n else "",
                "warna": round(bagian * 85 if i == j else 10 + bagian * 200),
                "n": n,
            })
        baris.append({"kelas": asli, "sel": sel})
    # Kotak yang pertama ditampilkan: kesalahan terbanyak
    max((s for b in baris for s in b["sel"] if s["jenis"] == "salah"), key=lambda s: s["n"])["awal"] = True
    return baris


def _cek_kesehatan(health, nama):
    """Batasnya sama dengan bagian 8 di notebook versi 2."""
    label = {c["code"]: c["label"] for c in CLASSES}
    aturan = [
        ("Kebocoran data", "Pengemudi yang sama ada di data latih dan uji. Harus 0.",
         lambda k: (f"{k['leaked_drivers']} pengemudi", k["leaked_drivers"] == 0)),
        ("Overfitting", "Akurasi training dikurangi validasi. Batas 15 poin.",
         lambda k: (f"{angka(k['gap_train_val'] * 100, 1)} poin", k["gap_train_val"] <= 0.15)),
        ("Underfitting", "Akurasi di data latih. Minimal 85%.",
         lambda k: (pct(k["train_accuracy"]), k["train_accuracy"] >= 0.85)),
        ("Kelas lemah", "Recall terendah dari 10 perilaku. Minimal 50%.",
         lambda k: (f"{pct(k['min_recall'])}, {label[k['min_recall_class']]}", k["min_recall"] >= 0.50)),
        ("Bias prediksi", "Jumlah tebakan dibanding jumlah asli. Batas 1,5 kali.",
         lambda k: (f"{angka(k['max_prediction_ratio'], 2)} kali, {label[k['max_prediction_class']]}", k["max_prediction_ratio"] <= 1.5)),
        ("Merata antar orang", "Akurasi terendah dari semua pengemudi uji. Minimal 60%.",
         lambda k: (f"{pct(k['min_driver_accuracy'])}, {k['min_driver']}", k["min_driver_accuracy"] >= 0.60)),
        ("Kalibrasi", "Rata-rata selisih keyakinan dan akurasi (ECE). Batas 0,10.",
         lambda k: (angka(k["ece"], 3), k["ece"] <= 0.10)),
    ]
    return {
        "model": [nama[k] for k in health],
        "baris": [{"nama": n, "arti": arti, "hasil": [cek(k) for k in health.values()]} for n, arti, cek in aturan],
    }


def _ringkasan(models, nama, terbaik, n_test, lama):
    m = models[terbaik]
    kalimat = [f"{nama[terbaik]} paling akurat: {pct(m['accuracy'])} dari {angka(n_test)} foto uji ditebak benar."]

    tunggal = {k: v for k, v in models.items() if k != "ensemble"}
    if "ensemble" in models and tunggal:
        juara = max(tunggal, key=lambda k: tunggal[k]["accuracy"])
        e, j = models["ensemble"], tunggal[juara]
        selisih = (e["accuracy"] - j["accuracy"]) * 100
        arah = f"naik {angka(selisih, 1)} poin" if selisih > 0 else f"tidak lebih baik ({angka(selisih, 1)} poin)"
        kalimat.append(f"Dibanding {nama[juara]} sendirian, ensemble {arah}, tapi waktunya {angka(e['latency_ms_cpu'])} ms per foto, sedangkan {nama[juara]} {angka(j['latency_ms_cpu'])} ms.")

    f1 = m["f1_per_class"]
    kuat, lemah = f1.index(max(f1)), f1.index(min(f1))
    kalimat.append(f"Perilaku yang paling mudah dikenali adalah {kecil(CLASSES[kuat]['label'])} (F1 {pct(f1[kuat])}), yang paling sulit {kecil(CLASSES[lemah]['label'])} (F1 {pct(f1[lemah])}).")

    if lama and terbaik in lama["models"]:
        beda = (m["accuracy"] - lama["models"][terbaik]["accuracy"]) * 100
        kalimat.append(f"Akurasinya {'naik' if beda >= 0 else 'turun'} {angka(abs(beda), 1)} poin dibanding model versi 1.")
    return kalimat


def susun(metrics, nama):
    """metrics = isi metrics.json, nama = {kode model: nama tampilan}. Hasil None kalau belum ada hasil training."""
    if not metrics or not metrics.get("models"):
        return None

    versi = metrics.get("version", 1)
    models = metrics["models"]
    nama = {k: nama.get(k, k) for k in models}
    terbaik = max(models, key=lambda k: models[k]["accuracy"])
    split = metrics["split"]
    lama = _baca_versi_1() if versi > 1 else None
    if lama and set(lama["split"]["test_drivers"]) != set(split["test_drivers"]):
        lama = None  # beda data uji, angkanya tidak adil untuk dibandingkan

    kolom = [  # (judul, kunci, format, mana yang terbaik)
        ("Akurasi", "accuracy", pct, max), ("Precision", "precision_macro", pct, max),
        ("Recall", "recall_macro", pct, max), ("F1 macro", "f1_macro", pct, max),
        ("Parameter", "params", lambda v: f"{angka(v / 1e6, 2)} juta", min),
        ("Ukuran file", "size_mb", lambda v: f"{angka(v, 1)} MB", min),
        ("Latensi CPU", "latency_ms_cpu", lambda v: f"{angka(v)} ms", min),
    ]
    kolom = [k for k in kolom if all(m.get(k[1]) is not None for m in models.values())]
    juara = {kunci: pilih(m[kunci] for m in models.values()) for _, kunci, _, pilih in kolom}

    per_kelas = [{"kelas": c, "nilai": [m["f1_per_class"][i] for m in models.values()], "urut": models[terbaik]["f1_per_class"][i]}
                 for i, c in enumerate(CLASSES)]
    per_kelas.sort(key=lambda b: -b["urut"])

    pengemudi = metrics.get("driver_accuracy")
    kesalahan = _baca_kesalahan(metrics)
    foto = (kesalahan or {}).get("driver_photos", {})  # jumlah foto tiap pengemudi uji
    return {
        "versi": versi,
        "ringkasan": _ringkasan(models, nama, terbaik, split["n_test"], lama),
        "nama": list(nama.values()),
        "perbandingan": {
            "kolom": [k[0] for k in kolom],
            "baris": [{"nama": nama[k], "sel": [(fmt(m[kunci]), m[kunci] == juara[kunci]) for _, kunci, fmt, _ in kolom]}
                      for k, m in models.items()],
        },
        "versi_lama": [(nama[k], lama["models"][k], m) for k, m in models.items() if k in lama["models"]] if lama else None,
        "per_kelas": per_kelas,
        "ensemble": (metrics.get("ensemble") or {}).get("analysis"),
        "split": [(n, len(split[f"{k}_drivers"]), split[f"n_{k}"]) for n, k in (("Training", "train"), ("Validasi", "val"), ("Uji", "test"))],
        "eksperimen": [dict(e, nama=nama.get(e["model"], e["model"])) for e in metrics.get("experiments", [])],
        "kesehatan": _cek_kesehatan(metrics["health"], nama) if metrics.get("health") else None,
        "pengemudi": {"model": [nama[k] for k in pengemudi], "baris": [(p, [pas(v[p], foto.get(p)) for v in pengemudi.values()]) for p in next(iter(pengemudi.values()))]} if pengemudi else None,
        "bocor": metrics.get("leakage_demo"),
        "grafik": [g for g in GRAFIK if (REPORTS_DIR / "figures" / g).exists()],
        "kesalahan": kesalahan,
        "catatan": CATATAN.get(versi, {}),
    }
