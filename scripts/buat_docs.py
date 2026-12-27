"""Buat folder docs/, yaitu versi web yang disajikan GitHub Pages.

GitHub Pages tidak bisa menjalankan Python. Jadi kedua halaman dirender di sini dari template Flask,
lalu kedua model disimpan dalam format TensorFlow.js supaya bisa dijalankan di browser
(lihat app/static/js/prediksi_browser.js dan pekerja.js).

Jalankan: pdm run docs
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parent.parent
DOCS = AKAR / "docs"
sys.path.insert(0, str(AKAR / "app"))

import analisis
import inference
from app import app, nama_model
from labels import CLASSES, MIRROR_SWAP, RISK_TEXT

POTONGAN = 1024 * 1024  # bobot dibagi per 1 MB, supaya kemajuan download bisa ditampilkan

# Pengaturan yang disalin ke lapisan TensorFlow.js. Lapisan di luar daftar ini membuat skrip berhenti.
PENGATURAN = {
    "Rescaling": ["scale", "offset"],
    "Conv2D": ["filters", "kernel_size", "strides", "padding", "activation", "use_bias"],
    "DepthwiseConv2D": ["kernel_size", "strides", "padding", "depth_multiplier", "activation", "use_bias"],
    "BatchNormalization": ["axis", "epsilon", "center", "scale"],
    "ZeroPadding2D": ["padding"],
    "ReLU": ["max_value"],
    "Activation": ["activation"],
    "GlobalAveragePooling2D": [],
    "Reshape": ["target_shape"],
    "Add": [],
    "Multiply": [],
    "Dense": ["units", "activation", "use_bias"],
}


def ubah_lapisan(lapisan):
    """Padanan satu lapisan Keras di TensorFlow.js: (jenis, pengaturan, bobot)."""
    jenis, c = type(lapisan).__name__, lapisan.get_config()
    bobot = {w.name: np.asarray(w, "float32") for w in lapisan.weights}

    if jenis == "InputLayer":
        return jenis, {"batch_input_shape": c["batch_shape"], "dtype": "float32"}, {}
    # TensorFlow.js tidak punya Normalization dan Rescaling per channel, jadi dihitung dengan BatchNormalization
    if jenis == "Normalization":
        return "BatchNormalization", {"epsilon": 0, "center": False, "scale": False}, {
            "moving_mean": bobot["mean"], "moving_variance": bobot["variance"]}
    if jenis == "Rescaling" and isinstance(c["scale"], (list, tuple)):
        skala = np.asarray(c["scale"], "float32")
        return "BatchNormalization", {"epsilon": 0, "center": False, "scale": True}, {
            "gamma": skala, "moving_mean": np.zeros_like(skala), "moving_variance": np.ones_like(skala)}

    pengaturan = {k: c[k] for k in PENGATURAN[jenis]}
    if pengaturan.get("activation") == "silu":
        pengaturan["activation"] = "swish"  # nama lain untuk fungsi yang sama
    if jenis == "DepthwiseConv2D":
        bobot["depthwise_kernel"] = bobot.pop("kernel")
    return jenis, pengaturan, bobot


def cari_masukan(node):
    """Nama lapisan yang menjadi masukan, diambil dari konfigurasi model Keras."""
    if isinstance(node, dict):
        if "keras_history" in node:
            return [node["keras_history"][0]]
        node = list(node.values())
    return [n for x in node for n in cari_masukan(x)] if isinstance(node, (list, tuple)) else []


def simpan_model(kunci):
    """Simpan satu model ke docs/model/ dalam format layers-model TensorFlow.js."""
    model = inference._get_model(kunci)  # dua output: feature map terakhir (untuk Grad-CAM) dan probabilitas
    config = model.get_config()
    masukan = {c["name"]: cari_masukan(c["inbound_nodes"]) for c in config["layers"]}

    susunan, daftar_bobot, isi, pengganti = [], [], bytearray(), {}
    for lapisan in model.layers:
        asal = [pengganti.get(n, n) for n in masukan[lapisan.name]]
        if type(lapisan).__name__ == "Dropout":  # hanya bekerja saat training
            pengganti[lapisan.name] = asal[0]
            continue
        jenis, pengaturan, bobot = ubah_lapisan(lapisan)
        susunan.append({
            "class_name": jenis,
            "name": lapisan.name,
            "config": {"name": lapisan.name, **pengaturan},
            "inbound_nodes": [[[n, 0, 0, {}] for n in asal]] if asal else [],
        })
        for nama, nilai in bobot.items():
            info = {"name": f"{lapisan.name}/{nama}", "shape": nilai.shape, "dtype": "float32"}
            if nilai.ndim > 1:  # kernel disimpan 16-bit, jadi ukuran download-nya setengah
                info["quantization"] = {"dtype": "float16", "original_dtype": "float32"}
                nilai = nilai.astype("float16")
            daftar_bobot.append(info)
            isi += nilai.tobytes()

    folder = DOCS / "model" / kunci
    folder.mkdir(parents=True)
    potongan = {f"bobot{i + 1}.bin": isi[a:a + POTONGAN] for i, a in enumerate(range(0, len(isi), POTONGAN))}
    for nama, data in potongan.items():
        (folder / nama).write_bytes(data)
    tulis(folder / "model.json", json.dumps({
        "format": "layers-model",
        "modelTopology": {"class_name": "Model", "config": {
            "name": kunci,
            "layers": susunan,
            "input_layers": [[model.layers[0].name, 0, 0]],
            "output_layers": [[n, 0, 0] for n in model.output_names],
        }},
        "weightsManifest": [{"paths": list(potongan), "weights": daftar_bobot}],
    }))
    print(f"{kunci}: {len(susunan)} lapisan, {len(isi) / 1e6:.1f} MB")


def alamat(tujuan, **nilai):
    """Pengganti url_for. Alamatnya relatif, karena situs GitHub Pages ada di dalam folder nama repository."""
    halaman = {"index": "./", "halaman_analisis": "analisis.html"}
    return halaman.get(tujuan) or f"{tujuan}/{nilai.get('filename') or nilai['nama']}"


def simpan_halaman():
    app.jinja_env.globals.update(url_for=alamat, data_model={
        "kelas": CLASSES,
        "risiko": RISK_TEXT,
        "tukar": MIRROR_SWAP,
        "anggota": inference.available_models(),
        "nama": nama_model(),
        "batasYakin": inference.BATAS_YAKIN,
    })
    for url, file in (("/", "index.html"), ("/analisis", "analisis.html")):
        jawaban = app.test_client().get(url)
        assert jawaban.status_code == 200, f"{url} gagal dirender"
        tulis(DOCS / file, jawaban.get_data(as_text=True))


def tulis(path, teks):
    path.write_text(teks, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    shutil.rmtree(DOCS, ignore_errors=True)
    shutil.copytree(AKAR / "app" / "static", DOCS / "static")
    (DOCS / "grafik").mkdir()
    for nama in analisis.GRAFIK:
        if (analisis.REPORTS_DIR / "figures" / nama).exists():
            shutil.copy(analisis.REPORTS_DIR / "figures" / nama, DOCS / "grafik")
    tulis(DOCS / ".nojekyll", "")  # file disajikan apa adanya
    simpan_halaman()
    for kunci in inference.available_models():
        simpan_model(kunci)
