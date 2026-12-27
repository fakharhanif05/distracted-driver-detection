"""Load model, preprocessing, prediksi, dan Grad-CAM."""
import base64
import io
import json
import os
import threading
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
import keras
from matplotlib import colormaps
from PIL import Image, ImageOps

from analisis import akurasi_pas
from labels import CLASSES, MIRROR_SWAP, RISK_TEXT

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
IMG_SIZE = 224

MODEL_SPECS = {
    "mobilenetv2": {"file": "mobilenetv2.keras", "last_conv": "out_relu", "name": "MobileNetV2"},
    "efficientnetb0": {"file": "efficientnetb0.keras", "last_conv": "top_activation", "name": "EfficientNetB0"},
}
ENSEMBLE_NAME = "Ensemble (rata-rata 2 model)"

# Di bawah 50%, gabungan 9 perilaku lain lebih mungkin benar daripada tebakan model
BATAS_YAKIN = 0.5

_cache = {}
_lock = threading.Lock()


def available_models():
    """Model yang file-nya ada di folder models/."""
    return [k for k, spec in MODEL_SPECS.items() if (MODELS_DIR / spec["file"]).exists()]


def load_metrics():
    path = MODELS_DIR / "metrics.json"
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return akurasi_pas(json.load(f))


def _get_model(key):
    """Load model sekali, lalu simpan di cache (beserta model Grad-CAM-nya)."""
    with _lock:
        if key not in _cache:
            spec = MODEL_SPECS[key]
            model = keras.models.load_model(MODELS_DIR / spec["file"], compile=False)
            # Model kedua: keluarkan feature map konvolusi terakhir + prediksi sekaligus
            grad_model = keras.Model(model.inputs, [model.get_layer(spec["last_conv"]).output, model.output])
            _cache[key] = grad_model
        return _cache[key]


def preprocess(img: Image.Image):
    """Sama persis dengan notebook: resize langsung ke 224x224 (antialias), nilai 0..255."""
    arr = np.asarray(img, dtype=np.uint8)
    x = tf.image.resize(arr, (IMG_SIZE, IMG_SIZE), antialias=True)
    x = tf.cast(tf.round(x), tf.float32)
    return x[None, ...]  # tambah dimensi batch


def _gradcam(grad_model, x):
    with tf.GradientTape() as tape:
        fmap, preds = grad_model(x, training=False)
        kelas = int(tf.argmax(preds[0]))
        skor = preds[:, kelas]
    grads = tape.gradient(skor, fmap)
    bobot = tf.reduce_mean(grads, axis=(0, 1, 2))           # bobot tiap channel
    heatmap = tf.nn.relu(tf.reduce_sum(fmap[0] * bobot, axis=-1))
    heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-8)
    return preds[0].numpy(), heatmap.numpy()


def _overlay(img: Image.Image, heatmap, alpha=0.45):
    """Tempel heatmap (warna 'jet') di atas gambar asli."""
    hm = Image.fromarray(np.uint8(heatmap * 255)).resize(img.size, Image.BILINEAR)
    warna = colormaps["jet"](np.asarray(hm) / 255.0)[..., :3]
    campur = (1 - alpha) * np.asarray(img, dtype=np.float32) / 255.0 + alpha * warna
    return Image.fromarray(np.uint8(np.clip(campur, 0, 1) * 255))


def _to_data_url(img: Image.Image):
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def open_image(file_bytes: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(file_bytes))
    img = ImageOps.exif_transpose(img)        # foto HP sering tersimpan dalam posisi miring
    if img.mode.startswith("I"):              # PNG hitam putih 16-bit, tanpa ini jadi putih semua
        img = Image.fromarray((np.asarray(img) // 257).astype(np.uint8))
    img = img.convert("RGB")
    img.thumbnail((800, 800))                 # cukup untuk tampilan, hemat memori
    return img


def _jalankan(img: Image.Image, key: str, rhd: bool):
    """Prediksi + Grad-CAM satu model. Hasil: (probabilitas, heatmap, latensi ms)."""
    grad_model = _get_model(key)
    masukan = ImageOps.mirror(img) if rhd else img

    t0 = time.perf_counter()
    probs, heatmap = _gradcam(grad_model, preprocess(masukan))
    latency_ms = (time.perf_counter() - t0) * 1000

    if rhd:
        # Balik lagi supaya heatmap pas dengan gambar asli, lalu tukar label kiri<->kanan
        heatmap = heatmap[:, ::-1]
        probs = np.array([probs[MIRROR_SWAP.get(i, i)] for i in range(len(probs))])
    return probs, heatmap, latency_ms


def muat_semua():
    """Load semua model dan jalankan sekali dengan gambar kosong."""
    for key in available_models():
        _jalankan(Image.new("RGB", (IMG_SIZE, IMG_SIZE)), key, rhd=False)


def predict(img: Image.Image, key: str, rhd: bool = False):
    probs, heatmap, latency_ms = _jalankan(img, key, rhd)
    return _hasil(key, MODEL_SPECS[key]["name"], probs, latency_ms, rhd, _to_data_url(_overlay(img, heatmap)))


def predict_ensemble(img: Image.Image, rhd: bool = False):
    """Soft voting: rata-rata probabilitas semua model (bobot sama), sama seperti di notebook.

    Hasil tiap model tetap dikembalikan supaya Grad-CAM masing-masing bisa ditampilkan.
    """
    keys = available_models()
    anggota, semua_probs, total_ms = [], [], 0.0
    for key in keys:
        probs, heatmap, latency_ms = _jalankan(img, key, rhd)
        semua_probs.append(probs)
        total_ms += latency_ms
        anggota.append(_hasil(key, MODEL_SPECS[key]["name"], probs, latency_ms, rhd, _to_data_url(_overlay(img, heatmap))))

    probs_ens = np.mean(semua_probs, axis=0)
    # Grad-CAM tidak dihitung untuk ensemble: tiap model punya feature map sendiri
    ensemble = _hasil("ensemble", ENSEMBLE_NAME, probs_ens, total_ms, rhd, gradcam=None)
    if len({a["class_index"] for a in anggota}) > 1:
        ensemble["uncertain"] = "disagree"  # lebih kuat dari alasan keyakinan rendah: akurasinya terukur di data uji
    return ensemble, anggota


def _hasil(key, model_name, probs, latency_ms, rhd, gradcam):
    idx, kedua = (int(i) for i in np.argsort(probs)[::-1][:2])
    info = CLASSES[idx]
    return {
        "model": key,
        "model_name": model_name,
        "class_index": idx,
        "code": info["code"],
        "label": info["label"],
        "risk": info["risk"],
        "risk_text": RISK_TEXT[info["risk"]],
        "advice": info["advice"],
        "confidence": float(probs[idx]),
        "uncertain": "low" if probs[idx] < BATAS_YAKIN else None,
        "second": {"label": CLASSES[kedua]["label"], "prob": float(probs[kedua])},
        "probabilities": [
            {"code": c["code"], "label": c["label"], "risk": c["risk"], "prob": float(p)}
            for c, p in zip(CLASSES, probs)
        ],
        "gradcam": gradcam,
        "latency_ms": round(latency_ms, 1),
        "rhd": rhd,
    }
