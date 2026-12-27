"""Web app deteksi pengemudi terdistraksi (Flask).

Jalankan lokal : pdm run web            -> http://localhost:5000
GitHub Pages   : pdm run docs           -> folder docs/
"""
import os
import threading

from flask import Flask, abort, jsonify, render_template, request, send_from_directory
from PIL import Image

import analisis
import inference
from labels import CLASSES

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024 + 10_000  # batas foto 8 MB, sisanya untuk isian form lain
app.json.sort_keys = False  # urutan model di tabel = urutan di metrics.json (ensemble paling bawah)

app.jinja_env.filters.update(pct=analisis.pct, angka=analisis.angka, kecil=analisis.kecil)


def nama_model():
    nama = {k: inference.MODEL_SPECS[k]["name"] for k in inference.available_models()}
    if len(nama) > 1:
        nama["ensemble"] = inference.ENSEMBLE_NAME
    return nama


@app.get("/")
def index():
    metrics = inference.load_metrics() or {}
    return render_template(
        "index.html",
        models=[(k, inference.MODEL_SPECS[k]["name"]) for k in inference.available_models()],
        akurasi={k: m["accuracy"] for k, m in metrics.get("models", {}).items()},
        akurasi_beda=((metrics.get("ensemble") or {}).get("analysis") or {}).get("acc_when_disagree"),
        classes=CLASSES,
    )


@app.get("/analisis")
def halaman_analisis():
    return render_template("analisis.html", a=analisis.susun(inference.load_metrics(), nama_model()))


@app.get("/grafik/<nama>")
def grafik(nama):
    # Hanya grafik di daftar ini yang boleh dibuka. gradcam.png berisi foto dataset, jadi tidak disajikan.
    if nama not in analisis.GRAFIK:
        abort(404)
    return send_from_directory(analisis.REPORTS_DIR / "figures", nama)


@app.get("/api/info")
def info():
    return jsonify({
        "models": nama_model(),
        "metrics": inference.load_metrics(),
        "classes": CLASSES,
    })


@app.post("/api/predict")
def predict():
    tersedia = inference.available_models()
    if not tersedia:
        return jsonify(error="Belum ada model di folder models/. Jalankan notebook training dulu."), 503

    file = request.files.get("image")
    if file is None or file.filename == "":
        return jsonify(error="Pilih gambar dulu."), 400

    try:
        img = inference.open_image(file.read())
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        return jsonify(error="File bukan gambar yang valid (pakai JPG, PNG, atau WEBP)."), 400

    pilihan = request.form.get("model", tersedia[0])
    rhd = request.form.get("rhd") == "true"

    if pilihan == "ensemble":
        if len(tersedia) < 2:
            return jsonify(error="Mode ensemble butuh 2 model di folder models/."), 400
        ensemble, anggota = inference.predict_ensemble(img, rhd=rhd)
        return jsonify(ensemble=ensemble, results=anggota)

    if pilihan not in tersedia:
        return jsonify(error=f"Model '{pilihan}' tidak tersedia."), 400
    return jsonify(results=[inference.predict(img, pilihan, rhd=rhd)])


@app.errorhandler(413)
def terlalu_besar(_):
    return jsonify(error="Ukuran foto maksimal 8 MB."), 413


if __name__ == "__main__":
    # Model dimuat di latar belakang, supaya deteksi pertama tidak lama
    threading.Thread(target=inference.muat_semua, daemon=True).start()
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)))
