// Dipakai versi GitHub Pages: foto diproses di browser, tanpa server.
// Langkah dan bentuk hasilnya sama dengan inference.py. Modelnya dijalankan oleh pekerja.js.
const { kelas, risiko, tukar, anggota, nama: namaModel, batasYakin } = window.DATA_MODEL;
const SISI = 224;

let pekerja = null;
let kemajuan = 0;
let kabar = () => {};
let antrean = kirim({ nama: anggota }).catch(() => {}); // model mulai dimuat sejak halaman dibuka

function kirim(pesan) {
  return new Promise((selesai, gagal) => {
    pekerja ??= new Worker("static/js/pekerja.js");
    pekerja.onmessage = ({ data }) => {
      if (data.hasil) selesai(data.hasil);
      else if (data.gagal) pekerja.onerror({ message: data.gagal });
      else { kemajuan = data.kemajuan; laporkan(); }
    };
    pekerja.onerror = (e) => {
      console.error("pekerja.js:", e.message);
      pekerja.terminate();
      pekerja = null; // dibuat lagi saat deteksi berikutnya
      kemajuan = 0;
      gagal(new Error("Model gagal dimuat. Periksa koneksi internet, lalu coba lagi."));
    };
    pekerja.postMessage(pesan);
  });
}

function laporkan() {
  kabar(kemajuan < 1 ? `Memuat model ${Math.round(kemajuan * 100)}%…` : "Menganalisis foto…");
}

window.prediksiBrowser = (file, pilihan, rhd, signal, kabarBaru) => {
  kabar = kabarBaru;
  laporkan();
  const hasil = antrean.then(() => {
    signal.throwIfAborted(); // sudah diganti foto atau pilihan yang lebih baru
    return prediksi(file, pilihan, rhd);
  });
  antrean = hasil.catch(() => {});
  return hasil;
};

async function prediksi(file, pilihan, rhd) {
  const foto = await bacaFoto(file);
  const nama = pilihan === "ensemble" ? anggota : [pilihan];
  const keluaran = await kirim({ nama, piksel: praproses(foto, rhd) });

  const results = keluaran.map(({ probs, heatmap, ms }, i) => {
    if (rhd) {
      // Balik lagi supaya heatmap pas dengan foto asli, lalu tukar label kiri dan kanan
      heatmap = heatmap.map((baris) => baris.reverse());
      probs = probs.map((_, k) => probs[tukar[k] ?? k]);
    }
    return susun(nama[i], probs, ms, rhd, tempelPeta(foto, heatmap));
  });
  if (pilihan !== "ensemble") return { results };

  const rata = kelas.map((_, k) => results.reduce((n, r) => n + r.probabilities[k].prob, 0) / results.length);
  const ensemble = susun("ensemble", rata, results.reduce((n, r) => n + r.latency_ms, 0), rhd, null);
  if (new Set(results.map((r) => r.code)).size > 1) ensemble.uncertain = "disagree";
  return { ensemble, results };
}

function susun(kunci, probs, ms, rhd, gradcam) {
  const [satu, dua] = kelas.map((_, k) => k).sort((a, b) => probs[b] - probs[a]);
  return {
    ...kelas[satu], // code, label, risk, advice
    model: kunci,
    model_name: namaModel[kunci],
    risk_text: risiko[kelas[satu].risk],
    confidence: probs[satu],
    uncertain: probs[satu] < batasYakin ? "low" : null,
    second: { label: kelas[dua].label, prob: probs[dua] },
    probabilities: kelas.map(({ code, label, risk }, k) => ({ code, label, risk, prob: probs[k] })),
    gradcam,
    latency_ms: ms,
    rhd,
  };
}

function kanvasBaru(lebar, tinggi) {
  const kanvas = document.createElement("canvas");
  kanvas.width = lebar;
  kanvas.height = tinggi;
  return [kanvas, kanvas.getContext("2d", { willReadFrequently: true })];
}

// Browser sudah memutar foto sesuai EXIF. Sisi terpanjangnya dibatasi 800 piksel, sama seperti open_image.
async function bacaFoto(file) {
  const gambar = new Image();
  gambar.src = URL.createObjectURL(file);
  try {
    await gambar.decode();
    const skala = Math.min(1, 800 / Math.max(gambar.naturalWidth, gambar.naturalHeight));
    const lebar = Math.max(1, Math.round(gambar.naturalWidth * skala));
    const tinggi = Math.max(1, Math.round(gambar.naturalHeight * skala));
    const [, ctx] = kanvasBaru(lebar, tinggi);
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(gambar, 0, 0, lebar, tinggi);
    return ctx.getImageData(0, 0, lebar, tinggi);
  } catch {
    throw new Error("File bukan gambar yang valid (pakai JPG, PNG, atau WEBP).");
  } finally {
    URL.revokeObjectURL(gambar.src);
  }
}

// Sama dengan tf.image.resize(antialias=True) di preprocess: tiap piksel baru adalah rata-rata berbobot piksel di sekitarnya
function bobotResize(lama) {
  const skala = lama / SISI;
  const jangkauan = Math.max(skala, 1);
  return Array.from({ length: SISI }, (_, i) => {
    const tengah = (i + 0.5) * skala;
    const awal = Math.max(0, Math.ceil(tengah - jangkauan - 0.5));
    const akhir = Math.min(lama - 1, Math.floor(tengah + jangkauan - 0.5));
    const bobot = [];
    for (let j = awal; j <= akhir; j++) bobot.push(1 - Math.abs(j + 0.5 - tengah) / jangkauan);
    const total = bobot.reduce((a, b) => a + b);
    return { awal, bobot: bobot.map((b) => b / total) };
  });
}

// Foto (RGBA) menjadi 224x224x3 dengan nilai 0..255. balik = dicerminkan, untuk mobil setir kanan.
function praproses({ width, height, data }, balik) {
  const kolom = bobotResize(width);
  if (balik) kolom.reverse();
  const baris = bobotResize(height);
  const tengah = new Float32Array(height * SISI * 3);
  const piksel = new Float32Array(SISI * SISI * 3);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < SISI; x++) {
      const { awal, bobot } = kolom[x];
      for (let c = 0; c < 3; c++) {
        let jumlah = 0;
        for (let j = 0; j < bobot.length; j++) jumlah += bobot[j] * data[(y * width + awal + j) * 4 + c];
        tengah[(y * SISI + x) * 3 + c] = jumlah;
      }
    }
  }
  for (let y = 0; y < SISI; y++) {
    const { awal, bobot } = baris[y];
    for (let x = 0; x < SISI * 3; x++) {
      let jumlah = 0;
      for (let j = 0; j < bobot.length; j++) jumlah += bobot[j] * tengah[(awal + j) * SISI * 3 + x];
      piksel[y * SISI * 3 + x] = Math.round(jumlah);
    }
  }
  return piksel;
}

// Warna "jet" dari matplotlib: 0 biru, 255 merah
const JET = Array.from({ length: 256 }, (_, i) => [
  [[0, 0], [0.35, 0], [0.66, 1], [0.89, 1], [1, 0.5]],
  [[0, 0], [0.125, 0], [0.375, 1], [0.64, 1], [0.91, 0], [1, 0]],
  [[0, 0.5], [0.11, 1], [0.34, 1], [0.65, 0], [1, 0]],
].map((titik) => {
  const t = i / 255;
  const k = Math.max(1, titik.findIndex(([x]) => x >= t));
  const [[x0, y0], [x1, y1]] = [titik[k - 1], titik[k]];
  return 255 * (y0 + (y1 - y0) * (t - x0) / (x1 - x0));
}));

// Sama seperti _overlay: heatmap diperbesar seukuran foto, diwarnai, lalu dicampur 45% dengan fotonya
function tempelPeta({ width, height, data }, heatmap) {
  const [kanvas, ctx] = kanvasBaru(width, height);
  const hasil = ctx.createImageData(width, height);
  const sisi = heatmap.length;
  const posisi = (i, panjang) => {
    const p = Math.min(Math.max((i + 0.5) * sisi / panjang - 0.5, 0), sisi - 1);
    const a = Math.floor(p);
    return [a, Math.min(a + 1, sisi - 1), p - a];
  };
  const kolom = Array.from({ length: width }, (_, x) => posisi(x, width));
  for (let y = 0, i = 0; y < height; y++) {
    const [y0, y1, v] = posisi(y, height);
    for (let x = 0; x < width; x++, i += 4) {
      const [x0, x1, u] = kolom[x];
      const atas = heatmap[y0][x0] * (1 - u) + heatmap[y0][x1] * u;
      const bawah = heatmap[y1][x0] * (1 - u) + heatmap[y1][x1] * u;
      const warna = JET[Math.floor((atas * (1 - v) + bawah * v) * 255)];
      for (let c = 0; c < 3; c++) hasil.data[i + c] = 0.55 * data[i + c] + 0.45 * warna[c];
      hasil.data[i + 3] = 255;
    }
  }
  ctx.putImageData(hasil, 0, 0);
  return kanvas.toDataURL("image/jpeg", 0.85);
}
