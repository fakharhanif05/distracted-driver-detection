// Dipakai versi GitHub Pages: menjalankan kedua model dengan TensorFlow.js.
// File ini jalan di Web Worker, supaya halaman tetap lancar saat model menghitung.
// TensorFlow.js disimpan di folder yang sama, supaya halamannya tidak bergantung pada CDN.
const tfjs = "tfjs-4.22.0/";
importScripts(`${tfjs}tf-core.min.js`, `${tfjs}tf-layers.min.js`, `${tfjs}tf-backend-wasm.min.js`);
tf.wasm.setWasmPaths(tfjs);
tf.env().set("WASM_HAS_MULTITHREAD_SUPPORT", false); // tidak bisa dipakai di GitHub Pages, jadi file WASM-nya tidak disertakan
const wasm = tf.setBackend("wasm");

const SISI = 224;
const model = {};
const kemajuan = {};

async function muat(nama) {
  if (!(await wasm)) throw new Error("WebAssembly tidak bisa dipakai");
  const m = await tf.loadLayersModel(`../../model/${nama}/model.json`, {
    onProgress(bagian) {
      kemajuan[nama] = bagian;
      const semua = Object.values(kemajuan);
      postMessage({ kemajuan: semua.reduce((a, b) => a + b) / semua.length });
    },
  });
  tf.tidy(() => { m.predict(tf.zeros([1, SISI, SISI, 3])); }); // pemanasan, supaya deteksi pertama tidak lebih lama
  return m;
}

function jalankan(m, piksel) {
  const mulai = performance.now();
  const [fitur, probs] = tf.tidy(() => m.predict(tf.tensor4d(piksel, [1, SISI, SISI, 3])).map((t) => t.dataSync()));
  const heatmap = gradcam(fitur, probs, m.getLayer("prediksi").getWeights()[0].dataSync());
  return { probs: [...probs], heatmap, ms: performance.now() - mulai };
}

// Hasilnya sama dengan _gradcam di inference.py. Setelah feature map hanya ada GlobalAveragePooling dan satu lapisan
// Dense softmax, jadi gradien probabilitas kelas bisa dihitung langsung dari bobot Dense: p[kelas] * (W[kelas] - rata-rata W).
function gradcam(fitur, probs, W) {
  const kelas = probs.indexOf(Math.max(...probs));
  const channel = W.length / probs.length;
  const sisi = Math.sqrt(fitur.length / channel);
  const bobot = new Float32Array(channel);
  for (let k = 0; k < channel; k++) {
    const w = W.subarray(k * probs.length, (k + 1) * probs.length);
    bobot[k] = probs[kelas] * (w[kelas] - w.reduce((n, x, i) => n + x * probs[i], 0)) / sisi ** 2;
  }
  const peta = Array.from({ length: sisi }, (_, y) => Array.from({ length: sisi }, (_, x) => {
    const awal = (y * sisi + x) * channel;
    return Math.max(0, bobot.reduce((n, b, k) => n + b * fitur[awal + k], 0));
  }));
  const maks = Math.max(...peta.flat()) + 1e-8;
  return peta.map((baris) => baris.map((v) => v / maks));
}

// Pesan tanpa piksel berarti modelnya dimuat saja
onmessage = async ({ data: { nama, piksel } }) => {
  try {
    nama.forEach((n) => (kemajuan[n] ??= 0));
    const siap = await Promise.all(nama.map((n) => (model[n] ??= muat(n))));
    postMessage({ hasil: piksel ? siap.map((m) => jalankan(m, piksel)) : [] });
  } catch (e) {
    postMessage({ gagal: String(e) });
  }
};
