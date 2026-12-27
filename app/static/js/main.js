const $ = (sel) => document.querySelector(sel);

const fileInput = $("#file-input");
const dropzone = $("#dropzone");
const preview = $("#preview");
const dropText = $("#dropzone-text");
const predictBtn = $("#predict-btn");
const errorBox = $("#error");
const resultsBox = $("#results");
const UKURAN_MAKS = 8 * 1024 * 1024; // sama dengan batas di app.py

let currentFile = null;
let pilihanKe = 0;
let previewUrl = null;
let permintaan = null; // AbortController dari deteksi yang sedang berjalan
let hasilTerakhir = null;

// Tanpa innerHTML, supaya teks dari server tidak dibaca sebagai HTML
function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else if (k === "style") node.style.cssText = v;
    else node.setAttribute(k, v);
  }
  for (const c of [].concat(children)) if (c) node.append(c);
  return node;
}

const angka = (v, d) => v.toLocaleString("id-ID", { minimumFractionDigits: d, maximumFractionDigits: d });
const pct = (p) => `${angka(p * 100, 1)}%`;
const rambu = (code) => document.querySelector(`#daftar [data-rambu="${code}"]`).cloneNode(true);

function showError(msg) {
  errorBox.textContent = msg;
  errorBox.hidden = !msg;
}

async function setFile(file) {
  if (!file) return;
  const ini = ++pilihanKe;
  const masalah = await periksaFoto(file);
  if (ini !== pilihanKe) return; // sementara itu foto lain sudah dipilih
  showError(masalah);
  if (!masalah) pasangFoto(file);
}

// Diperiksa dulu, supaya file yang salah langsung ditolak dan foto sebelumnya tidak hilang
async function periksaFoto(file) {
  if (!file.type.startsWith("image/") || file.type.includes("svg")) return "File harus berupa gambar (JPG, PNG, atau WEBP).";
  if (file.size > UKURAN_MAKS) return "Ukuran foto maksimal 8 MB.";
  const url = URL.createObjectURL(file);
  const gambar = new Image();
  gambar.src = url;
  try {
    await gambar.decode();
    return "";
  } catch {
    return "Foto tidak bisa dibuka. Coba foto lain berformat JPG, PNG, atau WEBP.";
  } finally {
    URL.revokeObjectURL(url);
  }
}

function pasangFoto(file) {
  permintaan?.abort();
  permintaan = null;
  sibuk(false);
  hasilTerakhir = null;
  sessionStorage.removeItem("hasil");
  currentFile = file;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = URL.createObjectURL(file);
  preview.src = previewUrl;
  preview.hidden = false;
  dropText.hidden = true;
  $("#ganti").hidden = false;
  tampilkanHasil(false); // hasil lama bukan milik foto yang baru
  predictBtn.disabled = document.querySelectorAll('input[name="model"]').length === 0;
}

fileInput.addEventListener("change", () => {
  setFile(fileInput.files[0]);
  fileInput.value = ""; // supaya foto yang sama bisa dipilih lagi
});
document.addEventListener("paste", (e) => setFile(e.clipboardData.files[0]));

// Foto boleh dilepas di mana saja. Tanpa ini, browser membuka fotonya dan halaman ditinggalkan.
document.addEventListener("dragover", (e) => {
  if (!e.dataTransfer.types.includes("Files")) return;
  e.preventDefault();
  dropzone.classList.add("drag");
});
document.addEventListener("dragleave", (e) => { if (!e.relatedTarget) dropzone.classList.remove("drag"); });
document.addEventListener("drop", (e) => {
  if (!e.dataTransfer.types.includes("Files")) return;
  e.preventDefault();
  dropzone.classList.remove("drag");
  setFile(e.dataTransfer.files[0]);
});

function tampilkanHasil(ada) {
  resultsBox.hidden = !ada;
  $("#probabilitas").hidden = !ada;
  $("#daftar").hidden = ada;
}

predictBtn.addEventListener("click", deteksi);

// Hasil yang tampil harus cocok dengan pilihan di sebelah kiri
document.querySelectorAll('input[name="model"], #rhd').forEach((input) =>
  input.addEventListener("change", () => { if (permintaan || !resultsBox.hidden) deteksi(); })
);

async function deteksi() {
  if (!currentFile) return;
  permintaan?.abort();
  const ini = (permintaan = new AbortController());
  const model = document.querySelector('input[name="model"]:checked')?.value;
  const kabar = (teks) => { if (ini === permintaan) predictBtn.textContent = teks; };

  showError("");
  sibuk(true);
  try {
    const data = await prediksi(currentFile, model, $("#rhd").checked, ini.signal, kabar);
    if (ini === permintaan) {
      renderResults(data);
      simpanHasil(data);
    }
  } catch (err) {
    if (ini !== permintaan) return; // sudah diganti permintaan atau foto yang lebih baru
    tampilkanHasil(false);
    showError(err.message);
  } finally {
    if (ini === permintaan) {
      permintaan = null;
      sibuk(false);
    }
  }
}

// Di GitHub Pages model dijalankan di browser (prediksi_browser.js). Kalau web dijalankan lewat app.py, model ada di server.
const prediksi = window.prediksiBrowser || prediksiServer;

async function prediksiServer(file, model, rhd, signal) {
  const form = new FormData();
  form.append("image", file);
  form.append("model", model);
  form.append("rhd", rhd);
  const res = await fetch("/api/predict", { method: "POST", body: form, signal })
    .catch(() => { throw new Error("Server tidak bisa dihubungi. Coba lagi."); });
  const data = await res.json().catch(() => ({})); // halaman error dari server bukan JSON
  if (!res.ok) throw new Error(data.error || "Terjadi kesalahan di server. Coba lagi.");
  return data;
}

function sibuk(ya) {
  predictBtn.disabled = ya;
  predictBtn.textContent = ya ? "Menganalisis foto…" : "Deteksi perilaku";
  $("#result-card").classList.toggle("sibuk", ya);
}

// data = { results: [hasil tiap model], ensemble?: hasil gabungan }
function renderResults({ results, ensemble }, baru = true) {
  const utama = ensemble || results[0];
  // Posisi rambu di daftar, dicatat sebelum daftarnya disembunyikan
  const asal = $("#daftar").hidden ? null : $(`#daftar [data-rambu="${utama.code}"]`).getBoundingClientRect();
  const isi = [
    el("div", { class: "putusan" }, [
      rambu(utama.code),
      el("div", {}, [
        el("h2", { text: utama.label }),
        el("p", { class: "angka", text: `${utama.risk_text}, keyakinan ${pct(utama.confidence)}` }),
        el("p", { class: "saran", text: utama.advice }),
      ]),
    ]),
  ];

  if (utama.uncertain) isi.push(peringatanRagu(utama, results));
  else if (ensemble) isi.push(el("p", { class: "sepakat", text: "Kedua model sepakat dengan tebakan ini." }));

  isi.push(
    el("div", { class: "peta" + (results.length > 1 ? " dua-peta" : "") }, results.map((r) =>
      el("figure", {}, [
        petaGradcam(r),
        el("figcaption", {}, [
          el("b", { text: r.model_name }),
          el("span", { text: `${r.label}, ${pct(r.confidence)}` }),
          el("small", { text: ` (${angka(r.latency_ms, 0)} ms)` }),
        ]),
      ])
    )),
    el("p", { class: "kecil keterangan", text: "Peta Grad-CAM: bagian merah paling memengaruhi tebakan. Tahan gambarnya untuk melihat foto asli." +
      (utama.rhd ? " Mode setir kanan aktif." : "") })
  );
  resultsBox.replaceChildren(...isi);
  renderProbabilitas(ensemble ? [ensemble, ...results] : results);
  tampilkanHasil(true);
  if (!baru) return;
  if (asal) pindahkanRambu(asal);

  // Di HP hasil ada di bawah tombol, jadi halaman digeser ke sana
  const { top } = resultsBox.getBoundingClientRect();
  if (top < 0 || top > innerHeight * 0.6) $("#result-card").scrollIntoView({ block: "start" });
}

// Rambu hasil bergerak dari tempatnya di daftar ke tempat hasil
function pindahkanRambu(asal) {
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  const gambar = resultsBox.querySelector(".putusan .rambu");
  const tujuan = gambar.getBoundingClientRect();
  gambar.animate([
    { transform: `translate(${asal.left - tujuan.left}px, ${asal.top - tujuan.top}px) scale(${asal.width / tujuan.width})` },
    { transform: "none" },
  ], { duration: 600, easing: "cubic-bezier(.2, .7, .2, 1)" });
  resultsBox.querySelectorAll(".putusan > div, .ragu, .sepakat").forEach((n) =>
    n.animate([{ opacity: 0 }, { opacity: 1 }], { duration: 300, delay: 300, fill: "backwards" }));
}

// Peta ditumpuk di atas foto asli. Selama ditekan, petanya disembunyikan.
function petaGradcam(r) {
  const tombol = el("button", { type: "button", class: "tumpuk", "aria-label": `Peta Grad-CAM ${r.model_name}. Tahan untuk melihat foto asli.` }, [
    el("img", { src: previewUrl, alt: "" }),
    el("img", { class: "panas", src: r.gradcam, alt: "" }),
  ]);
  const lihatAsli = (ya) => tombol.classList.toggle("asli", ya);
  tombol.addEventListener("pointerdown", () => lihatAsli(true));
  ["pointerup", "pointerleave", "pointercancel", "blur", "keyup"].forEach((ev) => tombol.addEventListener(ev, () => lihatAsli(false)));
  tombol.addEventListener("keydown", (e) => { if (e.key === " " || e.key === "Enter") lihatAsli(true); });
  tombol.addEventListener("contextmenu", (e) => e.preventDefault()); // tekan lama di HP
  return tombol;
}

// "disagree" = kedua model menebak kelas berbeda, "low" = keyakinan di bawah batas (lihat inference.py)
function peringatanRagu(utama, results) {
  const kedua = `Tebakan kedua: ${utama.second.label}, ${pct(utama.second.prob)}.`;
  let alasan = `Keyakinannya di bawah 50%. ${kedua}`;
  if (utama.uncertain === "disagree") {
    alasan = results.map((r) => `${r.model_name} menebak "${r.label}"`).join(", ") + ".";
    if (window.AKURASI_BEDA) alasan += ` Pada data uji, saat kedua model berbeda begini ensemble hanya benar ${pct(window.AKURASI_BEDA)}.`;
    alasan += ` ${kedua}`;
  }
  return el("div", { class: "ragu" }, [el("b", { text: "Model ragu dengan tebakan ini" }), el("span", { text: alasan })]);
}

// Satu tabel untuk semua model supaya tebakannya bisa dibandingkan per kelas
function renderProbabilitas(daftar) {
  const urut = [...daftar[0].probabilities].sort((x, y) => y.prob - x.prob);
  const head = el("tr", {}, [el("th", { text: "Perilaku" }),
    ...daftar.map((r) => el("th", { text: r.model === "ensemble" ? "Ensemble" : r.model_name }))]);
  const body = urut.map((k) => el("tr", {}, [
    el("th", { scope: "row" }, el("div", { class: "kelas" }, [rambu(k.code), el("span", { text: k.label })])),
    ...daftar.map((r) => {
      const p = r.probabilities.find((q) => q.code === k.code).prob;
      return el("td", { class: r.code === k.code ? "best" : "" },
        el("div", { class: "sel" }, [el("i", { style: `--p:${(p * 100).toFixed(1)}%` }), el("span", { text: pct(p) })]));
    }),
  ]));
  const tabel = el("table", {}, [el("thead", {}, head), el("tbody", {}, body)]);
  $("#tabel-prob").replaceChildren(tabel);

  // Tabelnya sering di luar layar, jadi batangnya baru tumbuh saat terlihat
  const pengamat = new IntersectionObserver(([t]) => {
    if (!t.isIntersecting) return;
    tabel.classList.add("terlihat");
    pengamat.disconnect();
  }, { threshold: 0.2 });
  pengamat.observe(tabel);
}

// Hasil terakhir disimpan di tab ini, supaya tidak hilang saat membuka halaman Analisis lalu kembali
async function simpanHasil(data) {
  const file = currentFile;
  hasilTerakhir = data;
  try {
    const foto = await bacaDataUrl(await kecilkan(file));
    if (hasilTerakhir === data) sessionStorage.setItem("hasil", JSON.stringify({ data, foto }));
  } catch {
    sessionStorage.removeItem("hasil"); // penyimpanan penuh
  }
}

function bacaDataUrl(blob) {
  return new Promise((selesai, gagal) => {
    const pembaca = new FileReader();
    pembaca.onload = () => selesai(pembaca.result);
    pembaca.onerror = gagal;
    pembaca.readAsDataURL(blob);
  });
}

// sessionStorage hanya muat sekitar 5 MB, jadi foto besar dari HP dikecilkan dulu
async function kecilkan(file) {
  if (file.size < 1.5e6) return file;
  const gambar = await createImageBitmap(file);
  const skala = Math.min(1, 1600 / Math.max(gambar.width, gambar.height));
  const kanvas = new OffscreenCanvas(Math.round(gambar.width * skala), Math.round(gambar.height * skala));
  kanvas.getContext("2d").drawImage(gambar, 0, 0, kanvas.width, kanvas.height);
  return kanvas.convertToBlob({ type: "image/jpeg", quality: 0.92 });
}

function dariDataUrl(url) {
  const [awal, isi] = url.split(",");
  return new Blob([Uint8Array.from(atob(isi), (c) => c.charCodeAt(0))], { type: awal.slice(5, awal.indexOf(";")) });
}

function pulihkanHasil() {
  const simpanan = sessionStorage.getItem("hasil");
  if (!simpanan) return;
  if (performance.getEntriesByType("navigation")[0]?.type === "reload") { // refresh = mulai dari awal
    sessionStorage.removeItem("hasil");
    return;
  }
  const { data, foto } = JSON.parse(simpanan);
  pasangFoto(dariDataUrl(foto));
  sessionStorage.setItem("hasil", simpanan); // tadi dihapus oleh pasangFoto
  const utama = data.ensemble || data.results[0];
  const pilihan = document.querySelector(`input[name="model"][value="${utama.model}"]`);
  if (pilihan) pilihan.checked = true;
  $("#rhd").checked = utama.rhd;
  renderResults(data, false);
}
pulihkanHasil();
