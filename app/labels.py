"""Informasi 10 kelas State Farm (urutan c0..c9 = urutan output model)."""

CLASSES = [
    {"code": "c0", "label": "Mengemudi dengan aman", "risk": "aman",
     "advice": "Pertahankan: dua tangan di setir dan pandangan ke jalan."},
    {"code": "c1", "label": "Mengetik di HP (tangan kanan)", "risk": "bahaya",
     "advice": "Menepi dulu sebelum membalas pesan."},
    {"code": "c2", "label": "Menelepon (tangan kanan)", "risk": "bahaya",
     "advice": "Pakai handsfree atau menepi saat menerima telepon."},
    {"code": "c3", "label": "Mengetik di HP (tangan kiri)", "risk": "bahaya",
     "advice": "Menepi dulu sebelum membalas pesan."},
    {"code": "c4", "label": "Menelepon (tangan kiri)", "risk": "bahaya",
     "advice": "Pakai handsfree atau menepi saat menerima telepon."},
    {"code": "c5", "label": "Mengoperasikan radio/audio", "risk": "waspada",
     "advice": "Atur musik atau navigasi sebelum mulai jalan."},
    {"code": "c6", "label": "Minum", "risk": "waspada",
     "advice": "Minum saat berhenti, misalnya di lampu merah atau rest area."},
    {"code": "c7", "label": "Meraih barang di belakang", "risk": "bahaya",
     "advice": "Taruh barang penting dalam jangkauan sebelum berangkat."},
    {"code": "c8", "label": "Merapikan rambut / berdandan", "risk": "waspada",
     "advice": "Rapikan diri sebelum berangkat, bukan saat menyetir."},
    {"code": "c9", "label": "Mengobrol dengan penumpang", "risk": "waspada",
     "advice": "Boleh mengobrol, tapi tetap lihat ke jalan, jangan menoleh."},
]

RISK_TEXT = {
    "aman": "Aman",
    "waspada": "Waspada",
    "bahaya": "Bahaya",
}

# Mode mobil setir kanan: gambar dibalik horizontal, lalu label kiri<->kanan ditukar.
# Indeks: c1 (ketik kanan) <-> c3 (ketik kiri), c2 (telepon kanan) <-> c4 (telepon kiri).
MIRROR_SWAP = {1: 3, 3: 1, 2: 4, 4: 2}
