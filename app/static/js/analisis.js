// Matriks ensemble: kotak yang ditunjuk, diketuk, atau dipilih dengan tombol panah dijelaskan di atasnya
const tabel = document.querySelector(".kotak");

if (tabel) {
  const kotak = [...tabel.tBodies[0].rows].map((tr) => [...tr.querySelectorAll("td")]);
  const kolom = tabel.tHead.querySelectorAll("th");
  const penjelas = document.querySelector("#isi-kotak");
  let aktif = null;

  const tandai = (td, ya) => {
    td.classList.toggle("aktif", ya);
    td.tabIndex = ya ? 0 : -1;
    td.parentNode.cells[0].classList.toggle("nyala", ya);
    kolom[td.cellIndex - 1].classList.toggle("nyala", ya);
  };
  const pilih = (td) => {
    if (!td || td === aktif) return;
    if (aktif) tandai(aktif, false);
    tandai(td, true);
    aktif = td;
    penjelas.textContent = td.getAttribute("aria-label");
  };

  ["pointerover", "click", "focusin"].forEach((ev) =>
    tabel.addEventListener(ev, (e) => pilih(e.target.closest("tbody td"))));
  tabel.addEventListener("keydown", (e) => {
    const arah = { ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] }[e.key];
    if (!arah) return;
    e.preventDefault();
    const tujuan = kotak[aktif.parentNode.sectionRowIndex + arah[0]]?.[aktif.cellIndex - 1 + arah[1]];
    pilih(tujuan);
    tujuan?.focus();
  });
  pilih(tabel.querySelector("[data-awal]"));
}
