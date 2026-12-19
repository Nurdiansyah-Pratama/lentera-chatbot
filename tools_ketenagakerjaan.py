"""
Modul Function Calling (Tool Use) untuk Chatbot Lentera.
Menyediakan 4 kalkulator ketenagakerjaan resmi sesuai regulasi Indonesia:
1. hitung_upah_lembur (PP No. 35 Tahun 2021)
2. hitung_kompensasi_pkwt (Pasal 15-17 PP No. 35 Tahun 2021)
3. hitung_thr_keagamaan (Permenaker No. 6 Tahun 2016)
4. hitung_pesangon_phk (Pasal 40-59 PP No. 35 Tahun 2021)
"""
from __future__ import annotations

import json
from langchain_core.tools import tool


def _fmt_rp(amount: float) -> str:
    return f"Rp {amount:,.0f}".replace(",", ".")


@tool
def hitung_upah_lembur(
    upah_bulanan: float,
    jam_lembur: float,
    jenis_hari: str = "hari_kerja",
    skema_kerja: int = 5,
) -> str:
    """Menghitung upah kerja lembur resmi di Indonesia sesuai PP No. 35 Tahun 2021 (rumus 1/173 x upah sebulan).

    Args:
        upah_bulanan: Total upah pokok + tunjangan tetap per bulan dalam Rupiah (misal 6000000).
        jam_lembur: Jumlah jam lembur yang dikerjakan (misal 3 atau 5.5).
        jenis_hari: 'hari_kerja' untuk hari kerja biasa, atau 'hari_libur' untuk hari istirahat mingguan/libur resmi.
        skema_kerja: 5 untuk skema 5 hari kerja/minggu, atau 6 untuk skema 6 hari kerja/minggu.
    """
    if upah_bulanan <= 0 or jam_lembur <= 0:
        return json.dumps({"error": "Upah bulanan dan jam lembur harus lebih besar dari 0."}, ensure_ascii=False)

    upah_sejam = upah_bulanan / 173.0
    hari = jenis_hari.strip().lower()
    skema = 6 if skema_kerja == 6 else 5

    rincian: list[str] = []
    total_pengali = 0.0
    sisa = float(jam_lembur)

    if hari in {"hari_libur", "libur", "istirahat", "akhir_pekan", "minggu"}:
        label_hari = f"Hari Istirahat Mingguan / Libur Resmi (Skema {skema} hari kerja)"
        batas_2x = 7.0 if skema == 6 else 8.0
        # Tahap 1: 2x
        j1 = min(sisa, batas_2x)
        if j1 > 0:
            total_pengali += j1 * 2.0
            rincian.append(f"Jam ke-1 s.d. ke-{int(batas_2x)} ({j1:g} jam × 2) = {j1 * 2.0:g} × upah sejam")
            sisa -= j1
        # Tahap 2: 3x (1 jam berikutnya)
        j2 = min(sisa, 1.0)
        if j2 > 0:
            total_pengali += j2 * 3.0
            rincian.append(f"Jam ke-{int(batas_2x) + 1} ({j2:g} jam × 3) = {j2 * 3.0:g} × upah sejam")
            sisa -= j2
        # Tahap 3: 4x (sisa jam berikutnya)
        if sisa > 0:
            total_pengali += sisa * 4.0
            rincian.append(f"Jam berikutnya ({sisa:g} jam × 4) = {sisa * 4.0:g} × upah sejam")
        catatan_batas = "Pastikan tetap ada waktu istirahat secukupnya sesuai PP No. 35/2021."
    else:
        label_hari = "Hari Kerja Biasa"
        j1 = min(sisa, 1.0)
        if j1 > 0:
            total_pengali += j1 * 1.5
            rincian.append(f"Jam ke-1 ({j1:g} jam × 1,5) = {j1 * 1.5:g} × upah sejam")
            sisa -= j1
        if sisa > 0:
            total_pengali += sisa * 2.0
            rincian.append(f"Jam ke-2 dst. ({sisa:g} jam × 2) = {sisa * 2.0:g} × upah sejam")
        catatan_batas = (
            "Peringatan: Batas maksimal lembur pada hari kerja adalah 4 jam/hari dan 18 jam/minggu (Pasal 26 PP 35/2021)."
            if jam_lembur > 4
            else "Durasi masih dalam batas maksimal lembur harian (maks. 4 jam/hari)."
        )

    total_upah_lembur = total_pengali * upah_sejam
    hak_makan = (
        "Berhak mendapat makanan dan minuman minimal 1.400 kkal (karena lembur >= 4 jam)."
        if jam_lembur >= 4
        else "Lembur di bawah 4 jam (kewajiban makan 1.400 kkal berlaku mulai 4 jam lembur)."
    )

    return json.dumps(
        {
            "dasar_hukum": "Pasal 26–34 PP No. 35 Tahun 2021",
            "jenis_hari": label_hari,
            "upah_bulanan": _fmt_rp(upah_bulanan),
            "upah_sejam_1_per_173": _fmt_rp(upah_sejam),
            "jam_lembur": jam_lembur,
            "rincian_pengali": rincian,
            "total_pengali": round(total_pengali, 2),
            "total_upah_lembur": _fmt_rp(total_upah_lembur),
            "catatan_batas": catatan_batas,
            "hak_makan_minum": hak_makan,
        },
        ensure_ascii=False,
    )


@tool
def hitung_kompensasi_pkwt(upah_bulanan: float, masa_kerja_bulan: float) -> str:
    """Menghitung uang kompensasi akhir kontrak PKWT sesuai Pasal 15-17 PP No. 35 Tahun 2021.

    Args:
        upah_bulanan: Upah bulanan (upah pokok + tunjangan tetap) dalam Rupiah.
        masa_kerja_bulan: Lama masa kerja PKWT yang telah dijalani dalam satuan bulan (misal 6, 8, 12, atau 18).
    """
    if upah_bulanan <= 0 or masa_kerja_bulan < 0:
        return json.dumps({"error": "Upah bulanan harus > 0 dan masa kerja tidak boleh negatif."}, ensure_ascii=False)

    if masa_kerja_bulan < 1:
        return json.dumps(
            {
                "dasar_hukum": "Pasal 15 ayat (3) PP No. 35 Tahun 2021",
                "status_hak": "Belum berhak uang kompensasi (syarat minimal masa kerja 1 bulan terus-menerus).",
                "total_kompensasi": _fmt_rp(0),
            },
            ensure_ascii=False,
        )

    kompensasi = (masa_kerja_bulan / 12.0) * upah_bulanan
    return json.dumps(
        {
            "dasar_hukum": "Pasal 15–17 PP No. 35 Tahun 2021",
            "upah_bulanan": _fmt_rp(upah_bulanan),
            "masa_kerja_bulan": masa_kerja_bulan,
            "rumus": f"({masa_kerja_bulan:g} / 12) × {_fmt_rp(upah_bulanan)}",
            "total_kompensasi": _fmt_rp(kompensasi),
            "catatan": "Wajib dibayarkan pengusaha saat berakhirnya jangka waktu PKWT (atau proporsional jika diakhiri lebih awal).",
        },
        ensure_ascii=False,
    )


@tool
def hitung_thr_keagamaan(upah_bulanan: float, masa_kerja_bulan: float) -> str:
    """Menghitung besaran Tunjangan Hari Raya (THR) Keagamaan sesuai Permenaker No. 6 Tahun 2016.

    Args:
        upah_bulanan: Upah bulanan (upah pokok + tunjangan tetap) dalam Rupiah.
        masa_kerja_bulan: Lama masa kerja terus-menerus dalam satuan bulan (misal 5 atau 14).
    """
    if upah_bulanan <= 0 or masa_kerja_bulan < 0:
        return json.dumps({"error": "Upah bulanan harus > 0 dan masa kerja tidak boleh negatif."}, ensure_ascii=False)

    if masa_kerja_bulan < 1:
        return json.dumps(
            {
                "dasar_hukum": "Permenaker No. 6 Tahun 2016",
                "status_hak": "Belum berhak THR Keagamaan (syarat minimal masa kerja 1 bulan terus-menerus).",
                "total_thr": _fmt_rp(0),
            },
            ensure_ascii=False,
        )

    if masa_kerja_bulan >= 12:
        thr = upah_bulanan
        kategori = "Penuh (masa kerja >= 12 bulan)"
        rumus = f"1 × {_fmt_rp(upah_bulanan)}"
    else:
        thr = (masa_kerja_bulan / 12.0) * upah_bulanan
        kategori = "Proporsional (masa kerja 1 s.d. < 12 bulan)"
        rumus = f"({masa_kerja_bulan:g} / 12) × {_fmt_rp(upah_bulanan)}"

    return json.dumps(
        {
            "dasar_hukum": "Permenaker No. 6 Tahun 2016",
            "kategori": kategori,
            "upah_bulanan": _fmt_rp(upah_bulanan),
            "masa_kerja_bulan": masa_kerja_bulan,
            "rumus": rumus,
            "total_thr": _fmt_rp(thr),
            "batas_pembayaran": "Wajib dibayarkan penuh (tidak dicicil) paling lambat 7 hari sebelum hari raya keagamaan (H-7).",
        },
        ensure_ascii=False,
    )


@tool
def hitung_pesangon_phk(
    upah_bulanan: float,
    masa_kerja_tahun: float,
    alasan_phk: str = "efisiensi_mencegah_kerugian",
) -> str:
    """Menghitung estimasi Uang Pesangon (UP) dan Uang Penghargaan Masa Kerja (UPMK) untuk pekerja tetap (PKWTT) sesuai Pasal 40-59 PP No. 35 Tahun 2021.

    Args:
        upah_bulanan: Upah bulanan (upah pokok + tunjangan tetap) dalam Rupiah.
        masa_kerja_tahun: Lama masa kerja dalam satuan tahun (misal 2.5, 4, atau 10).
        alasan_phk: Pilihan alasan: 'efisiensi_mencegah_kerugian', 'efisiensi_kerugian', 'pensiun', 'meninggal_dunia', 'sakit_berkepanjangan', 'pelanggaran_sp', atau 'resign'.
    """
    if upah_bulanan <= 0 or masa_kerja_tahun < 0:
        return json.dumps({"error": "Upah bulanan harus > 0 dan masa kerja tidak boleh negatif."}, ensure_ascii=False)

    # Tabel Uang Pesangon (UP) dasar — Pasal 40 ayat (2) PP 35/2021
    if masa_kerja_tahun < 1:
        up_bulan = 1
    elif masa_kerja_tahun < 2:
        up_bulan = 2
    elif masa_kerja_tahun < 3:
        up_bulan = 3
    elif masa_kerja_tahun < 4:
        up_bulan = 4
    elif masa_kerja_tahun < 5:
        up_bulan = 5
    elif masa_kerja_tahun < 6:
        up_bulan = 6
    elif masa_kerja_tahun < 7:
        up_bulan = 7
    elif masa_kerja_tahun < 8:
        up_bulan = 8
    else:
        up_bulan = 9

    # Tabel UPMK dasar — Pasal 40 ayat (3) PP 35/2021
    if masa_kerja_tahun < 3:
        upmk_bulan = 0
    elif masa_kerja_tahun < 6:
        upmk_bulan = 2
    elif masa_kerja_tahun < 9:
        upmk_bulan = 3
    elif masa_kerja_tahun < 12:
        upmk_bulan = 4
    elif masa_kerja_tahun < 15:
        upmk_bulan = 5
    elif masa_kerja_tahun < 18:
        upmk_bulan = 6
    elif masa_kerja_tahun < 21:
        upmk_bulan = 7
    elif masa_kerja_tahun < 24:
        upmk_bulan = 8
    else:
        upmk_bulan = 10

    # Faktor pengali berdasarkan alasan PHK (PP No. 35/2021)
    faktor_map = {
        "efisiensi_mencegah_kerugian": (1.0, 1.0, "Efisiensi untuk mencegah kerugian (Pasal 43 ayat 2)"),
        "efisiensi_kerugian": (0.5, 1.0, "Efisiensi karena perusahaan mengalami kerugian (Pasal 43 ayat 1)"),
        "pensiun": (1.75, 1.0, "Memasuki usia pensiun (Pasal 56)"),
        "meninggal_dunia": (2.0, 1.0, "Pekerja meninggal dunia (Pasal 57)"),
        "sakit_berkepanjangan": (2.0, 1.0, "Sakit berkepanjangan / cacat akibat kecelakaan kerja > 12 bulan (Pasal 55)"),
        "pelanggaran_sp": (0.5, 1.0, "Pelanggaran perjanjian kerja setelah SP1-SP3 (Pasal 52 ayat 1)"),
        "resign": (0.0, 0.0, "Pengunduran diri atas kemauan sendiri (Pasal 50 — hanya berhak UPH & Uang Pisah)"),
    }
    key = alasan_phk.strip().lower()
    pengali_up, pengali_upmk, label_alasan = faktor_map.get(
        key,
        (1.0, 1.0, f"Alasan umum ({alasan_phk}) — menggunakan acuan standar 1× UP + 1× UPMK"),
    )

    nilai_up = up_bulan * pengali_up * upah_bulanan
    nilai_upmk = upmk_bulan * pengali_upmk * upah_bulanan
    total = nilai_up + nilai_upmk

    return json.dumps(
        {
            "dasar_hukum": "Pasal 40–59 PP No. 35 Tahun 2021",
            "alasan_phk": label_alasan,
            "upah_bulanan": _fmt_rp(upah_bulanan),
            "masa_kerja_tahun": masa_kerja_tahun,
            "up_dasar_bulan": up_bulan,
            "pengali_up": pengali_up,
            "uang_pesangon_up": _fmt_rp(nilai_up),
            "upmk_dasar_bulan": upmk_bulan,
            "pengali_upmk": pengali_upmk,
            "uang_penghargaan_upmk": _fmt_rp(nilai_upmk),
            "total_estimasi_up_plus_upmk": _fmt_rp(total),
            "catatan_uph": "Belum termasuk Uang Penggantian Hak / UPH (sisa cuti tahunan yang belum gugur, ongkos pulang, dll.) serta Uang Pisah jika resign.",
        },
        ensure_ascii=False,
    )


ALL_KETENAGAKERJAAN_TOOLS = [
    hitung_upah_lembur,
    hitung_kompensasi_pkwt,
    hitung_thr_keagamaan,
    hitung_pesangon_phk,
]

TOOL_MAP = {t.name: t for t in ALL_KETENAGAKERJAAN_TOOLS}
