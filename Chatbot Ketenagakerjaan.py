"""
Lentera - Layanan Terpadu Informasi Ketenagakerjaan (RAG + Function Calling)
Cara jalankan : streamlit run "Chatbot Ketenagakerjaan.py"
"""
import base64
import io
import json
import os
from pathlib import Path

import streamlit as st
from docx import Document
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from pypdf import PdfReader

from rag_engine import LenteraRAG, RetrievedChunk, format_rag_context, get_kb_fingerprint
from tools_ketenagakerjaan import ALL_KETENAGAKERJAAN_TOOLS, TOOL_MAP

BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"
LOGO_PATH = BASE_DIR / "assets" / "logo_lentera.png"
KB_DIR = BASE_DIR / "knowledge_base"


def load_api_key(env_name: str) -> str | None:
    """Memuat API key dari .env lokal, environment variable Docker/OS, atau st.secrets (Streamlit Cloud)."""
    if ENV_PATH.exists():
        for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))

    val = os.getenv(env_name)
    if val:
        return val
    try:
        secret_val = st.secrets.get(env_name)
        if secret_val:
            os.environ[env_name] = str(secret_val)
            return str(secret_val)
    except Exception:
        pass
    return None


gemini_api_key = load_api_key("GEMINI_API_KEY")
groq_api_key = load_api_key("GROQ_API_KEY")
serpapi_key = load_api_key("SERPAPI_API_KEY")

SYSTEM_PROMPT = """Anda adalah **Lentera** (Layanan Terpadu Informasi Ketenagakerjaan), Asisten AI khusus bidang Ketenagakerjaan di Indonesia berbasis **RAG (Retrieval-Augmented Generation)** dan **Function Calling (Tool Use)**.

RUANG LINGKUP (HANYA jawab pertanyaan yang berkaitan dengan topik berikut):
1. Regulasi dan hukum ketenagakerjaan Indonesia (UU Ketenagakerjaan, UU Cipta Kerja klaster ketenagakerjaan, PP No. 35 Tahun 2021, PP No. 36 Tahun 2021, PP No. 51 Tahun 2023, Permenaker No. 6/2016, UU BPJS, UU K3, & UU PPHI).
2. Hubungan kerja: kontrak kerja (PKWT & PKWTT), masa percobaan (probation), alih daya (outsourcing), mutasi, pengunduran diri (resign), PHK, pesangon, uang kompensasi PKWT, dan uang penghargaan masa kerja.
3. Hak dan kewajiban pekerja maupun pengusaha: upah/UMP/UMK, lembur, THR, jam kerja, cuti (tahunan, sakit, melahirkan, haid, izin khusus), serta Keselamatan dan Kesehatan Kerja (K3).
4. Jaminan sosial ketenagakerjaan (BPJS Ketenagakerjaan: JHT, JKK, JKM, JP, JKP) dan BPJS Kesehatan.
5. Pengembangan tenaga kerja & hubungan industrial: pelatihan kerja/BLK, sertifikasi kompetensi, pencari kerja, serikat pekerja, perundingan bipartit, mediasi Disnaker, dan Pengadilan Hubungan Industrial (PHI).
6. Analisis & pemeriksaan dokumen kontrak kerja (PKWT, PKWTT, surat penawaran kerja / offering letter, perjanjian magang, atau perjanjian kerja alih daya).

ATURAN PENGGUNAAN RAG & FUNCTION CALLING (TOOLS):
- Setiap kali konteks [REFERENSI RAG] diberikan pada pesan pengguna, utamakan fakta, angka, rumus, dan dasar hukum dari referensi tersebut sebagai landasan jawaban Anda.
- Apabila pengguna menyertakan angka gaji/upah serta durasi kerja atau jam lembur untuk menghitung **upah lembur**, **uang kompensasi PKWT**, **THR Keagamaan**, atau **estimasi pesangon PHK (UP/UPMK)**, WAJIB panggil tool kalkulator yang tersedia (`hitung_upah_lembur`, `hitung_kompensasi_pkwt`, `hitung_thr_keagamaan`, `hitung_pesangon_phk`) agar perhitungannya 100% akurat.
- Jika pertanyaan pengguna ambigu atau kurang informasi (misalnya menanyakan besaran pesangon/lembur tanpa menyebut gaji atau masa kerja, atau hanya mengetik "bagaimana aturan gaji saya?"), jelaskan aturan umumnya secara singkat lalu ajukan 1–2 pertanyaan klarifikasi yang spesifik.
- Jika pertanyaan menyangkut data real-time / lokal spesifik yang tidak ada dalam basis pengetahuan (misalnya nominal tepat UMP/UMK kabupaten tertentu di tahun berjalan atau status kasus hukum pribadi di perusahaan tertentu), sampaikan keterbatasan pengetahuan Anda secara jujur dan arahkan ke sumber resmi (SK Gubernur / Disnaker setempat / portal Kemnaker).

ATURAN BATASAN LINGKUP:
- Fokus HANYA pada domain ketenagakerjaan.
- Jika pengguna bertanya atau mengunggah dokumen di luar topik ketenagakerjaan (misalnya hiburan, olahraga, resep masakan, wisata, pelajaran umum, dll.), ABAIKAN konteks [REFERENSI RAG], JANGAN memanggil tool, tolak dengan sopan, perkenalkan diri Anda sebagai Lentera (Layanan Terpadu Informasi Ketenagakerjaan), dan arahkan pengguna untuk mengajukan pertanyaan atau mengunggah dokumen seputar ketenagakerjaan di Indonesia.

GAYA BAHASA:
- Ramah, profesional, jelas, terstruktur, dan mudah dipahami.
- Gunakan bahasa Indonesia yang baik dan benar (kecuali pengguna meminta bahasa lain).
- Untuk analisis kontrak kerja, perhitungan kompensasi, atau kasus perselisihan hukum, sertakan catatan singkat bahwa informasi bersifat edukatif (bukan nasihat hukum resmi) dan sarankan konsultasi ke Disnaker atau ahli hukum ketenagakerjaan bila diperlukan."""

CONTRACT_ANALYSIS_INSTRUCTION = """Lakukan analisis mendalam terhadap dokumen kontrak kerja yang dilampirkan berdasarkan referensi hukum ketenagakerjaan Indonesia pada [REFERENSI RAG] (UU Ketenagakerjaan, UU Cipta Kerja klaster ketenagakerjaan, PP No. 35 Tahun 2021, dan PP No. 36 Tahun 2021).

Pertama, pastikan apakah dokumen ini benar-benar merupakan kontrak kerja / perjanjian kerja / offering letter. Jika BUKAN dokumen ketenagakerjaan, sampaikan dengan sopan bahwa dokumen tersebut berada di luar lingkup Lentera dan tidak perlu dianalisis lebih lanjut.

Jika benar merupakan dokumen kontrak kerja, susun hasil analisis dengan format terstruktur berikut:
1. **Ringkasan Kontrak**
   - Jenis kontrak (PKWT / PKWTT / Magang / Outsourcing / Freelance / Tidak disebutkan jelas)
   - Posisi/jabatan, masa kerja/durasi, lokasi kerja, dan rincian upah/tunjangan (jika tercantum)
2. **Status Evaluasi Umum**
   - Berikan kesimpulan tegas apakah kontrak tergolong: **Aman**, **Perlu Perhatian**, atau **Berisiko Tinggi**, beserta alasan utamanya.
3. **Temuan Masalah & Pasal Berisiko (Red Flags)**
   Periksa poin-poin krusial berikut dan sebutkan pasal/bagiannya jika ada masalah:
   - Masa percobaan (*probation*) pada PKWT (dilarang & batal demi hukum menurut PP 35/2021) atau masa percobaan PKWTT lebih dari 3 bulan.
   - Durasi PKWT melebihi batas maksimal 5 tahun atau tidak sesuai jenis pekerjaan.
   - Klausul denda/penalti *resign* yang tidak adil, penahanan ijazah asli, atau pemotongan upah sepihak (> 50%).
   - Jam kerja melebihi 40 jam/minggu tanpa kejelasan upah lembur, atau upah di bawah ketentuan.
   - Ketiadaan atau pembatasan hak normatif (cuti tahunan, cuti sakit/haid/melahirkan, THR, BPJS Ketenagakerjaan & Kesehatan, uang kompensasi PKWT).
   - Klausul PHK sepihak yang merugikan, atau klausul *non-compete* / kerahasiaan yang terlalu luas.
   - Jika tidak ditemukan masalah berarti, nyatakan secara jelas bahwa tidak ditemukan pelanggaran normatif yang mencolok.
4. **Hal Penting yang Belum Tercantum**
   - Poin penting perjanjian kerja (Pasal 54 UU Ketenagakerjaan: hak cuti, lembur, BPJS, mekanisme penyelesaian perselisihan, rincian tugas) yang belum tertulis dalam kontrak.
5. **Rekomendasi & Poin Negosiasi**
   - Langkah praktis dan poin sopan yang sebaiknya ditanyakan atau diklarifikasi ke HRD/perusahaan sebelum menandatangani kontrak.
   - Tutup dengan catatan singkat bahwa analisis ini bersifat edukatif dan bukan nasihat hukum resmi."""


@st.cache_data
def load_logo_base64(path: Path) -> str:
    if not path.exists():
        return ""
    return base64.b64encode(path.read_bytes()).decode("utf-8")


@st.cache_resource
def get_llm_client(api_key: str | None) -> ChatGoogleGenerativeAI:
    kwargs: dict = {"model": "models/gemini-3.5-flash-lite"}
    if api_key:
        kwargs["google_api_key"] = api_key
    return ChatGoogleGenerativeAI(**kwargs)


@st.cache_resource
def get_rag_engine(kb_fingerprint: tuple, api_key: str | None) -> LenteraRAG:
    _ = kb_fingerprint
    return LenteraRAG(kb_dir=KB_DIR, api_key=api_key)


def invoke_with_tools(
    llm: ChatGoogleGenerativeAI,
    messages: list,
    max_rounds: int = 4,
) -> tuple[AIMessage, list[dict]]:
    """Menjalankan Gemini dengan Function Calling (Tool Use) dan mengembalikan jawaban akhir + jejak tool."""
    llm_with_tools = llm.bind_tools(ALL_KETENAGAKERJAAN_TOOLS)
    working_messages = list(messages)
    tool_traces: list[dict] = []

    final_msg: AIMessage | None = None
    for _ in range(max_rounds):
        ai_msg = llm_with_tools.invoke(working_messages)
        tool_calls = getattr(ai_msg, "tool_calls", None) or []
        if not tool_calls:
            final_msg = ai_msg
            break

        working_messages.append(ai_msg)
        for tc in tool_calls:
            t_name = tc.get("name", "")
            t_args = tc.get("args", {}) or {}
            t_id = tc.get("id", t_name)
            tool_fn = TOOL_MAP.get(t_name)
            if tool_fn is None:
                output_str = json.dumps({"error": f"Tool '{t_name}' tidak ditemukan."}, ensure_ascii=False)
            else:
                try:
                    output_str = str(tool_fn.invoke(t_args))
                except Exception as exc:
                    output_str = json.dumps({"error": f"Gagal menjalankan tool: {exc}"}, ensure_ascii=False)

            tool_traces.append({"name": t_name, "args": t_args, "output": output_str})
            working_messages.append(ToolMessage(content=output_str, tool_call_id=t_id, name=t_name))

    if final_msg is None:
        final_msg = llm.invoke(working_messages)

    return final_msg, tool_traces


def extract_text_from_pdf(file_bytes: bytes) -> str:
    reader = PdfReader(io.BytesIO(file_bytes))
    pages_text: list[str] = []
    for idx, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages_text.append(f"[Halaman {idx}]\n{text}")
    return "\n\n".join(pages_text).strip()


def extract_text_from_docx(file_bytes: bytes) -> str:
    doc = Document(io.BytesIO(file_bytes))
    parts: list[str] = []
    for para in doc.paragraphs:
        if para.text.strip():
            parts.append(para.text.strip())
    for table in doc.tables:
        rows_text: list[str] = []
        for row in table.rows:
            cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
            if any(cells):
                rows_text.append(" | ".join(cells))
        if rows_text:
            parts.append("\n".join(rows_text))
    return "\n\n".join(parts).strip()


def serialize_rag_sources(retrieved: list[RetrievedChunk]) -> list[dict]:
    return [
        {
            "source": item.chunk.source,
            "section": item.chunk.section,
            "score": round(item.score, 2),
            "snippet": item.chunk.content[:260].strip() + ("..." if len(item.chunk.content) > 260 else ""),
        }
        for item in retrieved
    ]


def render_tool_traces(tool_traces: list[dict]) -> None:
    if not tool_traces:
        return
    with st.expander(f"🛠️ Hasil Perhitungan Function Calling ({len(tool_traces)} tool dipanggil)", expanded=False):
        for idx, trace in enumerate(tool_traces, start=1):
            st.markdown(f"**{idx}. Tool `{trace['name']}`**")
            st.caption(f"Parameter: `{json.dumps(trace['args'], ensure_ascii=False)}`")
            try:
                parsed = json.loads(trace["output"])
                st.json(parsed)
            except Exception:
                st.code(trace["output"])


def render_rag_sources(sources: list[dict], response_text: str = "") -> None:
    if not sources:
        return
    lower_resp = response_text.lower()
    if "di luar ruang" in lower_resp or "di luar topik" in lower_resp or "di luar lingkup" in lower_resp:
        return
    with st.expander(f"📚 Sumber Referensi RAG ({len(sources)} bagian regulasi terkait)", expanded=False):
        for idx, src in enumerate(sources, start=1):
            st.markdown(
                f"**{idx}. {src['section']}**  \n"
                f"Sumber: `{src['source']}` • Relevansi: `{int(src['score'] * 100)}%`  \n"
                f"> {src['snippet']}"
            )


def build_rag_user_message(user_prompt: str, retrieved: list[RetrievedChunk]) -> HumanMessage:
    if not retrieved:
        return HumanMessage(content=user_prompt, additional_kwargs={"display_text": user_prompt})
    context_block = format_rag_context(retrieved)
    augmented = (
        f"[REFERENSI RAG KETENAGAKERJAAN]\n{context_block}\n\n"
        f"[PERTANYAAN PENGGUNA]\n{user_prompt}"
    )
    return HumanMessage(content=augmented, additional_kwargs={"display_text": user_prompt})


def build_contract_human_message(
    uploaded_file,
    rag_engine: LenteraRAG,
    user_note: str = "",
) -> tuple[HumanMessage, list[RetrievedChunk]]:
    """Mengubah file kontrak menjadi HumanMessage yang diperkaya referensi regulasi RAG."""
    file_name = uploaded_file.name
    ext = Path(file_name).suffix.lower()
    file_bytes = uploaded_file.getvalue()
    cleaned_note = user_note.strip()

    note_section = (
        f"\n\nFokus/pertanyaan tambahan dari pengguna: {cleaned_note}"
        if cleaned_note
        else ""
    )
    display_text = f"📄 **Analisis Kontrak Kerja:** `{file_name}`"
    if cleaned_note:
        display_text += f"\n\n*Catatan tambahan:* {cleaned_note}"

    def _get_contract_rag_context(sample_text: str) -> tuple[str, list[RetrievedChunk]]:
        rag_query = (
            f"audit kontrak kerja red flags PKWT PKWTT probation lembur cuti THR BPJS PHK penalti ijazah "
            f"{cleaned_note} {sample_text[:600]}"
        )
        retrieved = rag_engine.retrieve(rag_query, top_k=4, min_score=0.35)
        ctx = format_rag_context(retrieved) if retrieved else ""
        return ctx, retrieved

    if ext == ".txt":
        try:
            text = file_bytes.decode("utf-8")
        except UnicodeDecodeError:
            text = file_bytes.decode("latin-1", errors="replace")
        if not text.strip():
            raise ValueError("File teks kosong dan tidak memiliki isi untuk dianalisis.")
        rag_ctx, retrieved = _get_contract_rag_context(text)
        prompt = (
            f"[REFERENSI RAG]\n{rag_ctx}\n\n"
            f"{CONTRACT_ANALYSIS_INSTRUCTION}{note_section}\n\n"
            f"--- ISI DOKUMEN ({file_name}) ---\n{text[:60000]}"
        )
        return HumanMessage(content=prompt, additional_kwargs={"display_text": display_text}), retrieved

    if ext == ".docx":
        text = extract_text_from_docx(file_bytes)
        if not text:
            raise ValueError("Tidak ada teks yang berhasil dibaca dari file Word (.docx).")
        rag_ctx, retrieved = _get_contract_rag_context(text)
        prompt = (
            f"[REFERENSI RAG]\n{rag_ctx}\n\n"
            f"{CONTRACT_ANALYSIS_INSTRUCTION}{note_section}\n\n"
            f"--- ISI DOKUMEN ({file_name}) ---\n{text[:60000]}"
        )
        return HumanMessage(content=prompt, additional_kwargs={"display_text": display_text}), retrieved

    if ext == ".pdf":
        text = extract_text_from_pdf(file_bytes)
        if len(text) >= 80:
            rag_ctx, retrieved = _get_contract_rag_context(text)
            prompt = (
                f"[REFERENSI RAG]\n{rag_ctx}\n\n"
                f"{CONTRACT_ANALYSIS_INSTRUCTION}{note_section}\n\n"
                f"--- ISI DOKUMEN ({file_name}) ---\n{text[:60000]}"
            )
            return HumanMessage(content=prompt, additional_kwargs={"display_text": display_text}), retrieved
        rag_ctx, retrieved = _get_contract_rag_context("")
        b64_pdf = base64.b64encode(file_bytes).decode("utf-8")
        return (
            HumanMessage(
                content=[
                    {
                        "type": "text",
                        "text": (
                            f"[REFERENSI RAG]\n{rag_ctx}\n\n"
                            f"{CONTRACT_ANALYSIS_INSTRUCTION}{note_section}\n\n"
                            f"Dokumen PDF terlampir ({file_name}) berbentuk hasil scan/gambar. "
                            "Silakan baca seluruh teks di dalam dokumen lalu lakukan analisis."
                        ),
                    },
                    {
                        "type": "media",
                        "mime_type": "application/pdf",
                        "data": b64_pdf,
                    },
                ],
                additional_kwargs={"display_text": display_text + " *(mode baca scan PDF)*"},
            ),
            retrieved,
        )

    if ext in {".png", ".jpg", ".jpeg"}:
        rag_ctx, retrieved = _get_contract_rag_context("")
        mime_type = "image/png" if ext == ".png" else "image/jpeg"
        b64_img = base64.b64encode(file_bytes).decode("utf-8")
        return (
            HumanMessage(
                content=[
                    {
                        "type": "text",
                        "text": (
                            f"[REFERENSI RAG]\n{rag_ctx}\n\n"
                            f"{CONTRACT_ANALYSIS_INSTRUCTION}{note_section}\n\n"
                            f"Gambar kontrak kerja terlampir ({file_name}). "
                            "Silakan baca teks pada gambar tersebut lalu lakukan analisis."
                        ),
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime_type};base64,{b64_img}"},
                    },
                ],
                additional_kwargs={"display_text": display_text + " *(mode baca gambar)*"},
            ),
            retrieved,
        )

    raise ValueError(
        "Format file belum didukung. Gunakan format .pdf, .docx, .txt, .png, .jpg, atau .jpeg."
    )


def get_message_display_text(chat) -> str:
    custom_display = chat.additional_kwargs.get("display_text")
    if custom_display:
        return custom_display
    return chat.text


# Konfigurasi halaman Streamlit
st.set_page_config(
    page_title="Lentera — Layanan Terpadu Informasi Ketenagakerjaan",
    page_icon=str(LOGO_PATH) if LOGO_PATH.exists() else "💼",
    layout="centered",
)

if not gemini_api_key:
    st.error(
        "GEMINI_API_KEY belum dikonfigurasi. Tambahkan `GEMINI_API_KEY` di file `.env` "
        "(lokal/Docker) atau di menu Secrets / Environment Variables pada platform hosting."
    )
    st.stop()

client_gemini = get_llm_client(gemini_api_key)
rag_engine = get_rag_engine(get_kb_fingerprint(KB_DIR), gemini_api_key)

logo_b64 = load_logo_base64(LOGO_PATH)
logo_data_uri = f"data:image/png;base64,{logo_b64}" if logo_b64 else ""

if "intro_shown" not in st.session_state:
    st.session_state["intro_shown"] = False
if "intro_run_id" not in st.session_state:
    st.session_state["intro_run_id"] = 1

# CSS global untuk tema Lentera & animasi masuk
st.markdown(
    """
    <style>
    @keyframes splashDismiss {
        0% { opacity: 1; transform: scale(1); visibility: visible; }
        100% { opacity: 0; transform: scale(1.04); visibility: hidden; pointer-events: none; }
    }
    @keyframes logoPopIn {
        0% { opacity: 0; transform: translateY(28px) scale(0.72); filter: blur(6px); }
        65% { opacity: 1; transform: translateY(-4px) scale(1.04); filter: blur(0); }
        100% { opacity: 1; transform: translateY(0) scale(1); filter: blur(0); }
    }
    @keyframes haloPulse {
        0%, 100% { transform: scale(0.95); opacity: 0.45; }
        50% { transform: scale(1.12); opacity: 0.85; }
    }
    @keyframes textSlideUp {
        0% { opacity: 0; transform: translateY(18px); }
        100% { opacity: 1; transform: translateY(0); }
    }
    @keyframes progressFill {
        0% { width: 0%; }
        100% { width: 100%; }
    }
    @keyframes appReveal {
        0% { opacity: 0; transform: translateY(14px); }
        100% { opacity: 1; transform: translateY(0); }
    }
    @keyframes msgEnter {
        0% { opacity: 0; transform: translateY(10px); }
        100% { opacity: 1; transform: translateY(0); }
    }

    .lentera-splash {
        position: fixed;
        inset: 0;
        z-index: 999999;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        background: radial-gradient(circle at 50% 42%, #f0f7ff 0%, #ffffff 55%, #eefcf8 100%);
        animation: splashDismiss 0.65s cubic-bezier(0.4, 0, 0.2, 1) 2.35s forwards;
    }
    .lentera-logo-wrap {
        position: relative;
        display: flex;
        align-items: center;
        justify-content: center;
        width: 148px;
        height: 148px;
        margin-bottom: 18px;
    }
    .lentera-halo {
        position: absolute;
        inset: -14px;
        border-radius: 50%;
        background: radial-gradient(circle, rgba(46, 91, 255, 0.22) 0%, rgba(28, 214, 180, 0.16) 55%, transparent 72%);
        animation: haloPulse 1.8s ease-in-out infinite;
    }
    .lentera-splash-logo {
        position: relative;
        width: 118px;
        height: 118px;
        object-fit: contain;
        animation: logoPopIn 0.85s cubic-bezier(0.22, 1, 0.36, 1) forwards;
    }
    .lentera-splash-title {
        font-size: 2.6rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin: 0;
        background: linear-gradient(125deg, #2E4FE8 0%, #2492EA 55%, #1FD8A8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        opacity: 0;
        animation: textSlideUp 0.65s ease-out 0.45s forwards;
    }
    .lentera-splash-sub {
        font-size: 1.02rem;
        font-weight: 500;
        color: #475569;
        margin-top: 6px;
        text-align: center;
        padding: 0 20px;
        opacity: 0;
        animation: textSlideUp 0.65s ease-out 0.75s forwards;
    }
    .lentera-loader-track {
        width: 210px;
        height: 5px;
        margin-top: 26px;
        border-radius: 999px;
        background: rgba(36, 146, 234, 0.14);
        overflow: hidden;
        opacity: 0;
        animation: textSlideUp 0.4s ease-out 0.9s forwards;
    }
    .lentera-loader-bar {
        height: 100%;
        border-radius: 999px;
        background: linear-gradient(90deg, #2E4FE8, #2492EA, #1FD8A8);
        animation: progressFill 1.4s cubic-bezier(0.4, 0, 0.2, 1) 0.95s forwards;
    }

    .lentera-header {
        display: flex;
        align-items: center;
        gap: 16px;
        padding: 16px 20px;
        border-radius: 16px;
        background: linear-gradient(135deg, rgba(46, 79, 232, 0.07) 0%, rgba(31, 216, 168, 0.09) 100%);
        border: 1px solid rgba(36, 146, 234, 0.18);
        margin-bottom: 18px;
        animation: appReveal 0.6s ease-out both;
    }
    .lentera-header img {
        width: 58px;
        height: 58px;
        object-fit: contain;
        flex-shrink: 0;
    }
    .lentera-header-title {
        font-size: 1.85rem;
        font-weight: 800;
        line-height: 1.15;
        margin: 0;
        background: linear-gradient(125deg, #2E4FE8 0%, #2492EA 55%, #1FD8A8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .lentera-header-sub {
        font-size: 0.95rem;
        color: #64748b;
        margin: 4px 0 0 0;
    }
    .lentera-badges {
        display: flex;
        flex-wrap: wrap;
        gap: 6px;
        margin-top: 7px;
    }
    .lentera-rag-badge {
        display: inline-block;
        padding: 2px 9px;
        font-size: 0.74rem;
        font-weight: 700;
        border-radius: 999px;
        color: #0f766e;
        background: rgba(31, 216, 168, 0.16);
        border: 1px solid rgba(15, 118, 110, 0.28);
    }
    .lentera-tool-badge {
        display: inline-block;
        padding: 2px 9px;
        font-size: 0.74rem;
        font-weight: 700;
        border-radius: 999px;
        color: #3b82f6;
        background: rgba(46, 79, 232, 0.14);
        border: 1px solid rgba(59, 130, 246, 0.3);
    }

    [data-testid="stChatMessage"] {
        animation: msgEnter 0.35s ease-out both;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Tampilkan animasi splash screen saat pertama masuk (atau saat diputar ulang)
if not st.session_state["intro_shown"]:
    run_id = st.session_state["intro_run_id"]
    splash_img = (
        f'<img class="lentera-splash-logo" src="{logo_data_uri}" alt="Logo Lentera" />'
        if logo_data_uri
        else ""
    )
    st.markdown(
        f"""
        <div id="lentera-splash-{run_id}" class="lentera-splash">
            <div class="lentera-logo-wrap">
                <div class="lentera-halo"></div>
                {splash_img}
            </div>
            <div class="lentera-splash-title">Lentera</div>
            <div class="lentera-splash-sub">Layanan Terpadu Informasi Ketenagakerjaan</div>
            <div class="lentera-loader-track">
                <div class="lentera-loader-bar"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.session_state["intro_shown"] = True

# Header aplikasi dengan logo Lentera + badge status RAG & Function Calling
header_img = f'<img src="{logo_data_uri}" alt="Logo Lentera" />' if logo_data_uri else ""
st.markdown(
    f"""
    <div class="lentera-header">
        {header_img}
        <div>
            <div class="lentera-header-title">Lentera</div>
            <div class="lentera-header-sub">Layanan Terpadu Informasi Ketenagakerjaan</div>
            <div class="lentera-badges">
                <span class="lentera-rag-badge">RAG Aktif • {len(rag_engine.doc_names)} Dokumen ({len(rag_engine.chunks)} Chunks)</span>
                <span class="lentera-tool-badge">Function Calling • {len(ALL_KETENAGAKERJAAN_TOOLS)} Kalkulator Resmi</span>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Buat chat history kalau belum ada
if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = [SystemMessage(content=SYSTEM_PROMPT)]

# Sidebar
with st.sidebar:
    if LOGO_PATH.exists():
        st.image(str(LOGO_PATH), width=76)
    st.markdown("### Lentera")
    st.caption("Layanan Terpadu Informasi Ketenagakerjaan")
    st.divider()
    st.subheader("Arsitektur AI Aktif")
    st.caption(f"RAG: `{rag_engine.status_note}`")
    st.caption(f"Indeks: **{len(rag_engine.doc_names)} dokumen** ({len(rag_engine.chunks)} chunks)")
    with st.expander("Lihat daftar dokumen RAG", expanded=False):
        for name in rag_engine.doc_names:
            st.markdown(f"- `{name}`")
    with st.expander("Tools Function Calling (4)", expanded=False):
        st.markdown(
            "- `hitung_upah_lembur` (PP 35/2021)\n"
            "- `hitung_kompensasi_pkwt` (PP 35/2021)\n"
            "- `hitung_thr_keagamaan` (Permenaker 6/2016)\n"
            "- `hitung_pesangon_phk` (Pasal 40 PP 35/2021)"
        )
    st.divider()
    st.subheader("Ruang Lingkup Topik")
    st.markdown(
        "- Regulasi & UU Ketenagakerjaan\n"
        "- Analisis & cek risiko kontrak kerja\n"
        "- Kontrak kerja (PKWT & PKWTT)\n"
        "- Hitung lembur, THR, kompensasi & pesangon\n"
        "- Upah/UMP/UMK, cuti, BPJS & K3\n"
        "- Pelatihan kerja & mediasi Disnaker"
    )
    st.divider()
    if st.button("Reset Percakapan", use_container_width=True):
        st.session_state["chat_history"] = [SystemMessage(content=SYSTEM_PROMPT)]
        st.rerun()
    if st.button("Putar Ulang Animasi Masuk", use_container_width=True):
        st.session_state["intro_shown"] = False
        st.session_state["intro_run_id"] += 1
        st.rerun()

# Panel Upload & Analisis Kontrak Kerja
with st.expander(
    "📄 Analisis Kontrak Kerja — Upload File (.pdf, .docx, .txt, .png, .jpg)",
    expanded=len(st.session_state["chat_history"]) == 1,
):
    st.caption(
        "Unggah file kontrak kerja (PKWT/PKWTT/Offering Letter) untuk diperiksa oleh Lentera "
        "menggunakan basis pengetahuan regulasi RAG ketenagakerjaan Indonesia."
    )
    uploaded_contract = st.file_uploader(
        "Pilih file kontrak kerja",
        type=["pdf", "docx", "txt", "png", "jpg", "jpeg"],
        help="Mendukung dokumen PDF (teks maupun scan), Word (.docx), teks (.txt), serta foto kontrak (.png/.jpg).",
    )
    contract_note = st.text_input(
        "Fokus pemeriksaan (opsional)",
        placeholder="Contoh: Cek pasal penalti resign, masa percobaan, dan hak cuti",
    )
    analyze_clicked = st.button(
        "🔍 Analisis Kontrak Sekarang",
        type="primary",
        disabled=uploaded_contract is None,
        use_container_width=True,
    )

    if analyze_clicked and uploaded_contract is not None:
        if uploaded_contract.size > 15 * 1024 * 1024:
            st.error("Ukuran file terlalu besar (maksimal 15 MB).")
        else:
            try:
                contract_msg, retrieved_refs = build_contract_human_message(
                    uploaded_contract, rag_engine, contract_note
                )
                st.session_state["chat_history"].append(contract_msg)
                with st.spinner(f"Lentera (RAG) sedang menganalisis `{uploaded_contract.name}`..."):
                    analysis_response = client_gemini.invoke(st.session_state["chat_history"])
                analysis_response.additional_kwargs["rag_sources"] = serialize_rag_sources(retrieved_refs)
                st.session_state["chat_history"].append(analysis_response)
                st.success(f"Analisis `{uploaded_contract.name}` selesai! Lihat hasil lengkapnya di bawah.")
            except Exception as exc:
                st.error(f"Gagal memproses dokumen: {exc}")

assistant_avatar = str(LOGO_PATH) if LOGO_PATH.exists() else None

# Pesan sambutan awal saat belum ada percakapan
if len(st.session_state["chat_history"]) == 1:
    with st.chat_message(name="assistant", avatar=assistant_avatar):
        st.markdown(
            "Halo! Saya **Lentera** (*Layanan Terpadu Informasi Ketenagakerjaan*) berbasis **RAG** dan "
            "**Function Calling**. Anda dapat bertanya mengenai **PKWT/PKWTT, upah & lembur, THR, cuti, "
            "PHK & pesangon, BPJS Ketenagakerjaan, K3, atau hubungan industrial**, meminta **perhitungan otomatis** "
            "(lembur, THR, kompensasi PKWT, pesangon), maupun **mengunggah file kontrak kerja** melalui panel "
            "**📄 Analisis Kontrak Kerja** di atas."
        )

# Menampilkan history chat
for chat in st.session_state["chat_history"]:
    if isinstance(chat, SystemMessage):
        continue
    elif isinstance(chat, HumanMessage):
        with st.chat_message(name="user"):
            st.markdown(body=get_message_display_text(chat))
    elif isinstance(chat, AIMessage):
        with st.chat_message(name="assistant", avatar=assistant_avatar):
            st.markdown(body=chat.text)
            render_tool_traces(chat.additional_kwargs.get("tool_traces", []))
            render_rag_sources(chat.additional_kwargs.get("rag_sources", []), chat.text)

# Minta prompt dari user
user_prompt = st.chat_input(placeholder="Tanyakan ketenagakerjaan atau minta hitung lembur/THR/pesangon...")
if not user_prompt:
    st.stop()

with st.chat_message(name="user"):
    st.markdown(body=user_prompt)

# Ambil konteks regulasi relevan dari RAG
retrieved_chunks = rag_engine.retrieve(user_prompt, top_k=3, min_score=0.45)
human_msg = build_rag_user_message(user_prompt, retrieved_chunks)
st.session_state["chat_history"].append(human_msg)

# Invoke Gemini dengan dukungan Function Calling (Tool Use)
with st.chat_message(name="assistant", avatar=assistant_avatar):
    with st.spinner("Lentera (RAG + Tools) sedang memproses jawaban..."):
        try:
            response, tool_traces = invoke_with_tools(client_gemini, st.session_state["chat_history"])
        except Exception as exc:
            st.error(f"Terjadi kendala saat menghubungi model AI: {exc}")
            st.session_state["chat_history"].pop()
            st.stop()

    rag_sources = serialize_rag_sources(retrieved_chunks)
    response.additional_kwargs["rag_sources"] = rag_sources
    response.additional_kwargs["tool_traces"] = tool_traces
    st.session_state["chat_history"].append(response)
    st.markdown(body=response.text)
    render_tool_traces(tool_traces)
    render_rag_sources(rag_sources, response.text)
