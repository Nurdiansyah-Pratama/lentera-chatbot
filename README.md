# Lentera — Layanan Terpadu Informasi Ketenagakerjaan (RAG + Function Calling)

**Lentera** adalah aplikasi chatbot AI untuk domain **Ketenagakerjaan Indonesia** yang menggabungkan **Hybrid RAG (*Retrieval-Augmented Generation*)**, **Function Calling (*Tool Use*)**, dan **Analisis Kontrak Kerja Multimodal**.

## Fitur & Peningkatan Arsitektur (Improvement)
1. **Hybrid RAG Regulasi Ketenagakerjaan Indonesia (`rag_engine.py` + `knowledge_base/`):**
   - Menggunakan **Gemini Embeddings (`models/gemini-embedding-001`)** + *cosine similarity* (NumPy) yang digabungkan dengan *lexical keyword boost* terhadap 5 dokumen regulasi ketenagakerjaan Indonesia (36 *chunks*).
   - Menampilkan panel **Sumber Referensi RAG** beserta skor relevansi pada setiap jawaban.
2. **Function Calling / Tool Use Kalkulator Resmi (`tools_ketenagakerjaan.py`):**
   - `hitung_upah_lembur` — Perhitungan upah lembur resmi rumus `1/173 × Upah Sebulan` (PP No. 35/2021).
   - `hitung_kompensasi_pkwt` — Perhitungan uang kompensasi PKWT proporsional (Pasal 15–17 PP No. 35/2021).
   - `hitung_thr_keagamaan` — Perhitungan THR penuh & proporsional (Permenaker No. 6/2016).
   - `hitung_pesangon_phk` — Perhitungan estimasi Uang Pesangon (UP) & UPMK (Pasal 40–59 PP No. 35/2021).
   - Menampilkan panel **Hasil Perhitungan Function Calling** (nama tool, parameter, dan output JSON resmi).
3. **Upload & Audit Kontrak Kerja Multimodal:**
   - Mendukung file `.pdf` (teks maupun hasil scan), `.docx` (paragraf & tabel), `.txt`, serta foto `.png`/`.jpg` dengan audit 5 bagian dan deteksi 10 *red flags*.
4. **Guardrail Domain, Klarifikasi Ambiguitas & Pengakuan Keterbatasan:**
   - Menolak pertanyaan di luar domain ketenagakerjaan secara sopan, meminta klarifikasi jika input ambigu, serta mengakui keterbatasan data lokal/real-time dengan mengarahkan ke Disnaker/Kemnaker.
5. **Antarmuka Modern & Keamanan:**
   - Logo Lentera, animasi pembuka (*splash screen*), sidebar status arsitektur AI, tombol reset percakapan, serta perlindungan penuh kredensial API (`.env` / `st.secrets` tidak pernah disertakan di repository).

## Struktur Repo
- `app.py` — Entrypoint utama Streamlit Community Cloud & Docker.
- `Chatbot Ketenagakerjaan.py` — Aplikasi utama Streamlit Lentera (UI, RAG, Function Calling, & Audit Kontrak).
- `rag_engine.py` — Mesin Hybrid RAG (chunking Markdown/PDF, Gemini Embeddings, NumPy vector store + lexical boost).
- `tools_ketenagakerjaan.py` — 4 tool Function Calling kalkulator ketenagakerjaan resmi.
- `knowledge_base/` — Korpus 5 dokumen regulasi ketenagakerjaan Indonesia.
- `assets/logo_lentera.png` — Logo resmi Lentera.
- `.streamlit/config.toml` — Konfigurasi tema gelap & batas unggah 15 MB.
- `Dockerfile` & `docker-compose.yml` — Konfigurasi container Docker (`lentera-chatbot`).

## Menjalankan Lokal / Docker / Cloud
```powershell
# Lokal
pip install -r requirements.txt
streamlit run app.py

# Docker
docker compose up -d --build
```
Deploy gratis di **Streamlit Community Cloud** (`share.streamlit.io`): pilih `app.py`, lalu tambahkan `GEMINI_API_KEY = "..."` di **Settings → Secrets** (format TOML).
