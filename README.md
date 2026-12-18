# Lentera — Layanan Terpadu Informasi Ketenagakerjaan (RAG Chatbot)

**Lentera** adalah aplikasi chatbot AI berbasis **RAG (*Retrieval-Augmented Generation*)** untuk domain **Ketenagakerjaan Indonesia**, dilengkapi fitur **Upload & Analisis Risiko Kontrak Kerja** lintas format (`.pdf` teks/scan, `.docx`, `.txt`, `.png`/`.jpg`).

## Fitur Utama
- **Hybrid RAG Regulasi Ketenagakerjaan Indonesia:** Menggunakan Gemini Embeddings (`models/gemini-embedding-001`) + pencarian vektor & *lexical boost* terhadap korpus regulasi di folder `knowledge_base/` (UU Ketenagakerjaan, UU Cipta Kerja, PP No. 35/2021, PP No. 36/2021, PP No. 51/2023, Permenaker No. 6/2016, UU BPJS, UU K3, & UU PPHI).
- **Sitasi Referensi RAG Transparan:** Menampilkan panel **Sumber Referensi RAG** beserta skor relevansi pada setiap jawaban.
- **Upload & Audit Kontrak Kerja:** Memeriksa PKWT, PKWTT, *Offering Letter*, atau perjanjian magang terhadap 10 *red flags* ketenagakerjaan Indonesia (masa percobaan di PKWT, durasi > 5 tahun, penahanan ijazah, lembur tanpa kompensasi, penghapusan cuti/THR/BPJS, PHK sepihak, dll.).
- **Guardrail Domain Ketat:** Menolak pertanyaan atau dokumen di luar domain ketenagakerjaan secara sopan.
- **Antarmuka Modern:** Logo Lentera, animasi masuk (*splash screen*), sidebar status RAG & ruang lingkup topik, serta tombol *Reset Percakapan*.

## Struktur Repo
- `app.py` — Entrypoint utama untuk Streamlit Community Cloud (`runpy` ke `Chatbot Ketenagakerjaan.py`).
- `Chatbot Ketenagakerjaan.py` — Aplikasi utama Streamlit Lentera.
- `rag_engine.py` — Mesin Hybrid RAG (chunking Markdown/PDF, Gemini Embeddings, NumPy cosine similarity + lexical boost).
- `knowledge_base/` — Korpus dokumen regulasi ketenagakerjaan Indonesia.
- `assets/logo_lentera.png` — Logo resmi Lentera.
- `.streamlit/config.toml` — Konfigurasi tema & batas unggah (15 MB).
- `Dockerfile` & `docker-compose.yml` — Konfigurasi container Docker (`lentera-chatbot`).

## Menjalankan Secara Lokal
```powershell
pip install -r requirements.txt
# Buat file .env berisi GEMINI_API_KEY=your_api_key
streamlit run app.py
```

## Menjalankan dengan Docker
```powershell
docker compose up -d --build
# Akses di http://localhost:8501
```

## Deploy Gratis ke Streamlit Community Cloud
1. Buka [share.streamlit.io](https://share.streamlit.io) dan login dengan GitHub.
2. Pilih repository `lentera-chatbot`, branch `main`, dan Main file path `app.py`.
3. Buka **Advanced settings → Secrets** dan masukkan:
   ```toml
   GEMINI_API_KEY = "API_KEY_GEMINI_ANDA"
   ```
4. Klik **Deploy!**
