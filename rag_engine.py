"""
Modul RAG (Retrieval-Augmented Generation) untuk Chatbot Lentera.
Menggabungkan Semantic Vector Search (Gemini Embeddings) dengan Lexical Keyword Boost
agar pencarian pasal, angka regulasi, dan pertanyaan sehari-hari sama-sama akurat.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from pypdf import PdfReader

DEFAULT_EMBEDDING_MODEL = "models/gemini-embedding-001"

# Kata umum Bahasa Indonesia yang diabaikan pada skor leksikal
STOPWORDS_ID = {
    "yang", "dan", "di", "ke", "dari", "untuk", "pada", "dengan", "atau", "adalah",
    "ini", "itu", "apa", "apakah", "bagaimana", "berapa", "jika", "kalau", "bila",
    "saya", "aku", "kamu", "anda", "kami", "kita", "mereka", "nya", "di", "dalam",
    "oleh", "sebagai", "tentang", "saat", "sudah", "belum", "bisa", "dapat", "harus",
    "wajib", "tidak", "tak", "ada", "saja", "secara", "agar", "supaya", "tolong",
    "mohon", "jelaskan", "sebutkan", "berikan", "cara", "ketentuan", "aturan",
}


@dataclass
class DocumentChunk:
    chunk_id: str
    source: str
    section: str
    content: str
    tokens: list[str]


@dataclass
class RetrievedChunk:
    chunk: DocumentChunk
    score: float
    semantic_score: float
    lexical_score: float


def _tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w for w in words if len(w) > 1 and w not in STOPWORDS_ID]


def _read_document_text(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in {".md", ".txt"}:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    if ext == ".pdf":
        reader = PdfReader(str(path))
        pages = [(p.extract_text() or "").strip() for p in reader.pages]
        return "\n\n".join(p for p in pages if p).strip()
    return ""


def _split_markdown_sections(text: str, max_chars: int = 950, overlap: int = 140) -> list[tuple[str, str]]:
    """Memecah teks Markdown berdasarkan heading ## lalu membagi bagian panjang dengan overlap."""
    lines = text.splitlines()
    doc_title = ""
    current_section = "Ringkasan Umum"
    buffer: list[str] = []
    raw_sections: list[tuple[str, str]] = []

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("# ") and not doc_title:
            doc_title = stripped.lstrip("# ").strip()
            current_section = doc_title
            buffer.append(line)
        elif stripped.startswith("## "):
            if buffer:
                body = "\n".join(buffer).strip()
                if body:
                    raw_sections.append((current_section, body))
                buffer = []
            current_section = stripped.lstrip("# ").strip()
            buffer.append(line)
        else:
            buffer.append(line)

    if buffer:
        body = "\n".join(buffer).strip()
        if body:
            raw_sections.append((current_section, body))

    chunks: list[tuple[str, str]] = []
    for sec_title, sec_body in raw_sections:
        if len(sec_body) <= max_chars:
            chunks.append((sec_title, sec_body))
            continue

        # Pecah per paragraf agar tidak memotong kalimat di tengah
        paragraphs = [p.strip() for p in sec_body.split("\n\n") if p.strip()]
        acc = ""
        for para in paragraphs:
            candidate = f"{acc}\n\n{para}".strip() if acc else para
            if len(candidate) <= max_chars:
                acc = candidate
            else:
                if acc:
                    chunks.append((sec_title, acc))
                    tail = acc[-overlap:].strip() if overlap > 0 else ""
                    acc = f"{tail}\n\n{para}".strip() if tail else para
                else:
                    # Paragraf tunggal sangat panjang
                    start = 0
                    while start < len(para):
                        end = start + max_chars
                        chunks.append((sec_title, para[start:end].strip()))
                        start = max(end - overlap, start + 1)
                    acc = ""
        if acc:
            chunks.append((sec_title, acc))

    return chunks


class LenteraRAG:
    """Vector Store + Hybrid Retriever ringan berbasis Gemini Embeddings & NumPy."""

    def __init__(
        self,
        kb_dir: Path,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        api_key: str | None = None,
    ) -> None:
        self.kb_dir = Path(kb_dir)
        self.embedding_model = embedding_model
        self.chunks: list[DocumentChunk] = []
        self.doc_names: list[str] = []
        self._vectors: np.ndarray | None = None
        self._idf: dict[str, float] = {}
        self._embeddings_client: GoogleGenerativeAIEmbeddings | None = None
        self.embedding_ready: bool = False
        self.status_note: str = "Belum diindeks"

        self._load_and_chunk()
        self._build_idf()
        self._build_embeddings(api_key=api_key)

    def _load_and_chunk(self) -> None:
        if not self.kb_dir.exists():
            self.status_note = "Folder knowledge_base tidak ditemukan"
            return

        supported = {".md", ".txt", ".pdf"}
        files = sorted(p for p in self.kb_dir.iterdir() if p.is_file() and p.suffix.lower() in supported)

        for file_path in files:
            raw_text = _read_document_text(file_path)
            if not raw_text:
                continue
            self.doc_names.append(file_path.name)
            sections = _split_markdown_sections(raw_text)
            for idx, (sec_title, content) in enumerate(sections, start=1):
                self.chunks.append(
                    DocumentChunk(
                        chunk_id=f"{file_path.stem}#{idx}",
                        source=file_path.name,
                        section=sec_title,
                        content=content,
                        tokens=_tokenize(f"{sec_title} {content}"),
                    )
                )

    def _build_idf(self) -> None:
        n_docs = len(self.chunks)
        if n_docs == 0:
            return
        df: dict[str, int] = {}
        for chunk in self.chunks:
            for tok in set(chunk.tokens):
                df[tok] = df.get(tok, 0) + 1
        self._idf = {
            tok: math.log((n_docs + 1) / (freq + 1)) + 1.0
            for tok, freq in df.items()
        }

    def _build_embeddings(self, api_key: str | None = None) -> None:
        if not self.chunks:
            self.status_note = "Knowledge base kosong"
            return
        try:
            kwargs: dict = {"model": self.embedding_model}
            if api_key:
                kwargs["google_api_key"] = api_key
            self._embeddings_client = GoogleGenerativeAIEmbeddings(**kwargs)
            texts = [f"[{c.section}]\n{c.content}" for c in self.chunks]
            raw_vecs = self._embeddings_client.embed_documents(texts)
            mat = np.asarray(raw_vecs, dtype=np.float32)
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            self._vectors = mat / norms
            self.embedding_ready = True
            self.status_note = f"Hybrid Vector ({self.embedding_model})"
        except Exception as exc:
            self._vectors = None
            self.embedding_ready = False
            self.status_note = f"Mode Lexical Fallback ({type(exc).__name__})"

    def _lexical_scores(self, query: str) -> np.ndarray:
        q_tokens = _tokenize(query)
        scores = np.zeros(len(self.chunks), dtype=np.float32)
        if not q_tokens or not self.chunks:
            return scores
        q_unique = set(q_tokens)
        max_possible = sum(self._idf.get(t, 1.0) for t in q_unique) or 1.0
        for i, chunk in enumerate(self.chunks):
            c_set = set(chunk.tokens)
            overlap = q_unique.intersection(c_set)
            if overlap:
                scores[i] = sum(self._idf.get(t, 1.0) for t in overlap) / max_possible
        return scores

    def retrieve(self, query: str, top_k: int = 4, min_score: float = 0.25) -> list[RetrievedChunk]:
        if not self.chunks or not query.strip():
            return []

        lex_scores = self._lexical_scores(query)
        sem_scores = np.zeros(len(self.chunks), dtype=np.float32)
        used_semantic = False

        if self.embedding_ready and self._vectors is not None and self._embeddings_client is not None:
            try:
                q_vec = np.asarray(self._embeddings_client.embed_query(query), dtype=np.float32)
                norm = np.linalg.norm(q_vec)
                if norm > 0:
                    q_vec = q_vec / norm
                    sem_scores = np.clip(self._vectors @ q_vec, 0.0, 1.0)
                    used_semantic = True
            except Exception:
                used_semantic = False

        if used_semantic:
            combined = 0.78 * sem_scores + 0.22 * lex_scores
        else:
            combined = lex_scores

        order = np.argsort(combined)[::-1]
        results: list[RetrievedChunk] = []
        for idx in order[:top_k]:
            score = float(combined[idx])
            if score < min_score and results:
                continue
            if score <= 0.0:
                continue
            results.append(
                RetrievedChunk(
                    chunk=self.chunks[idx],
                    score=score,
                    semantic_score=float(sem_scores[idx]),
                    lexical_score=float(lex_scores[idx]),
                )
            )
        return results


def get_kb_fingerprint(kb_dir: Path) -> tuple[tuple[str, int, int], ...]:
    """Sidik jari isi knowledge_base agar cache otomatis diperbarui jika file ditambah/diubah."""
    if not kb_dir.exists():
        return ()
    items: list[tuple[str, int, int]] = []
    for p in sorted(kb_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in {".md", ".txt", ".pdf"}:
            st_info = p.stat()
            items.append((p.name, int(st_info.st_mtime), int(st_info.st_size)))
    return tuple(items)


def format_rag_context(retrieved: Iterable[RetrievedChunk]) -> str:
    """Memformat potongan dokumen RAG menjadi blok konteks yang rapi untuk prompt LLM."""
    blocks: list[str] = []
    for idx, item in enumerate(retrieved, start=1):
        blocks.append(
            f"[Referensi {idx} | Sumber: {item.chunk.source} | Bagian: {item.chunk.section} | Relevansi: {item.score:.2f}]\n"
            f"{item.chunk.content}"
        )
    return "\n\n---\n\n".join(blocks)
