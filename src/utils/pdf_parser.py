from __future__ import annotations
import hashlib
import re
from pathlib import Path
from typing import List, Optional

import fitz  # PyMuPDF
from langchain_community.document_loaders import PyMuPDFLoader, PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

# --- Helpers de metadata ---

SECTION_REGEX = re.compile(
    r"(cláusula\s+\d+[^:\n]*:?.*|artículo\s+\d+[^:\n]*:?.*|condiciones\s+legales|garant[ií]a[s]?|multas?|plazos?|"
    r"forma\s+de\s+pago|requisitos\s+t[ée]cnicos|especificaciones\s+t[ée]cnicas|presupuesto[s]?|alcance|objeto|"
    r"contrato|anexo[s]?|declaraci[oó]n|criterios\s+de\s+evaluaci[oó]n)",
    flags=re.IGNORECASE
)

def _md5_file(path: str) -> str:
    data = Path(path).read_bytes()
    return hashlib.md5(data).hexdigest()[:16]

def _detect_section(text: str) -> Optional[str]:
    m = SECTION_REGEX.search(text or "")
    return m.group(0).strip() if m else None

# --- API pública ---

def parse_pdf_text(pdf_path: str) -> str:
    """
    Extrae texto con PyMuPDF (rápido). Incluye marcadores de página.
    """
    doc = fitz.open(pdf_path)
    return "\n\n".join(f"<<<PAGE {i+1}>>>\n{page.get_text('text')}" for i, page in enumerate(doc))

def _load_pages_fast(pdf_path: str):
    """
    Intenta cargar por página con PyMuPDFLoader (rápido); fallback a PyPDFLoader.
    """
    try:
        loader = PyMuPDFLoader(str(pdf_path))
        return loader.load()
    except Exception:
        loader = PyPDFLoader(str(pdf_path))
        return loader.load()

def chunk_pdf(
    pdf_path: str,
    chunk_size: int = 1200,
    chunk_overlap: int = 120,
    *,
    doc_type: Optional[str] = None,
    doc_name: Optional[str] = None,
    enrich_metadata: bool = True,
) -> List[Document]:
    """
    Devuelve chunks (Document) con metadata enriquecida (opcional).
    - Rápido (PyMuPDFLoader) y retrocompatible.
    """
    pdf_path = str(pdf_path)
    path_obj = Path(pdf_path)
    _doc_name = doc_name or path_obj.stem
    _doc_id = _md5_file(pdf_path)

    docs = _load_pages_fast(pdf_path)  # uno por página; metadata incluye "page" 0-based y "source"

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: List[Document] = []
    for page_doc in docs:
        page_chunks = splitter.split_documents([page_doc])
        if enrich_metadata:
            for i, ch in enumerate(page_chunks):
                ch.metadata = {
                    **(ch.metadata or {}),
                    "doc_id": _doc_id,
                    "doc_name": _doc_name,
                    "doc_type": doc_type or "desconocido",
                    "chunk_index": i,
                    "section": _detect_section(ch.page_content),
                    "source": pdf_path,
                }
        chunks.extend(page_chunks)

    return chunks
