from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

import re
import hashlib
from pathlib import Path
from typing import List, Optional


def parse_pdf_text(pdf_path: str) -> str:
    """
    Extrae y concatena el texto de todas las páginas de un PDF usando PyPDFLoader.
    Retorna todo el texto como string.
    """
    loader = PyPDFLoader(str(pdf_path))
    pages = loader.load()
    text = "\n".join(page.page_content for page in pages)
    return text

# def chunk_pdf(pdf_path: str, chunk_size=1000, chunk_overlap=150):
#     """
#     Carga el PDF y retorna una lista de documentos/chunks, usando el splitter de LangChain.
#     """
#     loader = PyPDFLoader(str(pdf_path))
#     docs = loader.load()
#     splitter = RecursiveCharacterTextSplitter(
#         chunk_size=chunk_size,
#         chunk_overlap=chunk_overlap,
#         length_function=len
#     )
#     chunks = splitter.split_documents(docs)
#     return chunks


SECTION_REGEX = re.compile(
    r"(cláusula\s+\d+[^:\n]*:?.*|artículo\s+\d+[^:\n]*:?.*|condiciones\s+legales|garant[ií]a[s]?|multas?|plazos?|"
    r"forma\s+de\s+pago|requisitos\s+t[ée]cnicos|especificaciones\s+t[ée]cnicas|presupuesto[s]?|alcance|objeto|"
    r"contrato|anexo[s]?|declaraci[oó]n|criterios\s+de\s+evaluaci[oó]n)",
    flags=re.IGNORECASE
)

def sha1_file(path: str) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()[:16]

def detect_section(text: str) -> Optional[str]:
    m = SECTION_REGEX.search(text or "")
    return m.group(0).strip() if m else None

def chunk_pdf(
    pdf_path: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
    *,
    # nuevos parámetros opcionales (retrocompatibles)
    doc_type: Optional[str] = None,
    doc_name: Optional[str] = None,
    enrich_metadata: bool = True,
) -> List[Document]:
    """
    Carga el PDF y retorna una lista de documentos/chunks.
    - Por defecto, agrega metadata útil (doc_id, doc_name, doc_type, section, chunk_index).
    - Mantiene compatibilidad si llamas como antes (sin kwargs extra).
    """
    pdf_path = str(pdf_path)
    path_obj = Path(pdf_path)
    _doc_name = doc_name or path_obj.stem
    _doc_id = sha1_file(pdf_path)

    loader = PyPDFLoader(pdf_path)
    docs = loader.load()  # uno por página, con metadata base {"source": path, "page": <int>}

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: List[Document] = []
    for page_doc in docs:
        page_chunks = splitter.split_documents([page_doc])
        for i, ch in enumerate(page_chunks):
            if enrich_metadata:
                ch.metadata = {
                    **ch.metadata,
                    "doc_id": _doc_id,
                    "doc_name": _doc_name,
                    "doc_type": doc_type or "desconocido",
                    "chunk_index": i,
                    "section": detect_section(ch.page_content),
                }
        chunks.extend(page_chunks)

    return chunks