# utils/vectorstore_utils.py
import os
from typing import Dict, List, Optional

from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OpenAIEmbeddings
from langchain_core.documents import Document
from langchain.retrievers.multi_query import MultiQueryRetriever

from utils.pdf_parser import chunk_pdf

def ensure_chroma(
    *,
    collection_name: str,
    persist_dir: Optional[str],
    embedding_model: str,
    api_key: Optional[str],
) -> Chroma:
    os.makedirs(persist_dir or ".", exist_ok=True)
    embeddings = OpenAIEmbeddings(
        model=embedding_model, 
        openai_api_key=api_key
    )
    return Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=persist_dir,
    )

def index_documents(
    *,
    doc_paths: Dict[str, str],            # {"Pliego": "/ruta/a.pdf", ...}
    vectordb: Chroma,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
    doc_types: Optional[Dict[str, str]] = None,  # {"Pliego": "pliego", "Propuesta_A": "propuesta"}
) -> Dict[str, str]:
    """
    Indexa múltiples PDFs en la misma colección (vectordb).
    Retorna {doc_name: doc_id}. Usa IDs deterministas para evitar duplicados.
    """
    name_to_id: Dict[str, str] = {}
    to_add_docs: List[Document] = []
    to_add_ids: List[str] = []

    for name, path in doc_paths.items():
        ctype = (doc_types or {}).get(name)
        chunks = chunk_pdf(
            path,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            doc_type=ctype,
            doc_name=name,
            enrich_metadata=True,
        )
        # recuperar doc_id desde metadata del primer chunk
        if chunks:
            doc_id = chunks[0].metadata.get("doc_id")
            name_to_id[name] = doc_id

        # ids deterministas por chunk
        for ch in chunks:
            page = ch.metadata.get("page", "p?")
            idx = ch.metadata.get("chunk_index", 0)
            doc_id = ch.metadata.get("doc_id")
            to_add_docs.append(ch)
            to_add_ids.append(f"{doc_id}-{page}-{idx}")

    if to_add_docs:
        vectordb.add_documents(to_add_docs, ids=to_add_ids)
        vectordb.persist()

    return name_to_id

def get_mmr_retriever(
    vectordb: Chroma,
    *,
    k: int = 6,
    fetch_k: int = 24,
    lambda_mult: float = 0.7,
    filters: Optional[dict] = None,
):
    """
    Crea un retriever MMR con filtros por metadata.
    Ej: filters={"doc_name": {"$in": ["Propuesta_A", "Propuesta_B"]}}
    """
    return vectordb.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": k,
            "fetch_k": fetch_k,
            "lambda_mult": lambda_mult,
            "filter": filters or {},
        },
    )

def get_multi_query_retriever(
    base_retriever,
    llm,
    include_original: bool = True,
):
    return MultiQueryRetriever.from_llm(
        retriever=base_retriever,
        llm=llm,
        include_original=include_original,
    )