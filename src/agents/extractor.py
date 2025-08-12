from __future__ import annotations
import os
import pathlib
import hashlib
import pickle
import json
from typing import Optional, Dict

from src.utils.pdf_parser import chunk_pdf, parse_pdf_text
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever
from langchain.chains import RetrievalQA
from langchain_core.documents import Document
from src.config import OPENAI_API_KEY, MODEL_NAME, EMBEDDING_MODEL

class ExtractorAgent:
    def __init__(
        self,
        api_key: str = None,
        model_name: str = None,
        embedding_model: str = None,
        persist_dir: str = None,
        bm25_cache_dir: Optional[str] = None,
    ):
        self.api_key = api_key or OPENAI_API_KEY
        self.model_name = model_name or MODEL_NAME
        self.embedding_model = embedding_model or EMBEDDING_MODEL
        self.persist_dir = persist_dir or ".chroma"
        self.bm25_cache_dir = bm25_cache_dir or os.path.join(self.persist_dir, "bm25_cache")
        os.makedirs(self.persist_dir, exist_ok=True)
        os.makedirs(self.bm25_cache_dir, exist_ok=True)

        self._vectordb_mem: Dict[str, Chroma] = {}
        self._bm25_mem: Dict[str, BM25Retriever] = {}
        self._retriever_mem: Dict[str, EnsembleRetriever] = {}
        # opcional: cache de chunks ya leídos del índice
        self._chunks_mem: Dict[str, list[Document]] = {}

    # --- Utilidades básicas ---

    def _bm25_paths(self, collection_name: str):
        corpus_path = os.path.join(self.bm25_cache_dir, f"{collection_name}.corpus.jsonl")
        bm25_path   = os.path.join(self.bm25_cache_dir, f"{collection_name}.bm25.pkl")
        return corpus_path, bm25_path

    def _save_corpus_cache(self, collection_name: str, documents: list[Document]):
        corpus_path, _ = self._bm25_paths(collection_name)
        try:
            with open(corpus_path, "w", encoding="utf-8") as f:
                for d in documents:
                    json.dump({"text": d.page_content, "metadata": d.metadata}, f, ensure_ascii=False)
                    f.write("\n")
            self._log(f"Corpus cache escrito: {corpus_path} ({len(documents)} docs)")
        except Exception as e:
            self._log(f"ERROR guardando corpus cache: {e}")
            raise

    def _load_corpus_cache(self, collection_name: str) -> list[Document] | None:
        corpus_path, _ = self._bm25_paths(collection_name)
        if not os.path.exists(corpus_path):
            return None
        docs = []
        try:
            with open(corpus_path, "r", encoding="utf-8") as f:
                for line in f:
                    obj = json.loads(line)
                    docs.append(Document(page_content=obj["text"], metadata=obj.get("metadata") or {}))
            self._log(f"Corpus cache cargado: {corpus_path} ({len(docs)} docs)")
            return docs
        except Exception as e:
            self._log(f"ERROR leyendo corpus cache: {e}")
            return None

    def _save_bm25_cache(self, collection_name: str, bm25: BM25Retriever):
        _, bm25_path = self._bm25_paths(collection_name)
        try:
            with open(bm25_path, "wb") as f:
                pickle.dump(bm25, f)
            self._log(f"BM25 cache escrito: {bm25_path}")
        except Exception as e:
            # No frenamos la app si falla el pickle; ya tenemos el corpus cache.
            self._log(f"ADVERTENCIA: no se pudo guardar BM25 pickle ({bm25_path}): {e}")

    def _load_bm25_cache(self, collection_name: str) -> BM25Retriever | None:
        _, bm25_path = self._bm25_paths(collection_name)
        if not os.path.exists(bm25_path):
            return None
        try:
            with open(bm25_path, "rb") as f:
                bm25 = pickle.load(f)
            self._log(f"BM25 cache cargado: {bm25_path}")
            return bm25
        except Exception as e:
            self._log(f"ADVERTENCIA: no se pudo leer BM25 pickle ({bm25_path}): {e}")
            return None

    @staticmethod
    def _file_hash(path: str) -> str:
        data = pathlib.Path(path).read_bytes()
        return hashlib.md5(data).hexdigest()[:12]

    def extract_full_text(self, pdf_path: str) -> str:
        return parse_pdf_text(pdf_path)

    def get_llm(self, temperature: float = 0.0):
        return ChatOpenAI(
            model=self.model_name,
            temperature=temperature,
            api_key=self.api_key,
        )
    
    def get_indexed_chunks(self, pdf_path: str):
        """
        Devuelve los chunks indexados (contenido + metadata) SIN re-embebear ni re-chunkear.
        """
        key = self._collection_name_for(pdf_path)
        if key in self._chunks_mem:
            return self._chunks_mem[key]

        vectordb = self.build_vectorstore(pdf_path)  # respeta caché
        stored = vectordb.get(include=["documents", "metadatas"])
        texts = stored.get("documents", []) or []
        metas = stored.get("metadatas", []) or []
        docs = [Document(page_content=t, metadata=m or {}) for t, m in zip(texts, metas)]
        self._chunks_mem[key] = docs
        return docs

    def get_collection_info(self, pdf_path: str):
        """
        Devuelve info básica del índice por archivo (útil para guardarlo en el state).
        """
        vectordb = self.build_vectorstore(pdf_path)
        return {
            "collection_name": vectordb._collection.name,   # nombre público en langchain_chroma
            "persist_dir": self.persist_dir,
        }

    # --- Vectorstore por archivo (cache robusta y sin duplicados) ---

    def build_vectorstore(self, pdf_path: str, *, doc_type: Optional[str] = None,
                          chunk_size: int = 1200, chunk_overlap: int = 120) -> Chroma:
        """
        Crea o reutiliza una colección por archivo:
        - Nombre: mas_{md5(file)}
        - Evita re-embeddings si ya existen docs
        - Inserta con IDs deterministas (doc_id-page-chunk_index)
        """
        collection_name = self._collection_name_for(pdf_path)
        # Cache en memoria
        if collection_name in self._vectordb_mem:
            return self._vectordb_mem[collection_name]
        
        embedding = OpenAIEmbeddings(model=self.embedding_model, api_key=self.api_key)

        # Abre/crea colección
        vectordb = Chroma(
            collection_name=collection_name,
            embedding_function=embedding,
            persist_directory=self.persist_dir,
        )

        # ¿Ya hay algo? (sin atributos privados)
        existing = vectordb.get(limit=1)
        if not (existing and existing.get("ids")):
            # indexa solo si está vacío
            doc_name = pathlib.Path(pdf_path).stem
            chunks = chunk_pdf(
                pdf_path,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                doc_type=doc_type,
                doc_name=doc_name,
                enrich_metadata=True,
            )
            to_add_ids = []
            for i, ch in enumerate(chunks):
                page = ch.metadata.get("page", "p?")
                idx = ch.metadata.get("chunk_index", i)
                doc_id = ch.metadata.get("doc_id")
                to_add_ids.append(f"{doc_id}-{page}-{idx}")
            vectordb.add_documents(chunks, ids=to_add_ids)

        self._vectordb_mem[collection_name] = vectordb
        return vectordb

    # --- BM25 cacheado + Ensemble (BM25 + MMR embeddings) ---

    def _bm25_cache_path(self, collection_name: str) -> str:
        return os.path.join(self.bm25_cache_dir, f"{collection_name}.pkl")

    def _load_or_build_bm25(self, vectordb: Chroma, collection_name: str) -> BM25Retriever:
        # Cache en memoria primero
        if collection_name in self._bm25_mem:
            return self._bm25_mem[collection_name]

        # 1) Pickle en disco
        bm25 = self._load_bm25_cache(collection_name)
        if bm25 is None:
            # 2) Corpus cache o extracción del índice
            corpus_docs = self._load_corpus_cache(collection_name)
            if corpus_docs is None:
                stored = vectordb.get(include=["documents", "metadatas"])
                texts = stored.get("documents", []) or []
                metas = stored.get("metadatas", []) or []
                corpus_docs = [Document(page_content=t, metadata=m or {}) for t, m in zip(texts, metas)]
                self._save_corpus_cache(collection_name, corpus_docs)

            bm25 = BM25Retriever.from_documents(corpus_docs)
            bm25.k = 8
            self._save_bm25_cache(collection_name, bm25)

        # guarda en memoria para siguientes llamadas
        self._bm25_mem[collection_name] = bm25
        return bm25
    
    def _collection_name_for(self, pdf_path: str) -> str:
        # mismo esquema que usas al construir
        file_id = self._file_hash(pdf_path)
        return f"mas_{file_id}"

    def _log(self, *args):
        print("[ExtractorAgent]", *args)

    def get_retriever(self, pdf_path: str):
        """
        Retriever híbrido:
        - Embeddings MMR: k=8, fetch_k=20
        - BM25 cacheado en disco por colección
        """
        collection_name = self._collection_name_for(pdf_path)

        # Si ya lo construimos, reusar el Ensemble directamente
        if collection_name in self._retriever_mem:
            return self._retriever_mem[collection_name]
        
        vectordb = self.build_vectorstore(pdf_path)
        emb_ret = vectordb.as_retriever(search_type="mmr", search_kwargs={"k": 8, "fetch_k": 20})

        # BM25 cacheado por colección
        # collection_name = self._collection_name_for(pdf_path)  # estable, sin atributos privados
        bm25 = self._load_or_build_bm25(vectordb, collection_name)

        # Ensamble: prioriza levemente BM25 (términos legales exactos), luego semántica
        ens = EnsembleRetriever(retrievers=[bm25, emb_ret], weights=[0.55, 0.45])
        self._retriever_mem[collection_name] = ens
        return ens

    # --- QA ---

    def answer_query(self, pdf_path: str, query: str) -> str:
        retriever = self.get_retriever(pdf_path)
        llm = self.get_llm()
        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            retriever=retriever,
            chain_type="stuff",
            return_source_documents=False,
        )
        result = qa_chain.invoke(query)
        return result["result"]