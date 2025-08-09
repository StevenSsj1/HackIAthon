from utils.vectorstore_utils import (
    ensure_chroma,
    index_documents,
    get_mmr_retriever,
    get_multi_query_retriever,
)
from utils.pdf_parser import parse_pdf_text
from langchain_community.embeddings import OpenAIEmbeddings
from langchain_community.chat_models import ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from src.config import OPENAI_API_KEY
from typing import Dict, Optional

class ExtractorAgent:
    def __init__(
        self,
        api_key: str = None,
        model_name: str = "gpt-3.5-turbo",
        embedding_model: str = "text-embedding-3-small",
        persist_dir: str = "./chroma_store",
        collection_name: str = "licitaciones_kb",
    ):
        """
        api_key: OpenAI API key
        model_name: chat model for QA
        embedding_model: model for embeddings
        persist_dir: optional Chroma persistence directory
        """
        self.api_key = api_key or OPENAI_API_KEY
        self.model_name = model_name
        self.embedding_model = embedding_model
        self.persist_dir = persist_dir
        self.collection_name = collection_name

        # Se inicializa on-demand
        self._vectordb = None

    def extract_full_text(self, pdf_path: str) -> str:
        """
        Extrae y concatena el texto de todas las páginas de un PDF.
        """
        return parse_pdf_text(pdf_path)

    # def build_vectorstore(self, pdf_path: str):
    #     """
    #     Crea una base vectorial ChromaDB desde los chunks del PDF, usando OpenAI embeddings.
    #     """
    #     chunks = chunk_pdf(pdf_path)
    #     embedding_model = OpenAIEmbeddings(
    #         model=self.embedding_model,
    #         openai_api_key=self.api_key,
    #     )
    #     vectordb = Chroma.from_documents(
    #         chunks,
    #         embedding_model,
    #         persist_directory=self.persist_dir
    #     )
    #     return vectordb

    def get_llm(self, temperature: float = 0.0):
        """
        Retorna una instancia de ChatOpenAI para uso en QA.
        """
        return ChatOpenAI(
            model_name=self.model_name,
            temperature=temperature,
            openai_api_key=self.api_key,
        )

    # def get_retriever(self, pdf_path: str):
    #     """
    #     Retorna el retriever (Chroma) para QA o búsquedas contextuales.
    #     """
    #     vectordb = self.build_vectorstore(pdf_path)
    #     return vectordb.as_retriever()

    # def answer_query(self, pdf_path: str, query: str) -> str:
    #     """
    #     Responde una pregunta sobre el PDF usando RAG con RetrievalQA.
    #     """
    #     retriever = self.get_retriever(pdf_path)
    #     llm = self.get_llm()
    #     qa_chain = RetrievalQA.from_chain_type(
    #         llm=llm,
    #         retriever=retriever,
    #         chain_type="stuff",
    #         return_source_documents=False
    #     )
    #     result = qa_chain.invoke(query)
    #     return result["result"]
    
    # --- VectorStore ---
    def _ensure_vectordb(self):
        if self._vectordb is None:
            self._vectordb = ensure_chroma(
                collection_name=self.collection_name,
                persist_dir=self.persist_dir,
                embedding_model=self.embedding_model,
                api_key=self.api_key,
            )
        return self._vectordb

    def build_vectorstore(
        self,
        doc_paths: Dict[str, str],
        *,
        chunk_size: int = 800,
        chunk_overlap: int = 120,
        doc_types: Optional[Dict[str, str]] = None,
    ) -> Dict[str, str]:
        vectordb = self._ensure_vectordb()
        return index_documents(
            doc_paths=doc_paths,
            vectordb=vectordb,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            doc_types=doc_types,
        )

    # --- Retriever ---
    def get_retriever(
        self,
        *,
        k: int = 6,
        fetch_k: int = 24,
        lambda_mult: float = 0.7,
        filters: Optional[dict] = None,
        use_multi_query: bool = False,
    ):
        vectordb = self._ensure_vectordb()
        base = get_mmr_retriever(
            vectordb,
            k=k,
            fetch_k=fetch_k,
            lambda_mult=lambda_mult,
            filters=filters,
        )
        if not use_multi_query:
            return base
        llm = self.get_llm(temperature=0.0)
        return get_multi_query_retriever(base, llm)

    # --- Prompt y QA ---
    @staticmethod
    def _structured_prompt() -> PromptTemplate:
        template = """
Eres un analista legal/técnico para licitaciones. Responde en español, breve y estructurado.

Consulta del usuario:
{question}

Usa EXCLUSIVAMENTE la información del contexto recuperado (fragmentos). 
Si falta información, dilo claramente.

Devuelve en este formato:
- Resumen: ...
- Cumplimiento: (Sí/Parcial/No) + breve justificación
- Riesgos/alertas: ...
- Detalle clave: lista de puntos críticos
- Citas: referencia "doc_name - página - sección (si existe)"

Fragmentos:
{context}
"""
        return PromptTemplate(template=template, input_variables=["question", "context"])

    def answer_query(
        self,
        query: str,
        *,
        k: int = 6,
        fetch_k: int = 24,
        lambda_mult: float = 0.7,
        filters: Optional[dict] = None,
        use_multi_query: bool = False,
        return_sources: bool = True,
    ):
        retriever = self.get_retriever(
            k=k,
            fetch_k=fetch_k,
            lambda_mult=lambda_mult,
            filters=filters,
            use_multi_query=use_multi_query,
        )
        llm = self.get_llm(temperature=0.0)
        prompt = self._structured_prompt()

        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            retriever=retriever,
            chain_type="stuff",
            return_source_documents=return_sources,
            chain_type_kwargs={"prompt": prompt},
        )

        result = qa_chain.invoke({"query": query})
        out = {"answer": result.get("result", "")}
        if return_sources:
            srcs = result.get("source_documents", []) or []
            out["sources"] = [
                {
                    "doc_name": d.metadata.get("doc_name"),
                    "doc_id": d.metadata.get("doc_id"),
                    "page": d.metadata.get("page"),
                    "section": d.metadata.get("section"),
                    "source": d.metadata.get("source"),
                    "snippet": (d.page_content[:300] + "…") if len(d.page_content) > 300 else d.page_content,
                }
                for d in srcs
            ]
        return out