from src.utils.pdf_parser import chunk_pdf, parse_pdf_text
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
import pathlib, hashlib
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever
from langchain.chains import RetrievalQA
from src.config import OPENAI_API_KEY, MODEL_NAME, EMBEDDING_MODEL

class ExtractorAgent:
    def __init__(
        self,
        api_key: str = None,
        model_name: str = None,
        embedding_model: str = None,
        persist_dir: str = None,
    ):
        self.api_key = api_key or OPENAI_API_KEY
        self.model_name = model_name or MODEL_NAME
        self.embedding_model = embedding_model or EMBEDDING_MODEL
        self.persist_dir = persist_dir

    def extract_full_text(self, pdf_path: str) -> str:
        return parse_pdf_text(pdf_path)

    @staticmethod
    def _file_hash(path: str) -> str:
        data = pathlib.Path(path).read_bytes()
        return hashlib.md5(data).hexdigest()[:12]

    def build_vectorstore(self, pdf_path: str):
        file_id = self._file_hash(pdf_path)
        collection_name = f"mas_{file_id}"
        embedding = OpenAIEmbeddings(model=self.embedding_model, api_key=self.api_key)

        # Try to open existing collection first
        vectordb = Chroma(
            collection_name=collection_name,
            embedding_function=embedding,
            persist_directory=self.persist_dir or ".chroma",
        )
        if getattr(vectordb, "_collection", None) and vectordb._collection.count() > 0:
            return vectordb  # already built

        # Build once
        chunks = chunk_pdf(pdf_path)
        vectordb = Chroma.from_documents(
            chunks,
            embedding,
            collection_name=collection_name,
            persist_directory=self.persist_dir or ".chroma",
        )
        return vectordb

    def get_llm(self, temperature: float = 0.0):
        return ChatOpenAI(
            model=self.model_name,
            temperature=temperature,
            api_key=self.api_key,
        )

    def get_retriever(self, pdf_path: str):
        vectordb = self.build_vectorstore(pdf_path)
        emb_ret = vectordb.as_retriever(search_type="mmr", search_kwargs={"k": 8, "fetch_k": 20})
        stored = vectordb.get(include=["documents"])
        docs = stored["documents"] if stored and "documents" in stored else []
        if docs:
            bm25 = BM25Retriever.from_texts(docs)
            bm25.k = 8
            return EnsembleRetriever(retrievers=[bm25, emb_ret], weights=[0.55, 0.45])

        return emb_ret
    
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
