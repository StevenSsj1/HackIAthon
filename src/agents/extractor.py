from src.utils.pdf_parser import chunk_pdf, parse_pdf_text
from langchain_community.embeddings import OpenAIEmbeddings
from langchain_community.chat_models import ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA
from src.config import OPENAI_API_KEY

class ExtractorAgent:
    def __init__(
        self,
        api_key: str = None,
        model_name: str = "gpt-3.5-turbo",
        embedding_model: str = "text-embedding-3-small",
        persist_dir: str = None,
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

    def extract_full_text(self, pdf_path: str) -> str:
        """
        Extrae y concatena el texto de todas las páginas de un PDF.
        """
        return parse_pdf_text(pdf_path)

    def build_vectorstore(self, pdf_path: str):
        """
        Crea una base vectorial ChromaDB desde los chunks del PDF, usando OpenAI embeddings.
        """
        chunks = chunk_pdf(pdf_path)
        embedding_model = OpenAIEmbeddings(
            model=self.embedding_model,
            openai_api_key=self.api_key,
        )
        vectordb = Chroma.from_documents(
            chunks,
            embedding_model,
            persist_directory=self.persist_dir
        )
        return vectordb

    def get_llm(self, temperature: float = 0.0):
        """
        Retorna una instancia de ChatOpenAI para uso en QA.
        """
        return ChatOpenAI(
            model_name=self.model_name,
            temperature=temperature,
            openai_api_key=self.api_key,
        )

    def get_retriever(self, pdf_path: str):
        """
        Retorna el retriever (Chroma) para QA o búsquedas contextuales.
        """
        vectordb = self.build_vectorstore(pdf_path)
        return vectordb.as_retriever()

    def answer_query(self, pdf_path: str, query: str) -> str:
        """
        Responde una pregunta sobre el PDF usando RAG con RetrievalQA.
        """
        retriever = self.get_retriever(pdf_path)
        llm = self.get_llm()
        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            retriever=retriever,
            chain_type="stuff",
            return_source_documents=False
        )
        result = qa_chain.invoke(query)
        return result["result"]