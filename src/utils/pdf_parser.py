from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

def parse_pdf_text(pdf_path: str) -> str:
    """
    Extrae y concatena el texto de todas las páginas de un PDF usando PyPDFLoader.
    Retorna todo el texto como string.
    """
    loader = PyPDFLoader(str(pdf_path))
    pages = loader.load()
    text = "\n".join(page.page_content for page in pages)
    return text

def chunk_pdf(pdf_path: str, chunk_size=1000, chunk_overlap=150):
    """
    Carga el PDF y retorna una lista de documentos/chunks, usando el splitter de LangChain.
    """
    loader = PyPDFLoader(str(pdf_path))
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len
    )
    chunks = splitter.split_documents(docs)
    return chunks
