from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
import fitz

def parse_pdf_text(pdf_path: str) -> str:
    doc = fitz.open(pdf_path)
    return "\n\n".join(f"<<<PAGE {i+1}>>>\n{page.get_text('text')}" for i, page in enumerate(doc))
    
def chunk_pdf(pdf_path: str, chunk_size=1200, chunk_overlap=120):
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
