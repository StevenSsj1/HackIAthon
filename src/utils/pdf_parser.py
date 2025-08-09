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

def chunk_pdf(
    pdf_path: str,
    chunk_size_tokens: int = 800,
    chunk_overlap_tokens: int = 80,
    model_name: str = "gpt-3.5-turbo-16k",
    use_tiktoken: bool = True,
):
    """
    Carga el PDF y retorna una lista de documentos/chunks.

    - Por defecto usa un splitter por tokens (tiktoken) para respetar límites reales de contexto.
    - Si no está disponible tiktoken/soporte en LangChain, hace fallback a caracteres.
    """
    loader = PyPDFLoader(str(pdf_path))
    docs = loader.load()

    splitter = None
    if use_tiktoken:
        try:
            splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
                model_name=model_name,
                chunk_size=chunk_size_tokens,
                chunk_overlap=chunk_overlap_tokens,
            )
        except Exception:
            splitter = None

    if splitter is None:
        # Fallback a caracteres
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=max(1000, int(chunk_size_tokens * 3 / 2)),
            chunk_overlap=max(150, int(chunk_overlap_tokens * 3 / 2)),
            length_function=len,
        )

    chunks = splitter.split_documents(docs)
    return chunks
