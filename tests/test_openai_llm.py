import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.config import OPENAI_API_KEY
from src.utils.openai_llm import OpenAIProvider

def test_generate():
    print("== Test: Generación de texto con OpenAIProvider ==")
    llm = OpenAIProvider(api_key=OPENAI_API_KEY)
    prompt = "Resume en una frase el objetivo de los procesos de licitación."
    respuesta = llm.generate(prompt)
    print("Respuesta:", respuesta)

def test_embeddings():
    print("== Test: Embeddings con OpenAIProvider ==")
    llm = OpenAIProvider(api_key=OPENAI_API_KEY)
    textos = [
        "Contrato de seguro de vida.",
        "Coberturas de incendio y líneas aliadas."
    ]
    embeddings = llm.get_embeddings(textos)
    print("Embeddings shape:", len(embeddings), len(embeddings[0]) if embeddings else 0)
    print("Primeros 5 valores del primer embedding:", embeddings[0][:5] if embeddings else [])

if __name__ == "__main__":
    test_generate()
    test_embeddings()

