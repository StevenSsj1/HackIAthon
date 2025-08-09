import sys
import os

# Ajusta el path para que funcione desde raíz del repo
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.agents.extractor import ExtractorAgent

def test_rag_extractor():
    print("\n== Test: Multi-Agent RAG Extractor ==")
    # Cambia la ruta al PDF de balance según tu carpeta data
    pdf_path = "data/documento_1754672375806.pdf"
    question = "¿Cuál es el total de activos de la empresa?"
    
    agent = ExtractorAgent()
    print(f"Pregunta: {question}")
    response = agent.answer_query(pdf_path, question)
    print("Respuesta RAG:", response)

    # Prueba otra pregunta relevante
    question2 = "¿Cuál es el valor del efectivo y equivalentes de efectivo?"
    response2 = agent.answer_query(pdf_path, question2)
    print("Pregunta:", question2)
    print("Respuesta RAG:", response2)

if __name__ == "__main__":
    test_rag_extractor()
