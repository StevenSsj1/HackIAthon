import os
import json

import pytest

from langchain.text_splitter import RecursiveCharacterTextSplitter

from src.agents.section_llm import SectionLLMAgent


class FakeLLM:
    def __init__(self, model_name: str = "gpt-3.5-turbo-16k"):
        self.model_name = model_name
        self.calls = 0

    def generate(self, prompt: str, temperature: float = 0.0, max_tokens: int = 512, **kwargs) -> str:
        self.calls += 1
        # Respuesta JSON mínima que cumpla el contrato
        payload = {
            "garantías": "",
            "multas": "",
            "plazos": "",
            "presupuesto": "",
            "formas de pago": "",
            "objeto del contrato": "",
            "penalidades": "",
            "anexos": "",
            "requisitos técnicos": "",
            "condiciones legales": "",
            "condiciones económicas": "",
        }
        return json.dumps(payload)


def test_score_chunk_detects_categories():
    agent = SectionLLMAgent(llm=FakeLLM())
    text = "Este contrato incluye una multa y un presupuesto estimado."
    score, tags = agent._score_chunk(text)
    assert score > 0
    assert "legal" in tags
    assert "economic" in tags


def test_section_llm_filtering_reduces_calls(monkeypatch):
    # Ajustamos parámetros de filtrado para el test
    monkeypatch.setenv("SECTION_LLM_FILTER_TOP_PCT", "0.5")
    monkeypatch.setenv("SECTION_LLM_MIN_KEEP", "2")

    fake_llm = FakeLLM()
    agent = SectionLLMAgent(llm=fake_llm)

    # Forzamos un splitter determinista por caracteres para el test
    agent.splitter = RecursiveCharacterTextSplitter(
        chunk_size=50,
        chunk_overlap=0,
        length_function=len,
    )

    # Construimos 8 segmentos ~50 chars; 4 con términos legales/económicos, 4 de relleno
    relevant = [
        "La cláusula establece una multa por incumplimiento.",
        "El presupuesto del proyecto se fija en la oferta.",
        "Las garantías legales cubren daños y perjuicios.",
        "Las condiciones económicas incluyen formas de pago.",
    ]
    filler = [
        "Texto introductorio sin relevancia específica.",
        "Descripción general de la empresa proveedora.",
        "Notas varias sobre el cronograma tentativo.",
        "Observaciones sin contenido reglamentario.",
    ]
    text = "\n".join([val for pair in zip(relevant, filler) for val in pair])

    # Calculamos el número de chunks que generará el splitter con esta config
    all_chunks = agent.splitter.split_text(text)
    expected_keep = max(2, int(len(all_chunks) * 0.5))

    # Ejecutamos la clasificación (dispara llamadas al LLM sobre los chunks filtrados)
    _ = agent.classify_sections(text)

    assert fake_llm.calls == expected_keep


