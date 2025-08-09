import sys
import os
import pytest

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.config import OPENAI_API_KEY
from src.utils.openai_llm import OpenAIProvider


@pytest.mark.integration
def test_generate_integration():
    if not OPENAI_API_KEY:
        pytest.skip("OPENAI_API_KEY no configurada; se omite prueba de integración")

    llm = OpenAIProvider(api_key=OPENAI_API_KEY)
    prompt = "Dame una lista breve de multas típicas en contratos (3 ítems)."
    respuesta = llm.generate(prompt, max_tokens=128)
    print(respuesta)
    assert isinstance(respuesta, str)
    assert len(respuesta) > 0
  

