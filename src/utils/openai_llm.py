import os
import openai
from src.config import OPENAI_API_KEY, MODEL_NAME, EMBEDDING_MODEL

class OpenAIProvider:
    def __init__(self, api_key=None, model_name=None, embedding_model=None):
        self.api_key = api_key or OPENAI_API_KEY
        self.model_name = model_name or MODEL_NAME
        self.embedding_model = embedding_model or EMBEDDING_MODEL
        if not self.api_key:
            raise ValueError(
                "OpenAI API key not found. Set OPENAI_API_KEY env var or pass to constructor."
            )
        openai.api_key = self.api_key

    def generate(self, prompt: str, temperature: float = 0.0, max_tokens: int = 512, **kwargs) -> str:
        """
        Genera texto usando el endpoint chat completions de OpenAI (v1.x).
        """
        response = openai.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs
        )
        # La respuesta mantiene la misma estructura 'choices'
        return response.choices[0].message.content.strip()

    def get_embeddings(self, texts: list) -> list:
        """
        Devuelve embeddings para una lista de textos usando el endpoint embeddings de OpenAI.
        """
        response = openai.embeddings.create(
            model=self.embedding_model,
            input=texts
        )
        return [d["embedding"] for d in response.data]