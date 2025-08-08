import google.generativeai as genai
import os

class GeminiLLM:
    def __init__(self, api_key=None, model_name="models/gemini-1.5-flash-latest"):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError("Gemini API key not found. Set GEMINI_API_KEY env var or pass to constructor.")
        self.model_name = model_name
        genai.configure(api_key=self.api_key)
        self.model = genai.GenerativeModel(model_name)

    def generate(self, prompt, **kwargs):
        response = self.model.generate_content(prompt, **kwargs)
        return getattr(response, "text", None) or response.candidates[0].content.parts[0].text

    def get_embeddings(self, texts: list):
        """
        Devuelve los embeddings para una lista de textos usando Gemini.
        """
        response = genai.embed_content(
            model="models/embedding-001",
            content=texts,
            task_type="retrieval_document",
            title="Embedding para RAG"
        )
        # Gemini retorna un dict con la clave 'embedding', que es una lista de listas
        return response['embedding']
