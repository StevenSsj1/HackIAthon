import json
from langchain.text_splitter import RecursiveCharacterTextSplitter

class SectionLLMAgent:
    def __init__(self, llm, secciones_objetivo=None):
        """
        llm: instancia de OpenAIProvider (con llm.model_name ya configurado)
        secciones_objetivo: lista de nombres de secciones a extraer
        """
        self.llm = llm
        self.secciones = secciones_objetivo or [
            "garantías", "multas", "plazos", "presupuesto", "formas de pago",
            "objeto del contrato", "penalidades", "anexos", "requisitos técnicos",
            "condiciones legales", "condiciones económicas"
        ]
        # Splitter para textos largos
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=3000,
            chunk_overlap=300,
            length_function=len
        )

    def classify_sections(self, text: str) -> dict:
        # Fragmentamos para no exceder contexto
        chunks = self.splitter.split_text(text)
        acumulado = {sec: [] for sec in self.secciones}

        for chunk in chunks:
            prompt = (
                "Eres un asistente experto en contratos y pliegos de licitación.\n"
                "Del siguiente fragmento, extrae el contenido de estas secciones y retorna\n"
                "un JSON donde todas las secciones tengan siempre un string (puede estar vacío), nunca null:\n"
                f"{self.secciones}\n\n"
                f"Fragmento:\n{chunk}"
            )
            respuesta = self.llm.generate(
                prompt,
                temperature=0.0,
                max_tokens=2048
            )

            # Limpiar posibles fences de código
            r = respuesta.strip()
            if r.startswith("```json"):
                r = r.replace("```json", "").replace("```", "").strip()
            elif r.startswith("```"):
                r = r.replace("```", "").strip()

            try:
                parsed = json.loads(r)
            except json.JSONDecodeError:
                parsed = {sec: "" for sec in self.secciones}

            for sec in self.secciones:
                # parsed.get(sec, "") asegura nunca None; raw or "" cubre null explícitos
                raw = parsed.get(sec, "") or ""
                texto = raw.strip()
                if texto:
                    acumulado[sec].append(texto)

        # Unimos todos los fragmentos de cada sección en un solo string
        return {sec: "\n\n".join(acumulado[sec]) for sec in self.secciones}