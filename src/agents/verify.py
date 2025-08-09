class VerifyAgent:
    def __init__(self, min_length=30, llm=None):
        """
        min_length: mínimo de caracteres para considerar que una sección NO está vacía.
        llm: opcional, instancia de un LLM para validación semántica (por ejemplo, GeminiLLM).
        """
        self.min_length = min_length
        self.llm = llm

    def validate(self, sections: dict) -> dict:
        """
        Analiza el dict {seccion: texto} y retorna un dict {seccion: [lista_de_alertas]}.
        """
        results = {}
        for sec, txt in sections.items():
            alerts = []
            if not txt or len(txt.strip()) < self.min_length:
                alerts.append("Vacío o insuficiente")
            if self.llm and txt and len(txt.strip()) >= self.min_length:
                risk_prompt = (
                    f"Lee la siguiente sección de un contrato de licitación:\n"
                    f"\"\"\"\n{txt}\n\"\"\"\n"
                    f"¿Detectas algún riesgo legal, ambigüedad, contradicción o cláusula problemática? "
                    f"Responde brevemente en español o indica 'Sin riesgos'."
                )
                llm_response = self.llm.generate(risk_prompt)
                if "sin riesgos" not in llm_response.lower():
                    alerts.append(f"Riesgo detectado: {llm_response.strip()}")
            results[sec] = alerts
        return results