import json
import re

class VerifyAgent:
    def __init__(self, min_length=30, llm=None):
        self.min_length = min_length
        self.llm = llm

    def _build_prompt(self, txt: str) -> str:
        return (
            "Analiza la sección de un contrato de licitación y devuelve hallazgos en formato JSON.\n"
            "Responde SOLO con JSON (lista), sin texto adicional.\n"
            "Cada hallazgo debe tener: \n"
            "  - tipo (legal|ambigüedad|contradicción|cláusula problemática|otro)\n"
            "  - descripcion (breve)\n"
            "  - evidencia (SOLO las primeras 10 palabras del texto citado, seguidas de '...')\n"
            "  - recomendacion (breve)\n"
            "  - severidad (baja|media|alta)\n"
            "Si no hay hallazgos, responde `[]`.\n\n"
            f"TEXTO:\n\"\"\"\n{txt}\n\"\"\"\n"
        )

    def validate(self, sections: dict) -> dict:
        results = {}
        for sec, txt in sections.items():
            alerts = []

            if not txt or len(txt.strip()) < self.min_length:
                alerts.append({
                    "tipo": "vacío",
                    "descripcion": "Vacío o insuficiente",
                    "evidencia": "",
                    "recomendacion": "Completar la sección con la información requerida.",
                    "severidad": "media"
                })
                results[sec] = alerts
                continue

            if not self.llm:
                results[sec] = []
                continue

            prompt = self._build_prompt(txt)
            raw = self.llm.generate(prompt)
            try:
                findings = json.loads(raw) if raw.strip() else []
                if not isinstance(findings, list):
                    findings = []
            except Exception:
                findings = []

            results[sec] = findings

        return results
