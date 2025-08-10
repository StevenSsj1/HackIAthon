from typing import Dict
import hashlib, json
import pandas as pd
from langchain_openai import ChatOpenAI

class CompareNarratorAgent:
    """
    - Usa SOLO columnas numéricas + un extracto del OBJETO DEL CONTRATO (máx 400-600 chars).
    - Cachea por hash del contenido para no volver a llamar al LLM si nada cambió.
    """
    def __init__(self, api_key: str, model_name: str = "gpt-4o-mini", temperature: float = 0.0):
        self.llm = ChatOpenAI(model=model_name, api_key=api_key, temperature=temperature)
        self._cache: Dict[str, str] = {}

    def _build_payload(self, numeric_df: pd.DataFrame, sections_by_doc: Dict[str, Dict[str,str]]):
        # Solo lo necesario para el hash y para el prompt
        num_min = numeric_df[["documento","presupuesto_usd","plazo_dias","garantia_pct"]].copy()
        # redondea para estabilidad del hash
        for c in ["presupuesto_usd","plazo_dias","garantia_pct"]:
            if c in num_min.columns:
                num_min[c] = pd.to_numeric(num_min[c], errors="coerce").round(2)

        # corta objeto del contrato a 600 chars
        objs = {}
        for doc, secs in sections_by_doc.items():
            obj = (secs.get("objeto del contrato", "") or "")
            objs[doc] = obj[:600]

        return {
            "num": num_min.to_dict(orient="records"),
            "obj": objs,
        }

    def _cache_key(self, payload: Dict) -> str:
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.md5(raw.encode("utf-8")).hexdigest()

    def summarize(self, numeric_df: pd.DataFrame, sections_by_doc: Dict[str, Dict[str,str]]) -> str:
        payload = self._build_payload(numeric_df, sections_by_doc)
        key = self._cache_key(payload)
        if key in self._cache:
            return self._cache[key]

        # Construye el contexto compacto
        lines = []
        for row in payload["num"]:
            doc = row["documento"]
            pres  = row.get("presupuesto_usd", "NA")
            plazo = row.get("plazo_dias", "NA")
            gar   = row.get("garantia_pct", "NA")
            obj   = payload["obj"].get(doc, "")
            lines.append(f"- {doc}: presupuesto≈{pres}, plazo≈{plazo} días, garantía≈{gar}%. Objeto: {obj}")

        ctx = "\n".join(lines)
        prompt = (
            "Eres analista de licitaciones. Con base en los datos (presupuesto, plazo, garantía) "
            "y el objeto del contrato, redacta un RESUMEN comparativo entre oferentes. "
            "Indica quién presenta mejor relación valor/tiempo/garantía, riesgos y diferencias relevantes. "
            "Máx 8–10 líneas. No inventes valores.\n\n"
            f"DATOS:\n{ctx}\n\nResumen:"
        )

        # Limita tokens de salida para acelerar
        out = self.llm.invoke(prompt, max_tokens=300).content.strip()
        self._cache[key] = out
        return out