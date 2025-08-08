# src/agents/comparator_agent.py

import pandas as pd

class ComparatorAgent:
    def __init__(self):
        pass

    def compare(self, docs: dict) -> pd.DataFrame:
        """
        docs: dict {nombre_doc: {seccion: texto, ...}, ...}
        Retorna un DataFrame con filas=secciones, columnas=docs.
        """
        df = pd.DataFrame(docs).T
        return df.T

    def compare_numeric(self, docs: dict, numeric_sections=None) -> pd.DataFrame:
        """
        Extrae solo ciertas secciones numéricas para comparación rápida.
        """
        numeric_sections = numeric_sections or ["presupuesto", "plazos", "garantías"]
        data = {}
        for doc_name, sections in docs.items():
            vals = {}
            for sec in numeric_sections:
                content = sections.get(sec, "")
                import re
                nums = re.findall(r"\d[\d.,]*", content)
                vals[sec] = nums[0] if nums else ""
            data[doc_name] = vals
        return pd.DataFrame(data)
