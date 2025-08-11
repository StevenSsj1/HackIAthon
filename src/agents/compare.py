import re
import math
import pandas as pd

_NUM = re.compile(r"[-+]?\d[\d.,]*")
_PCT = re.compile(r"(\d+(?:[.,]\d+)?)\s*%")
_MESES = re.compile(r"(\d+)\s*mes", flags=re.I)
_DIAS  = re.compile(r"(\d+)\s*d[ií]a", flags=re.I)

def _to_float(s: str) -> float | None:
    if not s: return None
    m = _NUM.search(s.replace(" ", ""))
    if not m: return None
    val = m.group(0).replace(".", "").replace(",", ".")
    try:
        return float(val)
    except:
        return None

def _pct_from_text(s: str) -> float | None:
    if not s: return None
    m = _PCT.search(s)
    if m:
        return float(m.group(1).replace(",", "."))
    # a veces: “garantía 5 / cinco por ciento”
    f = _to_float(s)
    return f if f and 0 < f <= 100 else None

def _plazo_dias(s: str) -> float | None:
    if not s: return None
    m_m = _MESES.search(s)
    m_d = _DIAS.search(s)
    dias = 0
    if m_m:
        dias += int(m_m.group(1)) * 30
    if m_d:
        dias += int(m_d.group(1))
    if dias == 0:
        f = _to_float(s)
        return f if f else None
    return float(dias)

class ComparatorAgent:
    def __init__(self): ...

    def compare(self, docs: dict) -> pd.DataFrame:
        # filas = secciones, columnas = docs (como ya tenías)
        df = pd.DataFrame(docs).T
        return df.T

    def compare_numeric(self, docs: dict, numeric_sections=None) -> pd.DataFrame:
        numeric_sections = numeric_sections or ["presupuesto", "plazos", "garantías"]
        data = {}
        for doc_name, sections in docs.items():
            vals = {}
            # presupuesto -> monto $
            pres = sections.get("presupuesto", "")
            vals["presupuesto_usd"] = _to_float(pres) or ""
            # plazos -> días
            pla = sections.get("plazos", "")
            vals["plazo_dias"] = _plazo_dias(pla) or ""
            # garantías -> %
            gar = sections.get("garantías", "")
            vals["garantia_pct"] = _pct_from_text(gar) or ""
            data[doc_name] = vals
        df = pd.DataFrame(data).T.reset_index().rename(columns={"index": "documento"})
        # añade columnas útiles
        for c in ["presupuesto_usd","plazo_dias","garantia_pct"]:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")
        return df

    # NUEVO: ranking simple (puedes cambiar pesos)
    def rank_offers(self, numeric_df: pd.DataFrame, w_price=0.45, w_time=0.35, w_guarantee=0.20) -> pd.DataFrame:
        df = numeric_df.copy()
        # normalizaciones: menor es mejor en precio/plazo; mayor es mejor en garantía
        for col in ["presupuesto_usd","plazo_dias"]:
            if col in df and df[col].notna().any():
                m, M = df[col].min(), df[col].max()
                df[col+"_norm"] = (M - df[col])/(M - m) if M>m else 1.0
            else:
                df[col+"_norm"] = 0.5
        if "garantia_pct" in df and df["garantia_pct"].notna().any():
            m, M = df["garantia_pct"].min(), df["garantia_pct"].max()
            df["garantia_pct_norm"] = (df["garantia_pct"] - m)/(M - m) if M>m else 1.0
        else:
            df["garantia_pct_norm"] = 0.5

        df["score"] = (
            w_price*df["presupuesto_usd_norm"] +
            w_time*df["plazo_dias_norm"] +
            w_guarantee*df["garantia_pct_norm"]
        )
        return df.sort_values("score", ascending=False).reset_index(drop=True)