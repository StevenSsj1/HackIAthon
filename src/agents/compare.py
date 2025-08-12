import re, json, hashlib, os
import pandas as pd
from typing import Dict, List, Any, Optional
from langchain_openai import ChatOpenAI
from src.config import MODEL_NAME

# ---------- Utilidades de parsing base ----------
_NUM = re.compile(r"[-+]?\d[\d.,]*")
_PCT = re.compile(r"(\d+(?:[.,]\d+)?)\s*%")
_MESES = re.compile(r"(\d+)\s*mes", flags=re.I)
_DIAS  = re.compile(r"(\d+)\s*d[ií]a", flags=re.I)

def _to_float(s: str) -> Optional[float]:
    """Extrae un número del string y lo pasa a float; None si no hay."""
    if not s:
        return None
    m = _NUM.search(s.replace(" ", ""))
    if not m:
        return None
    val = m.group(0).replace(".", "").replace(",", ".")
    try:
        return float(val)
    except Exception:
        return None

def _pct_from_text(s: str) -> Optional[float]:
    """Extrae % desde el texto; si no hay '%', intenta número y valida 0–100."""
    if not s:
        return None
    m = _PCT.search(s)
    if m:
        try:
            return float(m.group(1).replace(",", "."))
        except Exception:
            return None
    f = _to_float(s)
    return f if f and 0 < f <= 100 else None

def _plazo_dias(s: str) -> Optional[float]:
    """Convierte '12 meses' o '360 días' a días; si solo hay número, lo usa tal cual."""
    if not s:
        return None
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

def _safe_get(d: Dict[str, Any], key: str) -> str:
    """Obtiene texto seguro de un dict ('' si falta / no es str)."""
    v = d.get(key)
    return v if isinstance(v, str) else ("" if v is None else str(v))

def _clean_json(s: str) -> str:
    """Quita fences ```json ... ``` si vinieran y recorta basura antes/después."""
    s = s.strip()
    if s.startswith("```"):
        s = s.strip("`")
        # puede venir como "json\n{...}"
        if s.lower().startswith("json"):
            s = s[4:].strip()
    # heurística simple: si hay múltiples llaves, recorta al primer {...}
    first = s.find("{")
    last  = s.rfind("}")
    if first != -1 and last != -1 and last > first:
        return s[first:last+1]
    return s

# ---------- Agente ----------
class ComparatorAgent:
    """
    - Si se provee api_key, usa LLM para extraer numéricos (JSON estricto) con caché por doc.
    - Si no, usa regex/heurísticas como fallback.
    """
    def __init__(self, api_key: Optional[str] = None, model_name: str = MODEL_NAME, temperature: float = 0.0):
        self._num_cache_disk_path = os.path.join(".cache", "num_extract.jsonl")
        os.makedirs(".cache", exist_ok=True)
        self._num_cache_disk = {}
        try:
            with open(self._num_cache_disk_path, "r", encoding="utf-8") as f:
                for line in f:
                    obj = json.loads(line)
                    self._num_cache_disk[obj["key"]] = obj["data"]
        except Exception:
            pass

        self.llm = ChatOpenAI(model=model_name, api_key=api_key, temperature=temperature) if api_key else None
        self._num_cache: Dict[str, Dict[str, Any]] = {}

    def _save_num_cache_disk(self, key, data):
        self._num_cache_disk[key] = data
        try:
            with open(self._num_cache_disk_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "data": data}, ensure_ascii=False) + "\n")
        except Exception:
            pass

    # ------------------- Comparación de texto bruto -------------------
    def compare(self, docs: dict) -> pd.DataFrame:
        """Devuelve la tabla seccion×documento (igual que antes)."""
        df = pd.DataFrame(docs).T
        return df.T

    # ------------------- Extracción NUMÉRICA -------------------
    def _llm_payload_hash(self, sections: Dict[str, str]) -> str:
        """Arma payload compacto y devuelve hash estable para caché."""
        keys = ["presupuesto","plazos","garantías","anticipo","multas y penalizaciones","multas","penalidades","objeto del contrato"]
        payload = {k: (sections.get(k) or "")[:1200] for k in keys}
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        return hashlib.md5(raw.encode("utf-8")).hexdigest()

    def _llm_prompt(self, sections: Dict[str, str]) -> str:
        """Prompt MUY estricto para JSON + reglas de conversión."""
        pres = sections.get("presupuesto","")
        pla  = sections.get("plazos","")
        gar  = sections.get("garantías","")
        ant  = sections.get("anticipo","")
        mulA = sections.get("multas y penalizaciones","")
        mulB = sections.get("multas","")
        mulC = sections.get("penalidades","")
        obj  = sections.get("objeto del contrato","")

        # compactar multas en un bloque
        multas = "\n".join(x for x in [mulA, mulB, mulC] if x)

        return (
            "Extrae los SIGUIENTES CAMPOS como JSON (objeto único). Reglas:\n"
            "- Usa SOLO números (sin comas ni separadores). Decimales con punto.\n"
            "- Si el plazo está en meses, conviértelo a días (mes=30 días).\n"
            "- Si hay rangos, elige el valor principal: multa_dia_pct (por día), penal_tec_max_pct (máximo %), garantia_pct (fiel cumplimiento si se indica).\n"
            "- Si no existe un dato, usa null.\n"
            "- Campos EXACTOS del JSON (en este orden):\n"
            "  {\"presupuesto_usd\": <number|null>, \"plazo_dias\": <number|null>, \"garantia_pct\": <number|null>, "
            "\"anticipo_pct\": <number|null>, \"multa_dia_pct\": <number|null>, \"penal_tec_max_pct\": <number|null>}\n"
            "Responde SOLO el JSON sin texto adicional.\n\n"
            f"[PRESUPUESTO]\n{pres}\n\n"
            f"[PLAZOS]\n{pla}\n\n"
            f"[GARANTÍAS]\n{gar}\n\n"
            f"[ANTICIPO]\n{ant}\n\n"
            f"[MULTAS]\n{multas}\n\n"
            f"[OBJETO]\n{obj[:400]}\n"
        )

    def _llm_extract_numeric(self, sections: Dict[str, str]) -> Optional[Dict[str, Any]]:
        """Llama al LLM una vez por doc; retorna dict numérico o None."""
        if not self.llm:
            return None
        key = self._llm_payload_hash(sections)
        if key in self._num_cache:
            return self._num_cache[key]
        if key in self._num_cache_disk:
            self._num_cache[key] = self._num_cache_disk[key]
            return self._num_cache[key]
        prompt = self._llm_prompt(sections)
        try:
            out = self.llm.invoke(prompt, max_tokens=180).content
            js = _clean_json(out)
            data = json.loads(js)
            # normaliza tipos
            for k in ["presupuesto_usd","plazo_dias","garantia_pct","anticipo_pct","multa_dia_pct","penal_tec_max_pct"]:
                v = data.get(k, None)
                if v in ("", "null", None):
                    data[k] = None
                else:
                    try:
                        data[k] = float(v)
                    except Exception:
                        data[k] = None
            self._num_cache[key] = data
            self._save_num_cache_disk(key, data)
            return data
        except Exception:
            return None
        
    def _llm_extract_numeric_batch(self, docs: dict, batch_size: int = 4) -> dict[str, dict]:
        out = {}
        names = list(docs.keys())
        for i in range(0, len(names), batch_size):
            part = names[i:i+batch_size]
            blocks = []
            for nm in part:
                s = docs[nm] or {}
                # recorta para mantener tokens bajos
                pres = (s.get("presupuesto","") or "")[:800]
                pla  = (s.get("plazos","") or "")[:800]
                gar  = (s.get("garantías","") or "")[:800]
                ant  = (s.get("anticipo","") or "")[:600]
                muls = "\n".join([
                    (s.get("multas y penalizaciones","") or "")[:600],
                    (s.get("multas","") or "")[:600],
                    (s.get("penalidades","") or "")[:600],
                ]).strip()
                obj  = (s.get("objeto del contrato","") or "")[:300]
                blocks.append(
                    f'[[DOC "{nm}"]]\n'
                    f'[PRESUPUESTO]\n{pres}\n\n[PLAZOS]\n{pla}\n\n[GARANTÍAS]\n{gar}\n\n'
                    f'[ANTICIPO]\n{ant}\n\n[MULTAS]\n{muls}\n\n[OBJETO]\n{obj}\n'
                )

            prompt = (
                "Devuelve UN SOLO JSON objeto cuyas claves son los nombres DOC. Para cada DOC, usa exactamente:\n"
                '{"presupuesto_usd": number|null, "plazo_dias": number|null, "garantia_pct": number|null, '
                '"anticipo_pct": number|null, "multa_dia_pct": number|null, "penal_tec_max_pct": number|null}.\n'
                "Convierte meses→días (1 mes=30). Números sin símbolos. Si falta dato→null. SOLO JSON.\n\n"
                + "\n".join(blocks)
            )
            resp = self.llm.invoke(prompt, max_tokens=450).content
            data = json.loads(_clean_json(resp))

            for nm in part:
                rec = data.get(nm, {}) or {}
                norm = {}
                for k in ["presupuesto_usd","plazo_dias","garantia_pct","anticipo_pct","multa_dia_pct","penal_tec_max_pct"]:
                    v = rec.get(k, None)
                    try: norm[k] = float(v) if v not in ("", None) else None
                    except: norm[k] = None
                out[nm] = norm
                # llena caches
                key = self._llm_payload_hash(docs[nm])
                self._num_cache[key] = norm
                self._save_num_cache_disk(key, norm)
        return out

    def _regex_numeric_from_sections(self, sections: Dict[str, str]) -> Dict[str, Any]:
        """Fallback rápido tipo ‘antes’: toma el primer número razonable por sección."""
        pres = _safe_get(sections, "presupuesto")
        pla  = _safe_get(sections, "plazos")
        gar  = _safe_get(sections, "garantías")
        ant  = _safe_get(sections, "anticipo")
        mul  = _safe_get(sections, "multas y penalizaciones") or _safe_get(sections, "multas") or _safe_get(sections, "penalidades")
        return {
            "presupuesto_usd": _to_float(pres),
            "plazo_dias": _plazo_dias(pla),
            "garantia_pct": _pct_from_text(gar),
            "anticipo_pct": _pct_from_text(ant),
            "multa_dia_pct": _pct_from_text(mul),
            "penal_tec_max_pct": _pct_from_text(mul),
        }

    def compare_numeric(self, docs: dict, numeric_sections: Optional[List[str]] = None, use_llm: bool = True) -> pd.DataFrame:
        """
        Devuelve DF con columnas:
          documento, presupuesto_usd, plazo_dias, garantia_pct, anticipo_pct, multa_dia_pct, penal_tec_max_pct
        - Si use_llm=True y hay api_key, usa extracción con LLM; si falla, hace fallback regex.
        - Todo queda como float (o NaN) para no romper gráficos.
        """
        results = {}
        llm_candidates = {}

        for doc_name, sections in (docs or {}).items():
            regex = self._regex_numeric_from_sections(sections)
            filled = sum(v is not None for v in (regex["presupuesto_usd"], regex["plazo_dias"], regex["garantia_pct"]))
            if not (use_llm and self.llm):
                results[doc_name] = regex
                continue
            if filled >= 2:
                results[doc_name] = regex  # suficiente, sin LLM
            else:
                # Intenta caché LLM (RAM+disco) y, si no hay, márcalo para batch
                cached = self._llm_extract_numeric(sections)  # esto ahora mirará disco también (ver #2)
                if cached:
                    results[doc_name] = cached
                else:
                    llm_candidates[doc_name] = sections

        if llm_candidates:
            batch = self._llm_extract_numeric_batch(llm_candidates, batch_size=3)
            for nm, rec in batch.items():
                results[nm] = rec

        # construir df desde 'results'
        rows = [{**results[nm], "documento": nm} for nm in (docs or {}).keys()]
        df = pd.DataFrame(rows)
        # tipar seguro
        for c in ["presupuesto_usd","plazo_dias","garantia_pct","anticipo_pct","multa_dia_pct","penal_tec_max_pct"]:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")
            else:
                df[c] = pd.NA
        return df

    # ------------------- Riesgos (Verify) -------------------
    def build_risk_df(self, alerts_by_doc: Dict[str, Dict[str, List[dict]]]) -> pd.DataFrame:
        """
        {doc: {seccion: [hallazgos]}} -> DF por documento con conteos por tipo y severidad.
        """
        rows = []
        for doc, sec_map in (alerts_by_doc or {}).items():
            tipo_counts = {"vacío":0, "legal":0, "ambigüedad":0, "contradicción":0, "cláusula problemática":0, "otro":0}
            sev_counts  = {"baja":0, "media":0, "alta":0}
            total = 0
            for _sec, findings in (sec_map or {}).items():
                if not isinstance(findings, list):
                    continue
                for f in findings:
                    if not isinstance(f, dict):
                        continue
                    total += 1
                    t = (f.get("tipo") or "").strip().lower()
                    s = (f.get("severidad") or "").strip().lower()

                    if t in tipo_counts:
                        tipo_counts[t] += 1
                    else:
                        tipo_counts["otro"] += 1

                    if s in sev_counts:
                        sev_counts[s] += 1
            rows.append({
                "documento": doc,
                "total_hallazgos": total,
                "vacio": tipo_counts["vacío"],
                "legal": tipo_counts["legal"],
                "ambiguedad": tipo_counts["ambigüedad"],
                "contradiccion": tipo_counts["contradicción"],
                "clausula_problematica": tipo_counts["cláusula problemática"],
                "otro": tipo_counts["otro"],
                "sev_baja": sev_counts["baja"],
                "sev_media": sev_counts["media"],
                "sev_alta": sev_counts["alta"],
            })
        if not rows:
            return pd.DataFrame(columns=[
                "documento","total_hallazgos","vacio","legal","ambiguedad","contradiccion",
                "clausula_problematica","otro","sev_baja","sev_media","sev_alta"
            ])
        return pd.DataFrame(rows)

    # ------------------- Ranking -------------------
    def rank_offers(self, numeric_df: Optional[pd.DataFrame], w_price=0.45, w_time=0.35, w_guarantee=0.20) -> pd.DataFrame:
        """
        Ranking con normalizaciones (precio/plazo: menor=mejor; garantía: mayor=mejor).
        Maneja NaN y columnas faltantes.
        """
        df = numeric_df.copy() if isinstance(numeric_df, pd.DataFrame) else pd.DataFrame()
        if df.empty:
            return pd.DataFrame(columns=[
                "documento","presupuesto_usd","plazo_dias","garantia_pct",
                "anticipo_pct","multa_dia_pct","penal_tec_max_pct","score"
            ])
        for col in ["presupuesto_usd","plazo_dias"]:
            if col not in df.columns:
                df[col] = pd.NA
            df[col] = pd.to_numeric(df[col], errors="coerce")
            if df[col].notna().any():
                m, M = df[col].min(), df[col].max()
                df[col+"_norm"] = (M - df[col])/(M - m) if (pd.notna(M) and pd.notna(m) and M>m) else 1.0
            else:
                df[col+"_norm"] = 0.5
        if "garantia_pct" not in df.columns:
            df["garantia_pct"] = pd.NA
        df["garantia_pct"] = pd.to_numeric(df["garantia_pct"], errors="coerce")
        if df["garantia_pct"].notna().any():
            m, M = df["garantia_pct"].min(), df["garantia_pct"].max()
            df["garantia_pct_norm"] = (df["garantia_pct"] - m)/(M - m) if (pd.notna(M) and pd.notna(m) and M>m) else 1.0
        else:
            df["garantia_pct_norm"] = 0.5

        df["score"] = (
            w_price*df["presupuesto_usd_norm"] +
            w_time*df["plazo_dias_norm"] +
            w_guarantee*df["garantia_pct_norm"]
        )
        cols = ["documento","presupuesto_usd","plazo_dias","garantia_pct","anticipo_pct","multa_dia_pct","penal_tec_max_pct","score"]
        for c in cols:
            if c not in df.columns:
                df[c] = pd.NA
        return df.sort_values("score", ascending=False).reset_index(drop=True)[cols]
