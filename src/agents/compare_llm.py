from typing import Dict
import hashlib, json
import pandas as pd
from langchain_openai import ChatOpenAI
from src.config import MODEL_NAME

class CompareNarratorAgent:
    """
    Resume comparativo usando:
    - DF numérico (presupuesto, plazo, garantía, anticipo, multa, penalización)
    - DF de riesgos (totales, por tipo y severidad)
    - Extracto de “objeto del contrato”
    Cachea por hash del payload (orden estable por documento).
    Además expone un método `qa(...)` para responder preguntas
    en base a esos mismos datos (sin inventar).
    """
    def __init__(self, api_key: str, model_name: str = MODEL_NAME, temperature: float = 0.0):
        self.llm = ChatOpenAI(model=model_name, api_key=api_key, temperature=temperature)
        self._cache: Dict[str, str] = {}

    def _build_payload(
        self,
        numeric_df: pd.DataFrame | None,
        risk_df: pd.DataFrame | None,
        sections_by_doc: Dict[str, Dict[str,str]] | None
    ):
        # --- numérico (selección robusta y orden estable) ---
        num_cols_all = [
            "documento","presupuesto_usd","plazo_dias","garantia_pct",
            "anticipo_pct","multa_dia_pct","penal_tec_max_pct"
        ]
        if isinstance(numeric_df, pd.DataFrame) and not numeric_df.empty:
            keep = [c for c in num_cols_all if c in numeric_df.columns]
            num_min = numeric_df[keep].copy()
        else:
            num_min = pd.DataFrame(columns=num_cols_all)

        for c in num_cols_all:
            if c not in num_min.columns:
                num_min[c] = pd.NA
        for c in num_cols_all:
            if c != "documento":
                num_min[c] = pd.to_numeric(num_min[c], errors="coerce").round(3)
        if "documento" in num_min.columns:
            num_min["documento"] = num_min["documento"].astype(str)
            num_min = num_min.sort_values("documento")

        # --- riesgos (selección robusta y orden estable) ---
        risk_cols_all = [
            "documento","total_hallazgos","sev_baja","sev_media","sev_alta",
            "legal","ambiguedad","contradiccion","clausula_problematica","vacio","otro"
        ]
        if isinstance(risk_df, pd.DataFrame) and not risk_df.empty:
            keep_r = [c for c in risk_cols_all if c in risk_df.columns]
            risk_min = risk_df[keep_r].copy()
        else:
            risk_min = pd.DataFrame(columns=risk_cols_all)

        for c in risk_cols_all:
            if c not in risk_min.columns:
                risk_min[c] = pd.NA
        if "documento" in risk_min.columns:
            risk_min["documento"] = risk_min["documento"].astype(str)
            risk_min = risk_min.sort_values("documento")

        # --- objetos (recorte y orden estable) ---
        objs = {}
        for doc in (num_min["documento"].dropna().astype(str).tolist()
                    if "documento" in num_min.columns else []):
            txt = ""
            if sections_by_doc and doc in sections_by_doc:
                txt = (sections_by_doc[doc].get("objeto del contrato", "") or "")
            objs[doc] = txt[:600]

        return {
            "num": num_min.to_dict(orient="records"),
            "risk": risk_min.to_dict(orient="records"),
            "obj": objs,
        }

    def _cache_key(self, payload: Dict) -> str:
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.md5(raw.encode("utf-8")).hexdigest()

    def summarize(
        self,
        numeric_df: pd.DataFrame | None,
        risk_df: pd.DataFrame | None,
        sections_by_doc: Dict[str, Dict[str,str]] | None
    ) -> str:
        payload = self._build_payload(numeric_df, risk_df, sections_by_doc)
        key = self._cache_key(payload)
        if key in self._cache:
            return self._cache[key]

        # Mapa rápido de riesgos por documento
        doc2risk = {r.get("documento",""): r for r in (payload["risk"] or [])}

        # Bloque numérico
        num_lines = []
        for r in (payload["num"] or []):
            d = r.get("documento","?")
            num_lines.append(
                f"- {d}: presupuesto≈{r.get('presupuesto_usd','NA')}, "
                f"plazo≈{r.get('plazo_dias','NA')} días, garantía≈{r.get('garantia_pct','NA')}%, "
                f"anticipo≈{r.get('anticipo_pct','NA')}%, multa_día≈{r.get('multa_dia_pct','NA')}%, "
                f"penal.tec.≈{r.get('penal_tec_max_pct','NA')}%"
            )
        num_lines = "\n".join(num_lines)

        # Bloque riesgos
        risk_lines = []
        for d, r in doc2risk.items():
            risk_lines.append(
                f"- {d}: total={r.get('total_hallazgos',0)}, "
                f"alta={r.get('sev_alta',0)}, media={r.get('sev_media',0)}, baja={r.get('sev_baja',0)}; "
                f"tipos(lg={r.get('legal',0)}, amb={r.get('ambiguedad',0)}, cont={r.get('contradiccion',0)}, "
                f"clau={r.get('clausula_problematica',0)}, vac={r.get('vacio',0)})"
            )
        risk_lines = "\n".join(risk_lines) or "- (sin hallazgos reportados)"

        # Bloque objeto
        obj_lines = "\n".join(f"- {doc}: {txt}" for doc, txt in (payload["obj"] or {}).items())

        prompt = (
            "Eres analista de licitaciones. Con base en LOS DOS BLOQUES DE DATOS y los objetos de contrato, "
            "redacta un RESUMEN comparativo de 8–10 líneas:\n"
            "1) ¿Quién ofrece mejor relación presupuesto/plazo/garantía y condiciones (anticipo, multa diaria, penalización técnica)?\n"
            "2) ¿Quién presenta MENOS riesgos (pondera severidades)?\n"
            "3) Contrasta brevemente valores clave entre propuestas.\n"
            "4) Concluye con una recomendación razonada (no inventes valores).\n\n"
            "DATOS NUMÉRICOS:\n"
            f"{num_lines}\n\n"
            "DATOS DE RIESGOS:\n"
            f"{risk_lines}\n\n"
            "OBJETO (extractos):\n"
            f"{obj_lines}\n\n"
            "Resumen:"
        )

        out = self.llm.invoke(prompt, max_tokens=320).content.strip()
        self._cache[key] = out
        return out

    # ===================== QA SOBRE EL ANÁLISIS =====================
    def _build_qa_payload(
        self,
        numeric_df: pd.DataFrame | None,
        risk_df: pd.DataFrame | None,
        ranking_df: pd.DataFrame | None,
        sections_by_doc: Dict[str, Dict[str,str]] | None
    ) -> Dict:
        base = self._build_payload(numeric_df, risk_df, sections_by_doc)
        if isinstance(ranking_df, pd.DataFrame) and not ranking_df.empty:
            rk_cols = ["documento","score","presupuesto_usd","plazo_dias","garantia_pct"]
            keep = [c for c in rk_cols if c in ranking_df.columns]
            rk = ranking_df[keep].copy()
            if "documento" in rk.columns:
                rk["documento"] = rk["documento"].astype(str)
                rk = rk.sort_values(["score","documento"], ascending=[False, True])
            for c in ["score","presupuesto_usd","plazo_dias","garantia_pct"]:
                if c in rk.columns:
                    rk[c] = pd.to_numeric(rk[c], errors="coerce").round(4)
            rk_min = rk.to_dict(orient="records")
        else:
            rk_min = []

        base["ranking"] = rk_min
        return base

    def qa(
        self,
        question: str,
        numeric_df: pd.DataFrame | None,
        risk_df: pd.DataFrame | None,
        ranking_df: pd.DataFrame | None,
        sections_by_doc: Dict[str, Dict[str,str]] | None
    ) -> str:
        """
        Responde preguntas generales sobre el análisis (numéricos, riesgos, ranking y objeto).
        No inventa datos: si algo no está en el payload, indícalo explícitamente.
        """
        payload = self._build_qa_payload(numeric_df, risk_df, ranking_df, sections_by_doc)
        raw = json.dumps({"q": question, "data": payload}, ensure_ascii=False, sort_keys=True)
        key = hashlib.md5(raw.encode("utf-8")).hexdigest()
        if key in self._cache:
            return self._cache[key]

        system = (
            "Responde SOLO usando los datos provistos. Si la respuesta no está en los datos, di: "
            "\"No consta en el análisis\" y sugiere qué dato sería necesario. "
            "Cuando cites números, incluye el documento y la unidad (USD, días, %). "
            "Sé breve y directo (máx. 6–8 líneas)."
        )

        prompt = (
            f"Pregunta del usuario: {question}\n\n"
            f"=== NUMÉRICOS POR DOCUMENTO ===\n{json.dumps(payload.get('num', []), ensure_ascii=False)}\n\n"
            f"=== RIESGOS POR DOCUMENTO ===\n{json.dumps(payload.get('risk', []), ensure_ascii=False)}\n\n"
            f"=== RANKING (mayor score=mejor) ===\n{json.dumps(payload.get('ranking', []), ensure_ascii=False)}\n\n"
            f"=== OBJETO (extractos) ===\n{json.dumps(payload.get('obj', {}), ensure_ascii=False)}\n\n"
            "Respuesta:"
        )

        out = self.llm.invoke(
            [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            max_tokens=320
        ).content.strip()

        self._cache[key] = out
        return out
