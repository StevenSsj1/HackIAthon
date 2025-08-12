from __future__ import annotations
from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd

from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

from src.utils.clean_sheets import _canon_norm, _stitch, _pct_from_text, _plazo_dias, _to_float, _clean

# --- núcleo de alineación ---

class AlignmentAgent:
    """
    Compara Pliego vs Contrato (mismo oferente) por secciones canónicas:
      - Busca candidatos por metadata de chunks (rápido)
      - Fallback: retriever híbrido del contrato usando el texto del pliego como query
      - Compara numéricos (garantía %, plazos días, presupuesto) y semántica (cosine embeddings)
      - Devuelve DataFrames + narrativa
    """
    def __init__(
        self,
        llm,                                # tu OpenAIProvider (con .generate(prompt,...))
        extractor,                          # tu ExtractorAgent (para retrievers)
        api_key: str,
        embedding_model: str = "text-embedding-3-small",
        max_chars_stitch: int = 3500,
        topk_retriever: int = 5,
    ):
        self.llm = llm
        self.extractor = extractor
        self.embedder = OpenAIEmbeddings(model=embedding_model, api_key=api_key)
        self.max_chars_stitch = max_chars_stitch
        self.topk = topk_retriever

        self._retr_by_path = {}        # cache local de retrievers
        self._embed_cache = {}         # (pequeño cache para embeddings)

    # --- helpers de recuperación ---

    def _filter_by_section(self, chunks: List[Document], canon: str) -> List[Document]:
        canon = _canon_norm(canon)
        out = []
        for d in chunks or []:
            sec = _canon_norm(d.metadata.get("section") or "")
            if sec and canon in sec or sec == canon:
                out.append(d)
        return out

    def _candidate_from_chunks(self, chunks: List[Document], canon: str) -> Tuple[str, List[Document]]:
        hits = self._filter_by_section(chunks, canon)
        if not hits:
            # heurística: si no hay "section" en metadata, intenta con primera línea del chunk
            guess = []
            for d in chunks or []:
                head = (d.page_content or "").splitlines()[0].lower()
                if _canon_norm(canon.split()[0]) in _canon_norm(head):
                    guess.append(d)
            hits = guess
        if not hits:
            return "", []
        return _stitch(hits, max_chars=self.max_chars_stitch)
    
    def _get_retr(self, pdf_path: str):
        r = self._retr_by_path.get(pdf_path)
        if r is None:
            r = self.extractor.get_retriever(pdf_path)
            self._retr_by_path[pdf_path] = r
        return r

    def _retrieve_against(self, pdf_path: str, canon: str, guidance: str):
        retr = self._get_retr(pdf_path)         # 👈 reusa
        q = f"Sección {canon}. Busca cláusulas y condiciones exactas. Referencias numéricas y plazos."
        if guidance:
            q += " Texto de referencia: " + guidance[:400]
        docs = retr.invoke(q)[: self.topk]
        return _stitch(docs, max_chars=self.max_chars_stitch)

    # --- comparación ---

    def _embed(self, text: str):
        key = text[:4096]  # clave simple (o usa md5)
        v = self._embed_cache.get(key)
        if v is None:
            v = np.array(self.embedder.embed_query(text or ""), dtype="float32")
            self._embed_cache[key] = v
        return v

    def _cosine(self, a: str, b: str) -> float:
        if not a or not b: return 0.0
        va = np.array(self.embedder.embed_query(a), dtype="float32")
        vb = np.array(self.embedder.embed_query(b), dtype="float32")
        na = np.linalg.norm(va); nb = np.linalg.norm(vb)
        if na == 0 or nb == 0: return 0.0
        return float(np.dot(va, vb) / (na * nb))

    def _numeric_extract(self, txt: str) -> Dict[str, Optional[float]]:
        return {
            "garantia_pct": _pct_from_text(txt or ""),
            "plazo_dias": _plazo_dias(txt or ""),
            "presupuesto_usd": _to_float(txt or ""),
        }

    def _status_for(self, canon: str, nums_pliego: Dict, nums_contrato: Dict, sim: float) -> Tuple[str, str]:
        """
        Heurística:
         - Si ambos tienen valor numérico comparable (garantía/plazo/presupuesto), evaluamos “Más fuerte/Igual/Más débil”.
         - Si no hay números, usamos similitud semántica.
        """
        notes = []
        status = "Alineado"

        if canon in ("garantías", "garantia", "garantia de los productos o servicios"):
            p, c = nums_pliego.get("garantia_pct"), nums_contrato.get("garantia_pct")
            if p and c:
                if c + 1e-6 < p:
                    status = "Más débil"; notes.append(f"Contrato exige {c}% < Pliego {p}%")
                elif c > p + 1e-6:
                    status = "Más fuerte"; notes.append(f"Contrato exige {c}% > Pliego {p}%")
                else:
                    status = "Igual"
            elif not c:
                status = "Incompleto"; notes.append("Contrato no especifica garantía clara.")
        elif canon == "plazos":
            p, c = nums_pliego.get("plazo_dias"), nums_contrato.get("plazo_dias")
            if p and c:
                if c > p + 1e-6:
                    status = "Más laxo"; notes.append(f"Plazo contrato {c}d > Pliego {p}d")
                elif c < p - 1e-6:
                    status = "Más estricto"; notes.append(f"Plazo contrato {c}d < Pliego {p}d")
                else:
                    status = "Igual"
            elif not c:
                status = "Incompleto"; notes.append("Contrato no fija plazo claro.")
        elif canon == "presupuesto":
            p, c = nums_pliego.get("presupuesto_usd"), nums_contrato.get("presupuesto_usd")
            if p and c:
                # aquí solo informativo (en contrato a veces no está el total)
                if abs(c - p)/max(p,1) > 0.05:
                    status = "Desalineado"; notes.append(f"Diferencia >5% ({c} vs {p})")
                else:
                    status = "Alineado"
            elif not c:
                notes.append("Contrato no repite el presupuesto.")
        else:
            # usa similitud semántica
            if sim >= 0.83:
                status = "Alineado"
            elif sim >= 0.70:
                status = "Parcial"
            elif sim > 0:
                status = "Desalineado"
            else:
                status = "Sin coincidencia"

        if sim and canon not in ("presupuesto",):
            notes.append(f"sim≈{sim:.2f}")
        return status, "; ".join(notes)

    def compare_pair(
        self,
        *,
        pliego_name: str,
        contrato_name: str,
        sections: Dict[str, Dict[str, str]],    # state["sections"] limpio
        chunks: Dict[str, List[Document]],      # state["chunks"]
        doc_paths: Dict[str, str],              # state["doc_paths"]
        target_sections: Optional[List[str]] = None,
        llm_out_tokens: int = 280,
    ) -> Dict[str, object]:
        """
        Retorna:
          - alignment_table: DataFrame por sección con extractos + estado + referencias
          - numeric_alignment: DataFrame de numéricos y diferencias
          - alignment_narrative: string
        """
        secciones = target_sections or [
            "objeto del contrato", "garantías", "plazos", "presupuesto",
            "formas de pago", "condiciones legales", "penalidades",
            "requisitos técnicos", "seguros", "subcontratación", "garantía de los productos o servicios", "anexos"
        ]

        pli_texts = sections.get(pliego_name, {})
        con_texts = sections.get(contrato_name, {})

        rows = []
        num_rows = []

        for canon in secciones:
            # 1) texto base de pliego
            t_pliego = _clean(pli_texts.get(canon, "") or "")

            # 2) candidato del contrato: primero por metadata de chunks, si no retriever
            t_contrato, used_docs = self._candidate_from_chunks(chunks.get(contrato_name, []), canon)
            if not t_contrato:
                t_contrato, used_docs = self._retrieve_against(doc_paths[contrato_name], canon, t_pliego)

            # 3) si tampoco hay nada, deja vacío
            t_contrato = _clean(t_contrato)

            # 4) similitud y numéricos
            sim = self._cosine(t_pliego, t_contrato) if (t_pliego and t_contrato) else 0.0
            n_pli = self._numeric_extract(t_pliego)
            n_con = self._numeric_extract(t_contrato)

            status, note = self._status_for(canon, n_pli, n_con, sim)

            # 5) referencias (página/section) de contrato (y opcional pliego)
            ref_con = ""
            if used_docs:
                d0 = used_docs[0]
                ref_con = f"{d0.metadata.get('doc_name')} p.{int(d0.metadata.get('page',-1))+1 if d0.metadata.get('page') is not None else '?'} · {d0.metadata.get('section') or ''}"

            rows.append({
                "seccion": canon,
                "pliego_extracto": t_pliego[:800],
                "contrato_extracto": t_contrato[:800],
                "estado": status,
                "notas": note,
                "referencia_contrato": ref_con,
            })

            num_rows.append({
                "seccion": canon,
                "garantia_pliego_pct": n_pli["garantia_pct"],
                "garantia_contrato_pct": n_con["garantia_pct"],
                "plazo_pliego_dias": n_pli["plazo_dias"],
                "plazo_contrato_dias": n_con["plazo_dias"],
                "presupuesto_pliego": n_pli["presupuesto_usd"],
                "presupuesto_contrato": n_con["presupuesto_usd"],
                "sim_semantica": sim,
                "estado": status,
            })

        alignment_table  = pd.DataFrame(rows)
        numeric_alignment = pd.DataFrame(num_rows)

        # 6) narrativa breve con presupuesto (no meterás texto completo)
        tops = []
        for _, r in alignment_table.iterrows():
            tops.append(f"- {r['seccion']}: {r['estado']} ({r['notas']})")
            if len(tops) >= 10: break
        ctx = "\n".join(tops)
        prompt = (
            "Eres analista de contratación pública. Resume la ALINEACIÓN Pliego vs Contrato por secciones: "
            "señala convergencias, divergencias y riesgos contractuales. No inventes, usa solo lo indicado. "
            "Máx 8–10 líneas.\n\n"
            f"DATOS:\n{ctx}\n\nResumen:"
        )
        narrative = self.llm.generate(prompt, temperature=0.0, max_tokens=llm_out_tokens).strip()

        return {
            "alignment_table": alignment_table,
            "numeric_alignment": numeric_alignment,
            "alignment_narrative": narrative,
        }
