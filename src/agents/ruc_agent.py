from __future__ import annotations
import re, json
from typing import Dict, Any, Optional, Set, Callable
from src.scrapers.sri_ruc import RUCHTTPService, RUCServiceError

RUC_REGEX = re.compile(r"\b\d{13}\b")

class RUCComplianceAgent:
    def __init__(
        self,
        allowed_types: Optional[Set[str]] = None,
        http_timeout: int = 15,
        llm: Optional[object] = None,
        use_llm_check: bool = True,
    ):
        self.http = RUCHTTPService(timeout=http_timeout)
        self.allowed_types = {t.upper() for t in (allowed_types or set())}
        self.llm = llm
        self.use_llm_check = use_llm_check and (llm is not None)

    # ---------- helpers ----------
    def _extract_ruc(self, sections: Dict[str, str]) -> str:
        for txt in sections.values():
            if not txt:
                continue
            m = RUC_REGEX.search(txt)
            if m:
                return m.group(0)
        return ""

    def _contract_summary_from_sections(self, sections: Dict[str, str], max_chars=1200) -> str:
        prefer = [
            "objeto del contrato","objeto",
            "requisitos técnicos","requisitos tecnicos","especificaciones tecnicas",
            "alcance"
        ]
        blocks = []
        lower_map = {k.lower(): v for k, v in sections.items()}
        for key in prefer:
            for k, v in lower_map.items():
                if key in k and v:
                    blocks.append(v)
        if not blocks:
            blocks = [v for _, v in list(sections.items())[:2] if v]
        return ("\n\n".join(blocks).strip())[:max_chars]

    def _contract_summary_via_answer_query(self, answer_query: Callable[[str], str]) -> str:
        """
        Usa el RAG (ExtractorAgent.answer_query) para armar un resumen compacto.
        """
        qs = [
            "Resume en 5-7 líneas el OBJETO del contrato.",
            "Resume en 5-7 líneas el ALCANCE del contrato.",
            "Resume en 5-7 líneas los REQUISITOS TÉCNICOS o ESPECIFICACIONES TÉCNICAS."
        ]
        parts = []
        for q in qs:
            try:
                parts.append(answer_query(q).strip())
            except Exception:
                pass
        summary = "\n\n".join([p for p in parts if p])
        return summary[:1200]

    def _compat_llm(self, actividad: str, tipo: str, resumen_contrato: str) -> Dict[str, Any]:
        if not self.llm:
            return {"ok": True, "reason": ""}
        prompt = (
            "Eres analista de contratación pública. Responde en JSON con claves "
            "'ok' (true/false) y 'reason' (string breve). "
            "Determina si la ACTIVIDAD ECONÓMICA y el TIPO DE CONTRIBUYENTE del proveedor "
            "son compatibles con el OBJETO/ALCANCE del contrato.\n\n"
            f"TIPO_CONTRIBUYENTE: {tipo}\n"
            f"ACTIVIDAD_ECONOMICA_PRINCIPAL: {actividad}\n\n"
            f"OBJETO/ALCANCE/REQUISITOS (resumen):\n{resumen_contrato}\n\n"
            "Si son compatibles → ok:true; si no → ok:false y explica en 'reason'. "
            "Responde SOLO el JSON."
        )
        try:
            raw = self.llm.generate(prompt, temperature=0.0, max_tokens=240)
            s = (raw or "").strip()
            i, j = s.find("{"), s.rfind("}")
            if i != -1 and j != -1 and j > i:
                data = json.loads(s[i:j+1])
                return {"ok": bool(data.get("ok", True)), "reason": (data.get("reason") or "").strip()}
        except Exception:
            pass
        return {"ok": True, "reason": ""}

    # ---------- API ----------
    def run(
        self,
        sections: Dict[str, str],
        answer_query_fn: Optional[Callable[[str], str]] = None  # <<— NUEVO
    ) -> Dict[str, Any]:
        ruc = self._extract_ruc(sections)
        if not ruc:
            return {"ok": False, "reason": "No se encontró RUC en el documento."}
        if not RUC_REGEX.fullmatch(ruc):
            return {"ok": False, "ruc": ruc, "reason": "Formato inválido: el RUC debe tener 13 dígitos."}

        # SRI
        try:
            data_list = self.http.get_contribuyente(ruc)
        except RUCServiceError as e:
            return {"ok": False, "ruc": ruc, "reason": str(e)}
        if not data_list:
            return {"ok": False, "ruc": ruc, "reason": "RUC no encontrado en el SRI."}

        d = data_list[0] or {}
        razon = d.get("razonSocial", "") or ""
        estado = d.get("estadoContribuyenteRuc", "") or d.get("estadoContribuyente", "") or ""
        actividad = d.get("actividadEconomicaPrincipal", "") or ""
        tipo = (d.get("tipoContribuyente", "") or "").upper()
        regimen = d.get("regimen", "") or ""
        categoria = d.get("categoria", "") or ""

        # Regla dura (si aplica)
        allowed_rule: Optional[bool] = None
        reasons = []
        if self.allowed_types:
            allowed_rule = tipo in self.allowed_types
            if allowed_rule is False:
                reasons.append("Tipo de contribuyente no permitido por la política definida.")

        # Resumen via RAG (preferente) o por secciones
        resumen = ""
        if answer_query_fn:
            resumen = self._contract_summary_via_answer_query(answer_query_fn)
        if not resumen:
            resumen = self._contract_summary_from_sections(sections)

        # Chequeo semántico con LLM (si está activo)
        llm_ok, llm_reason = True, ""
        if self.use_llm_check:
            r = self._compat_llm(actividad=actividad, tipo=tipo, resumen_contrato=resumen)
            llm_ok, llm_reason = bool(r.get("ok", True)), r.get("reason", "") or ""
            if not llm_ok and llm_reason:
                reasons.append(llm_reason)

        final_ok = (allowed_rule is not False) and llm_ok
        reason = "; ".join([x for x in reasons if x]) or None

        return {
            "ok": final_ok,
            "ruc": ruc,
            "details": {
                "razonSocial": razon,
                "estado": estado,
                "actividadPrincipal": actividad,
                "tipoContribuyente": tipo,
                "regimen": regimen,
                "categoria": categoria,
                "resumenContrato": resumen,
            },
            "allowed_for_contract": allowed_rule,
            "reason": reason,
        }