from __future__ import annotations
import re
import unicodedata
from typing import Dict, List, Tuple, Optional

# ---------- Helpers ----------

def _norm(s: str) -> str:
    s = unicodedata.normalize("NFD", s).encode("ascii", "ignore").decode("ascii")
    return s.lower().strip()

def _is_toc_line(ln: str) -> bool:
    ln = ln.strip()
    # "... 9", "..... 10", "TÍTULO 3", "1.2.3   12"
    return (
        bool(re.search(r"\.{2,}\s*\d+\s*$", ln)) or
        bool(re.search(r"\s\d+\s*$", ln)) or
        bool(re.match(r"^\s*(\d+(?:\.\d+)*)(?:\s+.+)?\s+\d+\s*$", ln))
    )

def _is_all_caps(ln: str) -> bool:
    letters = re.sub(r"[^A-Za-zÁÉÍÓÚÜÑ]", "", ln)
    return len(letters) >= 4 and sum(ch.isupper() for ch in letters) / len(letters) >= 0.9

def _looks_like_toc_block(body: str) -> bool:
    """Check only the body (content after the heading)."""
    body = body.strip()
    if not body:
        return True

    lines = [l for l in body.splitlines() if l.strip()]
    n = len(lines)
    digits = sum(c.isdigit() for c in body)
    letters = sum(c.isalpha() for c in body)

    toc_lines = sum(1 for l in lines if _is_toc_line(l) or _is_all_caps(l))
    digits_ratio = digits / max(1, digits + letters)

    # if first body line already looks TOC-ish, reject
    if lines:
        first = lines[0]
        if _is_toc_line(first) or (_is_all_caps(first) and len(first) <= 40):
            return True

    if len(body) < 250 and (toc_lines >= 1 or digits_ratio >= 0.15):
        return True
    if n > 0 and (toc_lines / n) >= 0.40:
        return True
    if digits_ratio >= 0.30 and n <= 6:
        return True
    return False

def looks_like_toc(block: str) -> bool:
    lines = [l for l in block.splitlines() if l.strip()]
    if not lines:
        return False
    tocish = sum(1 for l in lines if _is_toc_line(l) or _is_all_caps(l))
    return (tocish / max(1, len(lines))) >= 0.40

def is_early_page(block: str, early_pages: int = 3) -> bool:
    m = re.search(r"<<<PAGE\s+(\d+)>>>", block)
    return bool(m and int(m.group(1)) <= early_pages)

def score_section(block: str) -> float:
    # score the body, not the heading line
    lines = block.splitlines()
    body = "\n".join(lines[1:]).strip() if len(lines) > 1 else block

    n_chars = len(body)
    n_sent  = len(re.findall(r"[\.!?;:]", body))
    n_lower = sum(ch.islower() for ch in body)
    n_upper = sum(ch.isupper() for ch in body)
    n_digits = len(re.findall(r"\d", body))
    n_dots   = len(re.findall(r"\.{2,}", body))

    return (
        n_chars * 1.0 +
        n_sent  * 220.0 +
        n_lower * 0.2
        - n_upper * 0.05
        - n_digits * 4.5
        - n_dots * 60.0
    )

TOC_TOKENS = [
    "indice", "índice", "contenido", "tabla de contenido",
    "table of contents", "sumario", "contenido general"
]

def detect_document_toc(full_text: str, first_pages: int = 4) -> bool:
    """Decide if the document actually has a TOC in the first pages."""
    m = re.search(r"<<<PAGE\s+{}>>>".format(first_pages + 1), full_text)
    head = full_text[:m.start()] if m else full_text[:3000]

    text_norm = _norm(head)
    if any(t in text_norm for t in TOC_TOKENS):
        return True

    lines = [l for l in head.splitlines() if l.strip()]
    if not lines:
        return False
    tocish = sum(1 for l in lines if _is_toc_line(l) or _is_all_caps(l))
    return (tocish / max(1, len(lines))) >= 0.35

# ---------- Heading dictionaries ----------

SECTION_ALIASES: Dict[str, List[str]] = {
    "garantías": ["garantias", "garantia", "garantía", "garantias del contrato"],
    "multas": ["multas", "penalidades por mora"],
    "plazos": ["plazo", "plazos"],
    "presupuesto": ["presupuesto", "precio del contrato", "monto", "valor referencial", "presupuesto y valor estimado"],
    "formas de pago": ["forma de pago", "formas de pago", "pagos", "regimen de pagos", "régimen de pagos y facturación", "facturacion"],
    "objeto del contrato": ["objeto del contrato", "objeto", "alcance"],
    "penalidades": ["penalidades", "sanciones", "clausulas penales", "penalidades previstas"],
    "anexos": ["anexos", "anexo", "adjuntos"],
    "requisitos técnicos": ["requisitos tecnicos", "especificaciones tecnicas", "requisitos"],
    "condiciones legales": ["condiciones legales", "disposiciones legales", "marco legal"],
    "condiciones económicas": ["condiciones economicas", "condiciones económicas"],
    "seguros": ["seguros"],
    "subcontratación": ["subcontratacion", "subcontratación"],
    "garantía de los productos o servicios": ["garantia de los productos o servicios", "garantia de productos", "garantia de servicios"],
}

def _build_heading_regex() -> re.Pattern:
    tokens: List[str] = []
    for canon, variants in SECTION_ALIASES.items():
        tokens.extend([canon] + variants)
    pat = r"^(?:\d+(?:\.\d+)*)?\s*(%s)\s*[:\-–]?\s*$" % "|".join(map(re.escape, tokens))
    return re.compile(pat, flags=re.IGNORECASE | re.MULTILINE)

HEADING_RX = _build_heading_regex()

# Optional: generic numbered headings like "7. GARANTÍAS"
NUMBERED_RX = re.compile(
    r"^\s*\d+\.\s+[A-ZÁÉÍÓÚÜÑ][A-ZÁÉÍÓÚÜÑ\s]+$",
    flags=re.MULTILINE
)

def _canon_from_token(token_norm: str) -> str:
    for canon, variants in SECTION_ALIASES.items():
        if token_norm == _norm(canon) or token_norm in map(_norm, variants):
            return canon
    return ""

# ---------- Core extraction ----------

def extract_by_headings(full_text: str) -> Dict[str, str]:
    text = full_text
    lines = text.splitlines(keepends=True)

    has_toc = detect_document_toc(full_text)
    use_numbered = bool(NUMBERED_RX.search(full_text))
    rx = NUMBERED_RX if use_numbered else HEADING_RX

    # locate heading lines
    hit_idxs: List[int] = []
    for i, ln in enumerate(lines):
        line = ln.strip()
        if rx is NUMBERED_RX:
            if NUMBERED_RX.match(line):
                hit_idxs.append(i)
        else:
            if HEADING_RX.match(_norm(line)):
                hit_idxs.append(i)

    spans: List[Tuple[str, str]] = []
    for j, start_idx in enumerate(hit_idxs):
        end_idx = hit_idxs[j + 1] if j + 1 < len(hit_idxs) else len(lines)
        block = "".join(lines[start_idx:end_idx]).strip()
        heading_line = lines[start_idx].strip()
        token_line_norm = _norm(re.sub(r"[:\-–].*$", "", heading_line))

        # split into heading + body
        block_lines = block.splitlines()
        body = "\n".join(block_lines[1:]).strip() if len(block_lines) > 1 else ""

        # Only enforce TOC filters on early pages when the doc has a TOC
        if has_toc and is_early_page(block) and (_looks_like_toc_block(body) or looks_like_toc(block)):
            continue

        spans.append((token_line_norm, block))

    # choose best span per canonical section
    best: Dict[str, str] = {}
    best_score: Dict[str, float] = {}
    MIN_LEN = 300  # prefer reasonably long blocks

    for token_norm, block in spans:
        canon = _canon_from_token(token_norm)
        if not canon:
            continue

        sc = score_section(block)
        cur = best.get(canon, "")

        # Prefer clearly longer spans; then use score as tiebreaker
        if (not cur) or (len(block) > max(len(cur), MIN_LEN) and len(block) >= len(cur) * 1.2):
            best[canon] = block
            best_score[canon] = sc
        elif abs(len(block) - len(cur)) <= 200 and sc > best_score.get(canon, float("-inf")):
            best[canon] = block
            best_score[canon] = sc

    return best

# ---------- Agent ----------

class SectionLLMAgent:
    """
    Heading-first section extractor with retriever+LLM fallback.
    - llm: instance with .generate(prompt, temperature, max_tokens)
    - retriever: LangChain retriever (optional but recommended)
    - secciones_objetivo: list of canonical section names to fill
    """
    def __init__(
        self,
        llm,
        retriever=None,
        secciones_objetivo: Optional[List[str]] = None,
        k: int = 8,
        use_retriever_fallback: bool = True,
    ):
        self.llm = llm
        self.retriever = retriever
        self.k = k
        self.use_retriever_fallback = use_retriever_fallback
        self.secciones = secciones_objetivo or list(SECTION_ALIASES.keys())

    def classify_sections(self, full_text: str) -> Dict[str, str]:
        # 1) Deterministic heading extraction
        found = extract_by_headings(full_text)
        results: Dict[str, str] = {s: found.get(s, "") for s in self.secciones}

        # 2) Fallback per missing section using retriever + LLM
        missing = [s for s, v in results.items() if not v.strip()]
        if self.retriever and self.use_retriever_fallback and missing:
            for sec in missing:
                q = (
                    f"Encuentra el contenido exacto de la sección '{sec}' "
                    f"en el pliego/contrato. Devuelve párrafos LITERALES del documento; no inventes."
                )
                docs = self.retriever.invoke(q)[: self.k]  # LangChain 0.2+
                context = "\n\n".join(d.page_content for d in docs)
                prompt = (
                    f"Eres experto en pliegos. Usando SOLO el CONTEXTO, extrae la sección '{sec}'. "
                    f"Responde únicamente con texto literal del documento.\n\n"
                    f"CONTEXTO:\n{context}\n\n---\nSección '{sec}':"
                )
                out = self.llm.generate(prompt, temperature=0.0, max_tokens=700)
                if out and out.strip():
                    results[sec] = out.strip()

        # 3) UI-friendly defaults
        for s, v in results.items():
            if not v.strip():
                results[s] = f"No se encontró texto para la sección '{s}'."
        return results
