from __future__ import annotations
import re
import unicodedata
from typing import Dict, List, Tuple, Optional, Iterable
from langchain_core.documents import Document  # para type hints (chunks)
try:
    import tiktoken
    _ENC = tiktoken.get_encoding("cl100k_base")
except Exception:
    _ENC = None

# --- Limpieza y humanización ---

def _toklen(s: str) -> int:
    if not s: return 0
    if _ENC:  return len(_ENC.encode(s))
    return max(1, len(s) // 4)  # aprox

def _join_with_budget(paragraphs, max_tokens: int) -> str:
    out, total = [], 0
    for p in paragraphs:
        t = _toklen(p)
        if total + t > max_tokens:
            break
        out.append(p)
        total += t
    return "\n\n".join(out).strip()

BULLETS_RX = re.compile(r"[\u2022\u25AA\u25CF\u25E6\u2219\u2043\u204C\u204D\uf0b7\uf0a7\uf0d8\uf0fc\uf076]")

def _sorted_section_chunks(chunks: List[Document], canon: str) -> List[Document]:
    """Filtra por sección canónica y ordena por (page, chunk_index)."""
    if not chunks:
        return []
    out = []
    for ch in chunks:
        sec = _canon_from_chunk_meta(ch.metadata.get("section"))
        if not sec:
            # fallback: intenta heading en la 1ª línea del chunk
            head = (ch.page_content or "").splitlines()[0] if ch.page_content else ""
            sec = _canon_from_token(_norm(re.sub(r"[:\-–].*$", "", head)))
        if sec == canon:
            out.append(ch)
    return sorted(out, key=lambda d: (d.metadata.get("page", -1), d.metadata.get("chunk_index", -1)))

def _build_humanize_units_from_chunks(
    chunks: List[Document],
    canon: str,
    *,
    unit_tokens: int = 900,     # tamaño objetivo de cada “unidad” (entrada del LLM)
    overlap_tokens: int = 120,  # solape entre unidades para coherencia
    max_units: int = 6,         # límite duro de unidades por sección
) -> List[str]:
    """
    Convierte los chunks de una sección en unidades por tokens para resumir (map-reduce).
    No re-embebe ni re-chunkea PDFs; usa lo que ya tienes en memoria.
    """
    chs = _sorted_section_chunks(chunks, canon)
    if not chs:
        return []

    # 1) limpiar cada chunk para ahorrar tokens
    paras: List[str] = []
    for d in chs:
        if not d or not d.page_content:
            continue
        txt = clean_text_block(d.page_content)
        # split por párrafos “reales”
        for p in re.split(r"\n{2,}", txt):
            p = p.strip()
            if p:
                paras.append(p)

    # 2) empacar en “unidades” por presupuesto de tokens, con overlap
    units: List[str] = []
    cur: List[str] = []
    cur_tok = 0
    for p in paras:
        t = _toklen(p)
        if cur and (cur_tok + t > unit_tokens):
            units.append("\n\n".join(cur))
            if len(units) >= max_units:
                break
            # construir overlap con el final de la unidad anterior
            if overlap_tokens > 0:
                # toma párrafos desde el final hasta cubrir ~overlap_tokens
                back, acc = [], 0
                for sp in reversed(cur):
                    acc += _toklen(sp)
                    back.append(sp)
                    if acc >= overlap_tokens:
                        break
                cur = list(reversed(back))
                cur_tok = sum(_toklen(x) for x in cur)
            else:
                cur, cur_tok = [], 0
        cur.append(p)
        cur_tok += t

    if cur and len(units) < max_units:
        units.append("\n\n".join(cur))

    return units


def clean_text_block(s: str) -> str:
    if not s: return s
    # quita encabezados/pies típicos
    s = re.sub(r"(?m)^\s*PCP-.*Página\s+\d+\s+de\s+\d+\s*$", "", s)
    s = re.sub(r"(?im)^\s*(ÍNDICE|INDICE|Contenido)\s*$", "", s)
    # bullets raros -> "- "
    s = BULLETS_RX.sub("- ", s)
    # de-hyphenation de cortes de línea
    s = re.sub(r"(\w)-\n(\w)", r"\1\2", s)
    # normaliza saltos/espacios
    s = re.sub(r"[ \t]*\n[ \t]*", "\n", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    s = re.sub(r"[ \t]{2,}", " ", s)
    # elimina PUA/residuos
    s = re.sub(r"[\uf000-\uf8ff]", "", s)
    return s.strip()

def summarize_for_humans(
    llm,
    section_name: str,
    raw_text: str = "",
    *,
    strategy: str = "budget",          # "budget" | "mapreduce"
    input_budget_tokens: int = 5000,   # para "budget"
    per_chunk_tokens: int = 900,       # NO usado aquí (lo controla _build_humanize_units_from_chunks)
    per_chunk_out: int = 120,
    final_out: int = 300,
    units: Optional[List[str]] = None  # NUEVO: pasas unidades ya construidas
) -> str:
    """
    Si 'units' está presente, hace map-reduce sobre esas unidades.
    Si no, usa el texto (budget clásico) como antes.
    """
    # Caso 1: unidades ya preparadas (recomendado)
    if units:
        partials = []
        for u in units:
            if not u.strip():
                continue
            pmt = (
                f"Resumen intermedio (máx {per_chunk_out} tokens). "
                f"Extrae SOLO lo esencial para la sección '{section_name}'. "
                f"Conserva cifras y condiciones.\n\nTEXTO:\n{u}\n\nResumen:"
            )
            part = llm.generate(pmt, temperature=0.0, max_tokens=per_chunk_out).strip()
            if part:
                partials.append(part)

        combined = "\n\n".join(partials) if partials else ""
        final_prompt = (
            f"Síntesis final, clara y profesional, de la sección '{section_name}'. "
            f"NO inventes nada; mantén cifras y condiciones clave. 6-8 líneas.\n\n"
            f"INSUMOS:\n{combined}\n\nResumen:"
        )
        return llm.generate(final_prompt, temperature=0.0, max_tokens=final_out).strip()

    # Caso 2: sin unidades -> budget clásico
    if not raw_text.strip():
        return ""

    text = clean_text_block(raw_text)
    paras = [p for p in re.split(r"\n{2,}", text) if p.strip()]
    budgeted = _join_with_budget(paras, input_budget_tokens)
    prompt = (
        f"Resume en español, claro y profesional, la sección '{section_name}'. "
        f"NO inventes datos; conserva cifras, fechas y condiciones. "
        f"Usa viñetas normales si aplica. 5-8 líneas máximo.\n\n"
        f"TEXTO:\n{budgeted}\n\nResumen:"
    )
    return llm.generate(prompt, temperature=0.0, max_tokens=final_out).strip()


# ---------- Helpers ----------

def _filter_docs_by_canon(docs, canon: str):
    if not docs: return []
    keep = []
    for d in docs:
        meta_sec = d.metadata.get("section")
        if _canon_from_chunk_meta(meta_sec) == canon:
            keep.append(d)
    return keep or docs  # si no hay coincidencias, deja los originales

def _norm(s: str) -> str:
    s = unicodedata.normalize("NFD", s).encode("ascii", "ignore").decode("ascii")
    return s.lower().strip()

def _is_toc_line(ln: str) -> bool:
    ln = ln.strip()
    return (
        bool(re.search(r"\.{2,}\s*\d+\s*$", ln)) or
        bool(re.search(r"\s\d+\s*$", ln)) or
        bool(re.match(r"^\s*(\d+(?:\.\d+)*)(?:\s+.+)?\s+\d+\s*$", ln))
    )

def _is_all_caps(ln: str) -> bool:
    letters = re.sub(r"[^A-Za-zÁÉÍÓÚÜÑ]", "", ln)
    return len(letters) >= 4 and sum(ch.isupper() for ch in letters) / len(letters) >= 0.9

def _looks_like_toc_body(body: str) -> bool:
    """Más conservador que antes: reducimos falsos positivos."""
    body = body.strip()
    if not body:
        return True
    lines = [l for l in body.splitlines() if l.strip()]
    n = len(lines)
    digits = sum(c.isdigit() for c in body)
    letters = sum(c.isalpha() for c in body)
    toc_lines = sum(1 for l in lines if _is_toc_line(l) or _is_all_caps(l))
    digits_ratio = digits / max(1, digits + letters)

    if lines:
        first = lines[0]
        if _is_toc_line(first):
            return True

    # umbrales un poco más exigentes
    if len(body) < 220 and (toc_lines >= 1 or digits_ratio >= 0.18):
        return True
    if n > 0 and (toc_lines / n) >= 0.50:
        return True
    if digits_ratio >= 0.35 and n <= 5:
        return True
    return False

def looks_like_toc(block: str) -> bool:
    lines = [l for l in block.splitlines() if l.strip()]
    if not lines:
        return False
    tocish = sum(1 for l in lines if _is_toc_line(l) or _is_all_caps(l))
    return (tocish / max(1, len(lines))) >= 0.50  # 0.40 -> 0.50 (menos agresivo)

def is_early_page(block: str, early_pages: int = 3) -> bool:
    m = re.search(r"<<<PAGE\s+(\d+)>>>", block)
    return bool(m and int(m.group(1)) <= early_pages)

def score_section(block: str) -> float:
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
        - n_digits * 4.0   # -4.5 -> -4.0 (menos penalización)
        - n_dots * 50.0    # -60  -> -50  (menos penalización)
    )

TOC_TOKENS = [
    "indice", "índice", "contenido", "tabla de contenido",
    "table of contents", "sumario", "contenido general"
]

def detect_document_toc(full_text: str, first_pages: int = 4, ratio: float = 0.50) -> bool:
    """Decide si hay TOC al inicio (más estricto, para no filtrar de más)."""
    m = re.search(r"<<<PAGE\s+{}>>>".format(first_pages + 1), full_text)
    head = full_text[:m.start()] if m else full_text[:3000]

    text_norm = _norm(head)
    if any(t in text_norm for t in TOC_TOKENS):
        return True

    lines = [l for l in head.splitlines() if l.strip()]
    if not lines:
        return False
    tocish = sum(1 for l in lines if _is_toc_line(l) or _is_all_caps(l))
    return (tocish / max(1, len(lines))) >= ratio  # 0.35 -> param (default 0.50)

# ---------- Heading dictionaries ----------

SECTION_ALIASES: Dict[str, List[str]] = {
    "garantías": ["garantias", "garantia", "garantía", "garantias del contrato"],
    "multas": ["multas", "penalidades por mora", "cláusulas penales", "clausulas penales"],
    "plazos": ["plazo", "plazos"],
    "presupuesto": ["presupuesto", "precio del contrato", "monto", "valor referencial", "presupuesto y valor estimado"],
    "formas de pago": ["forma de pago", "formas de pago", "pagos", "regimen de pagos", "régimen de pagos y facturación", "facturacion", "facturación"],
    "objeto del contrato": ["objeto del contrato", "objeto", "alcance"],
    "penalidades": ["penalidades", "sanciones", "penalidades previstas"],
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

NUMBERED_RX = re.compile(
    r"^\s*\d+\.\s+[A-ZÁÉÍÓÚÜÑ][A-ZÁÉÍÓÚÜÑ\s]+$",
    flags=re.MULTILINE
)

def _canon_from_token(token_norm: str) -> str:
    for canon, variants in SECTION_ALIASES.items():
        if token_norm == _norm(canon) or token_norm in map(_norm, variants):
            return canon
    return ""

# ---------- Core extraction (headings) ----------

def extract_by_headings(
    full_text: str,
    *,
    toc_first_pages: int = 4,
    toc_reject_ratio: float = 0.50,
    enforce_toc_filters: bool = True,
) -> Dict[str, str]:
    text = full_text
    lines = text.splitlines(keepends=True)

    has_toc = detect_document_toc(full_text, first_pages=toc_first_pages, ratio=toc_reject_ratio)
    use_numbered = bool(NUMBERED_RX.search(full_text))
    rx = NUMBERED_RX if use_numbered else HEADING_RX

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

        block_lines = block.splitlines()
        body = "\n".join(block_lines[1:]).strip() if len(block_lines) > 1 else ""

        # Menos agresivo: solo rechaza si HAY TOC, es página temprana y (parece bloque TOC Y línea TOC)
        if enforce_toc_filters and has_toc and is_early_page(block, early_pages=toc_first_pages):
            if _looks_like_toc_body(body) and looks_like_toc(block):
                continue

        spans.append((token_line_norm, block))

    best: Dict[str, str] = {}
    best_score: Dict[str, float] = {}
    MIN_LEN = 260  # 300 -> 260

    for token_norm, block in spans:
        canon = _canon_from_token(token_norm)
        if not canon:
            continue

        sc = score_section(block)
        cur = best.get(canon, "")

        if (not cur) or (len(block) > max(len(cur), MIN_LEN) and len(block) >= len(cur) * 1.15):
            best[canon] = block
            best_score[canon] = sc
        elif abs(len(block) - len(cur)) <= 180 and sc > best_score.get(canon, float("-inf")):
            best[canon] = block
            best_score[canon] = sc

    return best

# ---------- Chunk-aware candidates ----------

def _stitch_sorted_chunks(chs: List[Document], *, max_chars: int = 3000) -> str:
    """Une 2-3 chunks contiguos para no cortar una cláusula a la mitad."""
    chs_sorted = sorted(
        chs,
        key=lambda d: (d.metadata.get("page", -1), d.metadata.get("chunk_index", -1))
    )
    out, total = [], 0
    for d in chs_sorted:
        txt = d.page_content or ""
        if not txt:
            continue
        if total + len(txt) > max_chars:
            break
        out.append(txt)
        total += len(txt)
    return "\n".join(out).strip()

def _canon_from_chunk_meta(section_meta: Optional[str]) -> str:
    if not section_meta:
        return ""
    token_norm = _norm(section_meta)
    return _canon_from_token(token_norm)

def _candidates_from_chunks(chunks: Iterable[Document]) -> Dict[str, str]:
    """
    Usa metadata['section'] + contenido de los chunks para armar candidatos por sección.
    """
    buckets: Dict[str, List[Document]] = {}
    for ch in chunks:
        canon = _canon_from_chunk_meta(ch.metadata.get("section"))
        if not canon:
            # fallback: intenta detectar heading dentro del chunk
            content_head = (ch.page_content or "").splitlines()[0] if ch.page_content else ""
            canon = _canon_from_token(_norm(re.sub(r"[:\-–].*$", "", content_head)))
        if not canon:
            continue
        buckets.setdefault(canon, []).append(ch)

    out: Dict[str, str] = {}
    for canon, chs in buckets.items():
        stitched = _stitch_sorted_chunks(chs, max_chars=3500)
        out[canon] = stitched
    return out

# ---------- Agent ----------

class SectionLLMAgent:
    """
    Heading-first + Chunk-aware + retriever fallback.
    """
    def __init__(
        self,
        llm,
        retriever=None,
        secciones_objetivo: Optional[List[str]] = None,
        k: int = 8,
        use_retriever_fallback: bool = True,
        toc_first_pages: int = 4,
        toc_reject_ratio: float = 0.55,
        enforce_toc_filters: bool = True,
        render_mode: str = "clean",  # "raw" | "clean" | "summary"
    ):
        self.llm = llm
        self.retriever = retriever
        self.k = k
        self.use_retriever_fallback = use_retriever_fallback
        self.secciones = secciones_objetivo or list(SECTION_ALIASES.keys())
        self.toc_first_pages = toc_first_pages
        self.toc_reject_ratio = toc_reject_ratio
        self.enforce_toc_filters = enforce_toc_filters
        self.render_mode = render_mode

    def _choose_best(self, a: str, b: str) -> str:
        """Elige el mejor texto entre dos candidatos."""
        if not a: return b
        if not b: return a
        sa, sb = score_section(a), score_section(b)
        # preferir el más largo si claramente mejor
        if len(a) >= len(b) * 1.2 and len(a) > 260: return a
        if len(b) >= len(a) * 1.2 and len(b) > 260: return b
        return a if sa >= sb else b

    def classify_sections(self, full_text: str, chunks: Optional[List[Document]] = None) -> Dict[str, str]:
        # 1) Heading extraction (menos agresiva con TOC)
        found_headings = extract_by_headings(
            full_text,
            toc_first_pages=self.toc_first_pages,
            toc_reject_ratio=self.toc_reject_ratio,
            enforce_toc_filters=self.enforce_toc_filters,
        )

        # 2) Chunk metadata candidates
        found_chunks = _candidates_from_chunks(chunks) if chunks else {}

        # 3) Combine y escoje lo mejor por sección objetivo
        raw: Dict[str, str] = {}
        for s in self.secciones:
            c1 = found_headings.get(s, "")
            c2 = found_chunks.get(s, "")
            raw[s] = self._choose_best(c1, c2)

        # 4) Fallback con retriever+LLM para faltantes
        missing = [s for s, v in raw.items() if not v.strip()]
        if self.retriever and self.use_retriever_fallback and missing:
            for sec in missing:
                q = f"Encuentra el contenido de la sección '{sec}' en el pliego/contrato. Devuelve texto LITERAL del documento."
                docs = self.retriever.invoke(q)[: self.k]
                docs = _filter_docs_by_canon(docs, sec)  # <- clave
                paras = []
                for d in docs:
                    if d and d.page_content:
                        paras.extend([p for p in re.split(r"\n{2,}", d.page_content) if p.strip()])
                context = _join_with_budget(paras, max_tokens=3000)
                prompt = (
                    f"Usa SOLO el CONTEXTO y extrae la sección '{sec}'. "
                    f"Responde con texto literal del documento.\n\nCONTEXTO:\n{context}\n\n---\nSección '{sec}':"
                )
                out = self.llm.generate(prompt, temperature=0.0, max_tokens=900)
                if out and out.strip():
                    raw[sec] = out.strip()

        # 5) produce clean/summary para UI
        clean = {k: clean_text_block(v) if v.strip() else v for k, v in raw.items()}
        if self.render_mode == "summary":
            human = {}
            for k, raw_k in clean.items():
                if not raw_k.strip():
                    human[k] = raw_k
                    continue
                # Preferir unidades desde chunks (si están disponibles) para no exceder contexto
                units = _build_humanize_units_from_chunks(
                    chunks or [], k,
                    unit_tokens=900,
                    overlap_tokens=120,
                    max_units=6
                ) if chunks else None

                human[k] = summarize_for_humans(
                    self.llm, k, raw_text=raw_k,
                    strategy="mapreduce" if units else "budget",
                    input_budget_tokens=5000,
                    per_chunk_out=120,
                    final_out=300,
                    units=units  # <- clave
                )
            return {"sections_raw": raw, "sections_clean": clean, "sections_summary": human}
        elif self.render_mode == "clean":
            return {"sections_raw": raw, "sections_clean": clean}
        else:
            return {"sections_raw": raw}
