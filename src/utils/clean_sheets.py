from __future__ import annotations
import re
from typing import List, Tuple, Optional

from langchain_core.documents import Document

_NUM = re.compile(r"\d{1,3}(?:[\.\s]\d{3})*(?:,\d+)?|\d+(?:,\d+)?")
_PCT = re.compile(r"(\d{1,2}(?:,\d+)?)\s*%")
_MESES = re.compile(r"(\d+)\s*(mes(?:es)?)", re.IGNORECASE)
_DIAS  = re.compile(r"(\d+)\s*(d[ií]a(?:s)?)", re.IGNORECASE)

def _to_float(s: str) -> Optional[float]:
    if not s: return None
    m = _NUM.search(s.replace(" ", ""))
    if not m: return None
    val = m.group(0).replace(".", "").replace(",", ".")
    try:
        return float(val)
    except:
        return None

def _pct_from_text(s: str) -> Optional[float]:
    if not s: return None
    m = _PCT.search(s)
    if m:
        return float(m.group(1).replace(",", "."))
    f = _to_float(s)
    return f if f and 0 < f <= 100 else None

def _plazo_dias(s: str) -> Optional[float]:
    if not s: return None
    m_m = _MESES.search(s)
    m_d = _DIAS.search(s)
    dias = 0
    if m_m: dias += int(m_m.group(1)) * 30
    if m_d: dias += int(m_d.group(1))
    if dias == 0:
        f = _to_float(s)
        return f if f else None
    return float(dias)

# --- utilidades de limpieza y cosido ---

_BULLETS = re.compile(r"[\u2022\u25AA\u25CF\u25E6\u2219\u2043\u204C\u204D\uf0b7\uf0a7\uf0d8\uf0fc\uf076]")

def _clean(s: str) -> str:
    if not s: return ""
    s = re.sub(r"(?m)^\s*PCP-.*Página\s+\d+\s+de\s+\d+\s*$", "", s)
    s = _BULLETS.sub("- ", s)
    s = re.sub(r"(\w)-\n(\w)", r"\1\2", s)
    s = re.sub(r"[ \t]*\n[ \t]*", "\n", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    s = re.sub(r"[ \t]{2,}", " ", s)
    s = re.sub(r"[\uf000-\uf8ff]", "", s)
    return s.strip()

def _stitch(chs: List[Document], max_chars: int = 3000) -> Tuple[str, List[Document]]:
    chs_sorted = sorted(chs, key=lambda d: (d.metadata.get("page", -1), d.metadata.get("chunk_index", -1)))
    out, used, total = [], [], 0
    for d in chs_sorted:
        txt = d.page_content or ""
        if not txt: continue
        if total + len(txt) > max_chars: break
        out.append(txt); used.append(d); total += len(txt)
    return _clean("\n".join(out)), used

def _canon_norm(s: str) -> str:
    s = s or ""
    s = s.lower()
    s = s.replace("á","a").replace("é","e").replace("í","i").replace("ó","o").replace("ú","u").replace("ñ","n")
    return s.strip()