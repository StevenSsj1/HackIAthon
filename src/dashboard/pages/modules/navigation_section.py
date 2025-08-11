import pandas as pd
from typing import Dict, List, Tuple
import unicodedata
import re

from src.agents.extractor import ExtractorAgent
from src.agents.section_llm import SECTION_ALIASES


class SectionNavigator:
    """Manejador de navegación inteligente por secciones"""
    
    def __init__(self):
        self.section_pages_map = {}  # {seccion: {pagina(1-based): [snippets...]}}
        self.sections_list = []
        
    def normalize_text(self, s: str) -> str:
        """Normaliza texto para comparaciones"""
        try:
            s = unicodedata.normalize("NFD", s or "").encode("ascii", "ignore").decode("ascii")
            return (s or "").lower().strip()
        except Exception:
            return (s or "").lower().strip()
    
    def get_canonical_section(self, token_norm: str) -> str:
        """Convierte un token normalizado a sección canónica"""
        for canon, variants in SECTION_ALIASES.items():
            if token_norm == self.normalize_text(canon) or token_norm in map(self.normalize_text, variants):
                return canon
        return ""
    
    def build_section_page_map(self, pdf_path: str) -> Tuple[int, List[str]]:
        """Construye el mapa de secciones a páginas y retorna (total_pages, sections_list)"""
        if not pdf_path:
            self.section_pages_map = {}
            self.sections_list = []
            return 0, []
        
        # Obtener total de páginas
        try:
            import fitz
            doc = fitz.open(pdf_path)
            total_pages = len(doc)
            doc.close()
        except Exception:
            total_pages = 0

        # Obtener chunks indexados
        try:
            extractor = ExtractorAgent()
            chunks = extractor.get_indexed_chunks(pdf_path)
        except Exception:
            chunks = []

        self.section_pages_map = {}
        
        for ch in chunks:
            meta = ch.metadata or {}
            raw_sec = meta.get("section") or ""
            canon = self.get_canonical_section(self.normalize_text(raw_sec)) if raw_sec else ""
            
            if not canon:
                # Fallback: usar primera línea como heading
                head = (ch.page_content or "").splitlines()[0] if ch.page_content else ""
                head = head.split(":")[0].split("-")[0].strip().lower()
                canon = self.get_canonical_section(self.normalize_text(head))
                if not canon:
                    continue
                    
            page0 = meta.get("page", None)
            if page0 is None:
                continue
                
            page1 = int(page0) + 1
            snippet = (ch.page_content or "").strip().replace("\n", " ")
            if len(snippet) > 180:
                snippet = snippet[:180]
                
            self.section_pages_map.setdefault(canon, {}).setdefault(page1, []).append(snippet)

        self.sections_list = sorted(self.section_pages_map.keys())
        return total_pages, self.sections_list
    
    def get_section_page(self, section: str) -> Tuple[int, List[str]]:
        """Obtiene la primera página y snippets de una sección"""
        if not section or section == "Todas las secciones":
            return 1, []
            
        pages = sorted(self.section_pages_map.get(section, {}).keys())
        if not pages:
            return 1, []
            
        first_page = pages[0]
        highlights = self.section_pages_map.get(section, {}).get(first_page, [])
        return first_page, highlights
    
    def get_page_highlights(self, section: str, page: int) -> List[str]:
        """Obtiene los highlights para una página específica de una sección"""
        if not section or section == "Todas las secciones":
            return []
        return self.section_pages_map.get(section, {}).get(page, [])
    
    def get_combined_sections(self, analysis_sections: List[str]) -> List[str]:
        """Combina secciones del análisis con las del mapa de páginas"""
        combined = list(set(analysis_sections + self.sections_list))
        combined.sort()
        return ["Todas las secciones"] + combined