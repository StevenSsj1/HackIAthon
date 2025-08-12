import unicodedata
from typing import Dict, List, Tuple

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
    
    def build_section_page_map(self, pdf_path: str) -> Tuple[Dict[str, Dict[int, List[str]]], List[str], int]:
        """
        Construye el mapa de secciones a páginas.
        Retorna: (mapa, lista_secciones, total_páginas)
        mapa: {seccion: {pagina(1-based): [snippets...]}}
        """
        if not pdf_path:
            self.section_pages_map = {}
            self.sections_list = []
            return {}, [], 0
        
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
            
            # Mejorar la generación de snippets con información más precisa
            snippet = self._create_enhanced_snippet(ch.page_content, canon, meta)
            if snippet:
                self.section_pages_map.setdefault(canon, {}).setdefault(page1, []).append(snippet)

        self.sections_list = sorted(self.section_pages_map.keys())
        return self.section_pages_map, self.sections_list, total_pages
    
    def _create_enhanced_snippet(self, content: str, section_name: str, metadata: dict) -> str:
        """Crea un snippet mejorado con información contextual y fuente"""
        if not content:
            return ""
            
        # Limpiar y normalizar el contenido
        clean_content = content.strip().replace('\n', ' ').replace('\t', ' ')
        
        # Extraer información contextual
        context_info = []
        
        # Agregar información de la sección si está disponible
        if metadata.get("section"):
            context_info.append(f"[{metadata['section']}]")
            
        # Agregar información de fuente si está disponible
        if metadata.get("source"):
            context_info.append(f"Fuente: {metadata['source']}")
            
        # Crear snippet con longitud óptima para resaltado
        if len(clean_content) <= 120:
            # Si es corto, usar todo el contenido
            snippet_text = clean_content
        else:
            # Si es largo, extraer la parte más relevante
            # Buscar palabras clave de la sección en el contenido
            section_keywords = self._get_section_keywords(section_name)
            best_start = self._find_best_snippet_start(clean_content, section_keywords)
            snippet_text = clean_content[best_start:best_start + 120]
            
            # Asegurar que no corte palabras a la mitad
            if best_start > 0:
                first_space = snippet_text.find(' ')
                if first_space > 0:
                    snippet_text = snippet_text[first_space:].strip()
                    
            if len(snippet_text) < 80:
                # Fallback: usar el inicio del contenido
                snippet_text = clean_content[:120]
        
        # Combinar contexto con snippet
        if context_info:
            return f"{' | '.join(context_info)}: {snippet_text}"
        else:
            return snippet_text
    
    def _get_section_keywords(self, section_name: str) -> List[str]:
        """Obtiene palabras clave relacionadas con una sección"""
        # Mapeo de secciones a palabras clave relevantes
        section_keywords = {
            "Garantías": ["garantía", "garantías", "aval", "fianza", "seguro", "respaldo"],
            "Multas": ["multa", "multas", "penalización", "sanción", "castigo", "infracción"],
            "Plazos": ["plazo", "plazos", "tiempo", "fecha", "días", "meses", "años", "vencimiento"],
            "Obligaciones": ["obligación", "obligaciones", "deber", "responsabilidad", "compromiso"],
            "Derechos": ["derecho", "derechos", "facultad", "libertad", "prerrogativa"],
            "Pagos": ["pago", "pagos", "abono", "transferencia", "cheque", "efectivo"],
            "Terminación": ["terminación", "finalización", "conclusión", "fin", "culminación"],
            "Confidencialidad": ["confidencial", "confidencialidad", "secreto", "privado", "reservado"]
        }
        
        return section_keywords.get(section_name, [section_name.lower()])
    
    def _find_best_snippet_start(self, content: str, keywords: List[str]) -> int:
        """Encuentra el mejor punto de inicio para un snippet basado en palabras clave"""
        content_lower = content.lower()
        best_score = 0
        best_position = 0
        
        for keyword in keywords:
            pos = content_lower.find(keyword.lower())
            if pos >= 0:
                # Calcular score basado en posición y longitud de la palabra
                score = len(keyword) * 2
                if pos < 50:  # Preferir palabras al inicio
                    score += 10
                elif pos < 100:  # Preferir palabras en la primera mitad
                    score += 5
                    
                if score > best_score:
                    best_score = score
                    best_position = pos
        
        return best_position if best_score > 0 else 0
    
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