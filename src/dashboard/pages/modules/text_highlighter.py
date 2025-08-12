import fitz  # PyMuPDF
from PIL import Image, ImageDraw, ImageFont
import io
from typing import List, Dict, Tuple, Optional
import re


class TextHighlighter:
    """Módulo para resaltar texto y encontrar fuentes en documentos PDF"""
    
    def __init__(self):
        self.highlight_colors = {
            "complete_fragment": (255, 255, 0, 100),    # Amarillo transparente
            "keywords": (255, 165, 0, 100),             # Naranja transparente
            "short_phrases": (0, 255, 0, 100),          # Verde transparente
        }
        
        # Patrones para identificar tipos de contenido
        self.content_patterns = {
            "garantías": [
                r"garantía", r"garantías", r"aval", r"fianza", r"respaldo", 
                r"seguro", r"cobertura", r"protección"
            ],
            "plazos": [
                r"plazo", r"tiempo", r"días?", r"meses?", r"años?", 
                r"período", r"duración", r"vencimiento"
            ],
            "multas": [
                r"multa", r"sanción", r"penalización", r"castigo", 
                r"infracción", r"violación", r"incumplimiento"
            ],
            "obligaciones": [
                r"debe", r"obligado", r"responsable", r"cumplir", 
                r"requerido", r"necesario", r"imprescindible"
            ],
            "derechos": [
                r"derecho", r"puede", r"facultad", r"libertad", 
                r"permitido", r"autorizado", r"habilitado"
            ]
        }
    
    def classify_content(self, text: str) -> str:
        """Clasifica el contenido del texto según patrones predefinidos"""
        text_lower = text.lower()
        
        for content_type, patterns in self.content_patterns.items():
            for pattern in patterns:
                if re.search(pattern, text_lower):
                    return content_type
        
        return "otros"
    
    def generate_highlights_info(self, section_name: str, highlights: List[str], 
                                section_map: Dict) -> str:
        """Genera información detallada de los resaltados para mostrar en la interfaz"""
        if not highlights:
            return "**No hay fragmentos resaltados en esta sección.**"
        
        info_lines = [f"## 📍 Sección: **{section_name}**"]
        info_lines.append(f"**Total de fragmentos encontrados:** {len(highlights)}")
        info_lines.append("")
        
        # Información general de la sección
        if section_name != "Todas las secciones":
            section_pages = section_map.get(section_name, {})
            total_pages = len(section_pages)
            info_lines.append(f"**📚 Páginas que contienen esta sección:** {total_pages}")
            if total_pages > 0:
                page_numbers = sorted(section_pages.keys())
                info_lines.append(f"**📍 Páginas:** {', '.join(map(str, page_numbers))}")
            info_lines.append("")
        
        # Resumen general de contenido encontrado
        info_lines.append("### 🔍 **Resumen del Contenido Encontrado:**")
        
        # Clasificar highlights por tipo de contenido
        content_types = {
            "garantías": [],
            "plazos": [],
            "multas": [],
            "obligaciones": [],
            "derechos": [],
            "otros": []
        }
        
        for highlight in highlights:
            content_type = self.classify_content(highlight)
            content_types[content_type].append(highlight)
        
        # Mostrar resumen por tipo de contenido
        for content_type, type_highlights in content_types.items():
            if type_highlights:
                info_lines.append(f"**📋 {content_type.title()}:** {len(type_highlights)} fragmentos")
                # Mostrar solo los primeros 2 ejemplos de cada tipo
                for i, highlight in enumerate(type_highlights[:2], 1):
                    display_text = highlight[:120] + "..." if len(highlight) > 120 else highlight
                    info_lines.append(f"  • {display_text}")
                if len(type_highlights) > 2:
                    info_lines.append(f"  *... y {len(type_highlights) - 2} más*")
                info_lines.append("")
        
        # Leyenda de colores
        info_lines.append("---")
        info_lines.append("### 🎨 **Leyenda de Colores:**")
        info_lines.append("- **🟡 Amarillo:** Fragmento completo encontrado")
        info_lines.append("- **🟠 Naranja:** Palabras clave relevantes")
        info_lines.append("- **🟢 Verde:** Frases cortas significativas")
        info_lines.append("")
        info_lines.append("*Los resaltados se generan automáticamente usando IA para identificar la información más relevante.*")
        
        return "\n".join(info_lines)
    
    def find_text_sources(self, text: str, pdf_path: str, section_name: str = None) -> List[Dict]:
        """Encuentra las fuentes exactas de un texto en el PDF"""
        sources = []
        try:
            doc = fitz.open(pdf_path)
            
            for page_num in range(len(doc)):
                page = doc.load_page(page_num)
                page_text = page.get_text()
                
                # Buscar el texto en esta página
                if text.lower() in page_text.lower():
                    # Encontrar la posición exacta del texto
                    text_instances = page.search_for(text)
                    
                    for instance in text_instances:
                        sources.append({
                            "page": page_num + 1,
                            "bbox": instance,
                            "section": section_name,
                            "text": text,
                            "context": self._get_text_context(page_text, text)
                        })
            
            doc.close()
        except Exception as e:
            print(f"Error al buscar fuentes: {e}")
        
        return sources
    
    def _get_text_context(self, page_text: str, target_text: str, context_chars: int = 100) -> str:
        """Obtiene el contexto alrededor del texto objetivo"""
        try:
            start_idx = page_text.lower().find(target_text.lower())
            if start_idx == -1:
                return target_text
            
            # Calcular índices de inicio y fin para el contexto
            context_start = max(0, start_idx - context_chars)
            context_end = min(len(page_text), start_idx + len(target_text) + context_chars)
            
            context = page_text[context_start:context_end]
            
            # Agregar indicadores si se cortó el texto
            if context_start > 0:
                context = "..." + context
            if context_end < len(page_text):
                context = context + "..."
            
            return context
        except Exception:
            return target_text
    
    def highlight_text_in_pdf(self, pdf_path: str, highlights: List[str], 
                             page_num: int) -> Image.Image:
        """Resalta texto específico en una página del PDF"""
        try:
            doc = fitz.open(pdf_path)
            page = doc.load_page(page_num - 1)  # PyMuPDF usa 0-index
            
            # Crear una imagen de la página
            mat = fitz.Matrix(2.0, 2.0)  # Escala para mejor calidad
            pix = page.get_pixmap(matrix=mat)
            img_data = pix.tobytes("png")
            img = Image.open(io.BytesIO(img_data))
            
            # Aplicar resaltados
            img = self._apply_highlights(img, highlights, page, mat)
            
            doc.close()
            return img
            
        except Exception as e:
            print(f"Error al resaltar PDF: {e}")
            return None
    
    def _apply_highlights(self, img: Image.Image, highlights: List[str], 
                          page: fitz.Page, matrix: fitz.Matrix) -> Image.Image:
        """Aplica los resaltados visuales a la imagen"""
        try:
            # Convertir a RGBA si no lo está
            if img.mode != 'RGBA':
                img = img.convert('RGBA')
            
            # Crear una capa de resaltado
            highlight_layer = Image.new('RGBA', img.size, (0, 0, 0, 0))
            draw = ImageDraw.Draw(highlight_layer)
            
            for highlight_text in highlights:
                # Buscar el texto en la página
                text_instances = page.search_for(highlight_text)
                
                for instance in text_instances:
                    # Convertir coordenadas del PDF a coordenadas de la imagen
                    x0, y0, x1, y1 = instance
                    
                    # Aplicar la transformación de la matriz
                    x0_scaled = x0 * matrix.a
                    y0_scaled = y0 * matrix.d
                    x1_scaled = x1 * matrix.a
                    y1_scaled = y1 * matrix.d
                    
                    # Determinar el color del resaltado según el tipo de contenido
                    content_type = self.classify_content(highlight_text)
                    if content_type == "garantías":
                        color = self.highlight_colors["complete_fragment"]
                    elif content_type in ["plazos", "multas"]:
                        color = self.highlight_colors["keywords"]
                    else:
                        color = self.highlight_colors["short_phrases"]
                    
                    # Dibujar el rectángulo de resaltado
                    draw.rectangle(
                        [x0_scaled, y0_scaled, x1_scaled, y1_scaled],
                        fill=color,
                        outline=(0, 0, 0, 150),
                        width=2
                    )
            
            # Combinar la imagen original con la capa de resaltado
            result_img = Image.alpha_composite(img, highlight_layer)
            return result_img
            
        except Exception as e:
            print(f"Error al aplicar resaltados: {e}")
            return img
    
    def get_highlight_summary(self, highlights: List[str]) -> Dict[str, int]:
        """Genera un resumen estadístico de los highlights"""
        summary = {
            "total_fragments": len(highlights),
            "garantías": 0,
            "plazos": 0,
            "multas": 0,
            "obligaciones": 0,
            "derechos": 0,
            "otros": 0
        }
        
        for highlight in highlights:
            content_type = self.classify_content(highlight)
            if content_type in summary:
                summary[content_type] += 1
        
        return summary
