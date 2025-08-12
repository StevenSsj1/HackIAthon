import fitz  # PyMuPDF
from PIL import Image
import io
import base64
from typing import List, Optional


class PDFViewer:
    """Componente para visualización y navegación de PDFs"""
    
    def __init__(self):
        self.current_pdf_path = ""
        self.total_pages = 0
        
    def load_pdf(self, pdf_path: str) -> int:
        """Carga un PDF y retorna el número total de páginas"""
        self.current_pdf_path = pdf_path
        if not pdf_path:
            self.total_pages = 0
            return 0
            
        try:
            doc = fitz.open(pdf_path)
            self.total_pages = len(doc)
            doc.close()
        except Exception:
            self.total_pages = 0
            
        return self.total_pages
    
    def render_page(self, page_num: int, highlights: Optional[List[str]] = None) -> Optional[Image.Image]:
        """Renderiza una página específica con resaltados inteligentes mejorados"""
        if not self.current_pdf_path or not page_num:
            return None
            
        try:
            doc = fitz.open(self.current_pdf_path)
            page_num = max(1, min(page_num, len(doc)))
            page = doc[page_num - 1]
            mat = fitz.Matrix(2.0, 2.0)
            
            if highlights:
                # Crear doc temporal para overlays mejorados
                temp = fitz.open()
                tp = temp.new_page(width=page.rect.width, height=page.rect.height)
                tp.show_pdf_page(tp.rect, doc, page_num - 1)
                
                # Procesar cada highlight con estrategias múltiples
                for snippet in highlights:
                    if not snippet or len(snippet.strip()) < 10:
                        continue
                        
                    # Estrategia 1: Buscar el snippet completo (si es corto)
                    if len(snippet) <= 100:
                        self._highlight_text_exact(tp, snippet, [1, 1, 0])  # Amarillo
                    
                    # Estrategia 2: Buscar palabras clave del snippet
                    keywords = self._extract_keywords(snippet)
                    for keyword in keywords:
                        if len(keyword) >= 4:  # Solo palabras significativas
                            self._highlight_text_exact(tp, keyword, [1, 0.5, 0])  # Naranja
                    
                    # Estrategia 3: Buscar frases cortas del snippet
                    phrases = self._extract_phrases(snippet)
                    for phrase in phrases:
                        if 8 <= len(phrase) <= 50:
                            self._highlight_text_exact(tp, phrase, [0, 1, 0])  # Verde
                            
                pix = tp.get_pixmap(matrix=mat)
                temp.close()
            else:
                pix = page.get_pixmap(matrix=mat)
                
            img_data = pix.tobytes("png")
            doc.close()
            return Image.open(io.BytesIO(img_data))
            
        except Exception:
            return None
    
    def _highlight_text_exact(self, page, text: str, color: List[float]):
        """Resalta texto exacto en la página con manejo de errores mejorado"""
        try:
            # Limpiar y normalizar el texto
            clean_text = text.strip().replace('\n', ' ').replace('\t', ' ')
            if len(clean_text) < 3:
                return
                
            # Buscar el texto en la página
            hits = page.search_for(clean_text)
            for rect in hits:
                try:
                    ann = page.add_highlight_annot(rect)
                    ann.set_colors(stroke=color)
                    ann.set_opacity(0.7)  # Hacer el resaltado semi-transparente
                    ann.update()
                except Exception:
                    pass  # Continuar con el siguiente hit
                    
        except Exception:
            pass  # Ignorar errores de búsqueda
    
    def _extract_keywords(self, text: str) -> List[str]:
        """Extrae palabras clave significativas del texto"""
        import re
        
        # Limpiar texto
        clean_text = re.sub(r'[^\w\s]', ' ', text.lower())
        
        # Palabras comunes a ignorar
        stop_words = {
            'el', 'la', 'de', 'del', 'y', 'a', 'en', 'un', 'una', 'es', 'se', 'no', 'te', 'lo', 'le', 'da', 'su', 'por', 'son', 'con', 'para', 'al', 'como', 'pero', 'sus', 'me', 'hasta', 'hay', 'donde', 'han', 'quien', 'estan', 'estado', 'desde', 'todo', 'nos', 'durante', 'todos', 'uno', 'les', 'ni', 'contra', 'otros', 'ese', 'eso', 'ante', 'ellos', 'e', 'esto', 'mi', 'antes', 'algunos', 'que', 'unos', 'yo', 'otro', 'otras', 'otra', 'el', 'tanto', 'esa', 'estos', 'mucho', 'quienes', 'nada', 'muchos', 'cual', 'poco', 'ella', 'estar', 'estas', 'algunas', 'algo', 'nosotros'
        }
        
        # Extraer palabras únicas
        words = re.findall(r'\b\w+\b', clean_text)
        keywords = [word for word in words if len(word) >= 4 and word not in stop_words]
        
        # Retornar solo las primeras 10 palabras clave más relevantes
        return list(set(keywords))[:10]
    
    def _extract_phrases(self, text: str) -> List[str]:
        """Extrae frases cortas significativas del texto"""
        import re
        
        # Dividir por puntos, comas y otros separadores
        phrases = re.split(r'[.;,:\n\t]', text)
        
        # Filtrar frases válidas
        valid_phrases = []
        for phrase in phrases:
            phrase = phrase.strip()
            if 8 <= len(phrase) <= 50 and not phrase.isdigit():
                # Remover espacios múltiples
                phrase = re.sub(r'\s+', ' ', phrase)
                valid_phrases.append(phrase)
        
        return valid_phrases[:5]  # Solo las primeras 5 frases
    
    def create_thumbnail_gallery(self, current_page: int = 1) -> str:
        """Crea la galería HTML de thumbnails"""
        if not self.current_pdf_path:
            return "<p style='text-align: center; color: #666;'>Selecciona un documento para ver la galería de páginas</p>"
        
        try:
            doc = fitz.open(self.current_pdf_path)
            
            html_content = f"""
            <div style="max-height: 300px; overflow-y: auto; padding: 8px; border: 1px solid #e0e0e0; border-radius: 6px; background: #fafafa;">
                <h5 style="margin-top: 0; margin-bottom: 8px; color: #333; font-size: 14px;">📋 Navegador ({self.total_pages} págs.)</h5>
                <div style="display: grid; grid-template-columns: repeat(auto-fill, minmax(80px, 1fr)); gap: 6px;">
            """
            
            for page_num in range(self.total_pages):
                try:
                    page = doc[page_num]
                    mat = fitz.Matrix(0.4, 0.4)
                    pix = page.get_pixmap(matrix=mat)
                    img_data = pix.tobytes("png")
                    img = Image.open(io.BytesIO(img_data))
                    
                    buffered = io.BytesIO()
                    img.save(buffered, format="PNG")
                    img_str = base64.b64encode(buffered.getvalue()).decode()
                    
                    border_color = "#4CAF50" if (page_num + 1) == current_page else "#e0e0e0"
                    border_width = "3px" if (page_num + 1) == current_page else "1px"
                    
                    html_content += f"""
                    <div style="text-align: center; border: {border_width} solid {border_color}; border-radius: 4px; padding: 3px; 
                               cursor: pointer; transition: all 0.3s; background: white;"
                         onmouseover="this.style.transform='scale(1.05)'; this.style.boxShadow='0 2px 4px rgba(0,0,0,0.2)'"
                         onmouseout="this.style.transform='scale(1)'; this.style.boxShadow='none'"
                         onclick="navigator.clipboard.writeText('{page_num + 1}').then(() => {{
                             const toast = document.createElement('div');
                             toast.innerHTML = '✅ Pág {page_num + 1}';
                             toast.style.cssText = 'position:fixed;top:20px;right:20px;background:#4CAF50;color:white;padding:8px;border-radius:4px;z-index:1000;font-size:12px;';
                             document.body.appendChild(toast);
                             setTimeout(() => document.body.removeChild(toast), 1500);
                         }})">
                        <img src="data:image/png;base64,{img_str}" 
                             style="width: 100%; height: auto; border-radius: 2px;" />
                        <div style="font-size: 10px; font-weight: bold; margin-top: 2px; color: {border_color};">
                            {page_num + 1}
                        </div>
                    </div>
                    """
                except Exception:
                    html_content += f"""
                    <div style="text-align: center; border: 1px solid #e0e0e0; border-radius: 4px; padding: 10px; 
                               background: #f5f5f5; color: #888;">
                        <div style="font-size: 10px;">{page_num + 1}</div>
                        <div style="font-size: 8px;">Error</div>
                    </div>
                    """
            
            doc.close()
            
            html_content += """
                </div>
                <p style="color: #666; font-size: 10px; margin-top: 6px; text-align: center;">
                    💡 Click para copiar número de página
                </p>
            </div>
            """
            
            return html_content
            
        except Exception as e:
            return f"<p style='color: #ff6b6b;'>Error generando galería: {str(e)}</p>"