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
        """Renderiza una página específica con resaltados opcionales"""
        if not self.current_pdf_path or not page_num:
            return None
            
        try:
            doc = fitz.open(self.current_pdf_path)
            page_num = max(1, min(page_num, len(doc)))
            page = doc[page_num - 1]
            mat = fitz.Matrix(2.0, 2.0)
            
            if highlights:
                # Crear doc temporal para overlays
                temp = fitz.open()
                tp = temp.new_page(width=page.rect.width, height=page.rect.height)
                tp.show_pdf_page(tp.rect, doc, page_num - 1)
                
                for txt in highlights:
                    t = (txt or "").strip()
                    if len(t) < 12:
                        continue
                    try:
                        hits = tp.search_for(t[:100])
                        for rect in hits:
                            ann = tp.add_highlight_annot(rect)
                            ann.set_colors(stroke=[1, 1, 0])
                            ann.update()
                    except Exception:
                        pass
                        
                pix = tp.get_pixmap(matrix=mat)
                temp.close()
            else:
                pix = page.get_pixmap(matrix=mat)
                
            img_data = pix.tobytes("png")
            doc.close()
            return Image.open(io.BytesIO(img_data))
            
        except Exception:
            return None
    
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