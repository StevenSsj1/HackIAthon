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
    
    def create_thumbnail_gallery(self, current_page: int = 1, enable_click_navigation: bool = True) -> str:
        """Crea la galería HTML de thumbnails con navegación por click"""
        if not self.current_pdf_path:
            return "<p style='text-align: center; color: #666;'>Selecciona un documento para ver la galería de páginas</p>"
        
        try:
            doc = fitz.open(self.current_pdf_path)
            
            # JavaScript para manejar clicks y comunicación con Gradio
            js_script = """
            <script>
            window.navigateToPage = function(pageNum) {
                // Actualizar el input de página en Gradio
                const pageInput = document.querySelector('#page_input input');
                if (pageInput) {
                    pageInput.value = pageNum;
                    pageInput.dispatchEvent(new Event('input', { bubbles: true }));
                }
                
                // Disparar evento personalizado para que Gradio detecte el cambio
                window.dispatchEvent(new CustomEvent('thumbnailPageClick', { 
                    detail: { page: pageNum } 
                }));
                
                // Mostrar feedback visual
                const toast = document.createElement('div');
                toast.innerHTML = '🎯 Navegando a página ' + pageNum;
                toast.style.cssText = `
                    position: fixed; 
                    top: 20px; 
                    right: 20px; 
                    background: #4CAF50; 
                    color: white; 
                    padding: 12px 16px; 
                    border-radius: 6px; 
                    z-index: 1000; 
                    font-size: 14px;
                    box-shadow: 0 2px 10px rgba(0,0,0,0.2);
                    animation: slideIn 0.3s ease-out;
                `;
                
                // Añadir animación CSS
                if (!document.querySelector('#toast-animation-style')) {
                    const style = document.createElement('style');
                    style.id = 'toast-animation-style';
                    style.textContent = `
                        @keyframes slideIn {
                            from { transform: translateX(100%); opacity: 0; }
                            to { transform: translateX(0); opacity: 1; }
                        }
                    `;
                    document.head.appendChild(style);
                }
                
                document.body.appendChild(toast);
                setTimeout(() => {
                    if (document.body.contains(toast)) {
                        document.body.removeChild(toast);
                    }
                }, 2000);
            };
            </script>
            """
            
            html_content = f"""
            {js_script}
            <div style="max-height: 400px; overflow-y: auto; padding: 10px; border: 1px solid #e0e0e0; border-radius: 8px; background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%);">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px;">
                    <h5 style="margin: 0; color: #333; font-size: 16px; font-weight: 600;">
                        📋 Navegador de Páginas
                    </h5>
                    <span style="background: #007bff; color: white; padding: 4px 8px; border-radius: 12px; font-size: 12px; font-weight: 500;">
                        {self.total_pages} páginas
                    </span>
                </div>
                <div style="display: grid; grid-template-columns: repeat(auto-fill, minmax(90px, 1fr)); gap: 8px;">
            """
            
            for page_num in range(self.total_pages):
                try:
                    page = doc[page_num]
                    mat = fitz.Matrix(0.5, 0.5)  # Thumbnails un poco más grandes
                    pix = page.get_pixmap(matrix=mat)
                    img_data = pix.tobytes("png")
                    img = Image.open(io.BytesIO(img_data))
                    
                    buffered = io.BytesIO()
                    img.save(buffered, format="PNG")
                    img_str = base64.b64encode(buffered.getvalue()).decode()
                    
                    is_current = (page_num + 1) == current_page
                    border_color = "#007bff" if is_current else "#dee2e6"
                    border_width = "3px" if is_current else "2px"
                    bg_color = "#e3f2fd" if is_current else "white"
                    text_color = "#007bff" if is_current else "#6c757d"
                    font_weight = "bold" if is_current else "500"
                    
                    click_action = f"navigateToPage({page_num + 1})" if enable_click_navigation else ""
                    cursor_style = "cursor: pointer;" if enable_click_navigation else "cursor: default;"
                    
                    html_content += f"""
                    <div style="text-align: center; border: {border_width} solid {border_color}; border-radius: 6px; 
                               padding: 6px; {cursor_style} transition: all 0.3s ease; background: {bg_color};
                               box-shadow: 0 2px 4px rgba(0,0,0,0.1);"
                         onmouseover="if(this.style.cursor === 'pointer') {{ 
                             this.style.transform='scale(1.05)'; 
                             this.style.boxShadow='0 4px 12px rgba(0,123,255,0.3)';
                             this.style.zIndex='10';
                         }}"
                         onmouseout="if(this.style.cursor === 'pointer') {{ 
                             this.style.transform='scale(1)'; 
                             this.style.boxShadow='0 2px 4px rgba(0,0,0,0.1)';
                             this.style.zIndex='1';
                         }}"
                         onclick="{click_action}"
                         title="{'Click para ir a la página ' + str(page_num + 1) if enable_click_navigation else 'Página ' + str(page_num + 1)}">
                        <img src="data:image/png;base64,{img_str}" 
                             style="width: 100%; height: auto; border-radius: 4px; 
                                    box-shadow: 0 1px 3px rgba(0,0,0,0.2);" />
                        <div style="font-size: 11px; font-weight: {font_weight}; margin-top: 4px; 
                                   color: {text_color}; padding: 2px;">
                            {page_num + 1}
                            {'📍' if is_current else ''}
                        </div>
                    </div>
                    """
                except Exception:
                    html_content += f"""
                    <div style="text-align: center; border: 2px solid #dee2e6; border-radius: 6px; 
                               padding: 15px; background: #f8f9fa; color: #6c757d;">
                        <div style="font-size: 11px; font-weight: 500;">{page_num + 1}</div>
                        <div style="font-size: 9px; color: #dc3545;">Error</div>
                    </div>
                    """
            
            doc.close()
            
            html_content += """
                </div>
                <div style="margin-top: 10px; padding: 8px; background: #e3f2fd; border-radius: 4px; border-left: 4px solid #007bff;">
                    <p style="color: #1565c0; font-size: 11px; margin: 0; text-align: center; font-weight: 500;">
                        💡 Click en cualquier página para navegar directamente
                    </p>
                </div>
            </div>
            """
            
            return html_content
            
        except Exception as e:
            return f"<p style='color: #dc3545; text-align: center; padding: 20px;'>❌ Error generando galería: {str(e)}</p>"