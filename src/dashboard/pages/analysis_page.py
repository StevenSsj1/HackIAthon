import gradio as gr
import pandas as pd
from typing import List, Dict, Tuple

from src.dashboard.pages.summary import analyze_documents
from src.dashboard.pages.library import get_file_path
from src.dashboard.pages.summary import analyze_documents
from src.dashboard.pages.library import list_uploaded_pdfs, get_file_path
from src.dashboard.pages.modules.visualization_pdf import PDFViewer
from src.dashboard.pages.modules.navigation_section import SectionNavigator
from src.dashboard.pages.modules.filter import DataFilter
from src.dashboard.pages.modules.document_manager import DocumentManager


class AnalysisPage:
    """Página de análisis inteligente de documentos"""
    
    def __init__(self):
        self.pdf_viewer = PDFViewer()
        self.section_navigator = SectionNavigator()
        self.data_filter = DataFilter()
        self.document_manager = DocumentManager()
        
        # Estados de la aplicación
        self.current_pdf = ""
        self.current_section = ""
        self.full_sections_data = pd.DataFrame()
        self.full_alerts_data = pd.DataFrame()
    
    def analyze_document(self, selection: str):
        """Analiza un documento seleccionado"""
        if not selection:
            return self._get_empty_state()
        
        # Analizar documento
        analysis_result = analyze_documents([selection])
        self.full_sections_data = analysis_result[1]
        self.full_alerts_data = analysis_result[4]
        
        # Configurar PDF y navegación
        pdf_path = get_file_path(selection)
        self.current_pdf = pdf_path
        total_pages = self.pdf_viewer.load_pdf(pdf_path)
        section_map, section_names, _ = self.section_navigator.build_section_page_map(pdf_path)
        
        # Extraer secciones del análisis
        analysis_sections = self.data_filter.extract_sections_from_dataframe(
            self.full_sections_data
        )
        
        # Combinar todas las secciones disponibles
        all_sections = self._get_combined_sections(analysis_sections, section_names)
        
        # Renderizar primera página
        start_page = 1
        if section_names:
            start_page, _ = self.section_navigator.get_section_page(section_names[0])
        
        img = self.pdf_viewer.render_page(start_page, [])
        nav_text = f"📄 Página {start_page}/{total_pages} | Documento: {selection}"
        gallery_html = self.pdf_viewer.create_thumbnail_gallery(start_page)
        
        return (
            analysis_result[0],  # resumen
            self.full_sections_data,  # sec1
            self.full_alerts_data,   # al1
            gr.update(choices=all_sections, value="Todas las secciones"),  # section_jump
            section_map,  # section_pages_state
            pdf_path,     # current_pdf_path
            total_pages,  # total_pages_state
            img,          # pdf_image
            gr.update(value=nav_text),  # nav_info
            gallery_html, # thumbnail_gallery
            self.full_sections_data,  # full_sections_data
            self.full_alerts_data,    # full_alerts_data
        )
    
    def navigate_to_section(self, section: str, section_map: Dict, pdf_path: str, total_pages: int, 
                          full_sections_df: pd.DataFrame, full_alerts_df: pd.DataFrame):
        """Navega a una sección específica"""
        if not pdf_path:
            return None, "Selecciona un documento", gr.update(), gr.update(), gr.update()
        
        # Filtrar datos por sección
        filtered_sections, filtered_alerts = self.data_filter.filter_by_section(
            full_sections_df, full_alerts_df, section
        )
        
        # Navegación por sección
        if section == "Todas las secciones":
            page = 1
            highlights = []
            nav_text = "📄 Mostrando todas las secciones del documento"
        else:
            pages = sorted(section_map.get(section, {}).keys())
            if not pages:
                page = 1
                highlights = []
                nav_text = f"Sección '{section}' sin páginas detectadas"
            else:
                page = int(pages[0])
                highlights = section_map.get(section, {}).get(page, [])
                nav_text = f"📄 Página {page}/{total_pages} | Sección: {section} | {len(highlights)} fragmentos resaltados"
        
        # Actualizar el visor PDF
        self.pdf_viewer.current_pdf_path = pdf_path
        self.pdf_viewer.total_pages = total_pages
        img = self.pdf_viewer.render_page(page, highlights)
        gallery_html = self.pdf_viewer.create_thumbnail_gallery(page)
        
        return img, nav_text, gallery_html, filtered_sections, filtered_alerts
    
    def navigate_to_page(self, pdf_path: str, page: int, current_section_name: str, 
                        section_map: Dict, total_pages: int):
        """Navega a una página específica"""
        if not pdf_path or not page:
            return None, "Selecciona un documento", gr.update()
        
        page = max(1, min(int(page), total_pages))
        highlights = []
        highlight_info = ""
        
        if current_section_name and current_section_name in section_map:
            highlights = section_map[current_section_name].get(page, [])
            if highlights:
                highlight_info = f" | {len(highlights)} fragmentos de '{current_section_name}'"
        
        # Actualizar el visor PDF
        self.pdf_viewer.current_pdf_path = pdf_path
        self.pdf_viewer.total_pages = total_pages
        img = self.pdf_viewer.render_page(page, highlights)
        nav_text = f"📄 Página {page}/{total_pages}{highlight_info}"
        gallery_html = self.pdf_viewer.create_thumbnail_gallery(page)
        
        return img, nav_text, gallery_html
    
    def navigate_relative(self, pdf_path: str, nav_txt: str, direction: int, 
                         current_section_name: str, section_map: Dict, total_pages: int):
        """Navegación relativa (anterior/siguiente)"""
        if not pdf_path or not nav_txt:
            return None, "Selecciona un documento", gr.update()
        
        try:
            # Extraer página actual del texto de navegación
            part = nav_txt.split("Página ")[1]
            current_page = int(part.split("/")[0])
        except Exception:
            current_page = 1
        
        target_page = max(1, min(current_page + direction, total_pages))
        return self.navigate_to_page(pdf_path, target_page, current_section_name, section_map, total_pages)
    
    def analyze_from_query(self, request: gr.Request):
        """Analiza documento desde query parameter ?file=..."""
        try:
            qp = getattr(request, "query_params", {}) or {}
            fname = qp.get("file") if hasattr(qp, "get") else None
        except Exception:
            fname = None
            
        if not fname:
            return self._get_empty_state()
        
        return self.analyze_document(fname)
    
    def _get_combined_sections(self, analysis_sections: List[str], section_names: List[str]) -> List[str]:
        """Combina secciones del análisis con las del mapa de páginas"""
        combined = list(set(analysis_sections + section_names))
        combined.sort()
        return ["Todas las secciones"] + combined
    
    def _get_empty_state(self):
        """Retorna estado vacío para cuando no hay documento seleccionado"""
        return (
            gr.update(),  # resumen
            gr.update(),  # sec1
            gr.update(),  # al1
            gr.update(choices=["Todas las secciones"], value="Todas las secciones"),  # section_jump
            {},  # section_pages_state
            "",  # current_pdf_path
            0,   # total_pages_state
            None,  # pdf_image
            gr.update(value=""),  # nav_info
            "<p style='text-align: center; color: #666;'>Selecciona un documento para ver la galería</p>",  # thumbnail_gallery
            pd.DataFrame(),  # full_sections_data
            pd.DataFrame(),  # full_alerts_data
        )


def create_analysis_interface():
    """Crea la interfaz de análisis"""
    analysis_page = AnalysisPage()
    
    with gr.Blocks(title="📊 Análisis Inteligente de Documentos", theme=gr.themes.Soft()) as demo:
        gr.Markdown("""
        # 📊 Análisis Inteligente de Documentos
        
        **Analiza contratos y pliegos con IA y navega interactivamente**
        - 📤 Selecciona un PDF ya subido
        - 🤖 Análisis automático de secciones clave (garantías, multas, plazos, etc.)
        - 🎯 Navegación directa a páginas por sección
        - ✨ Resaltado automático de contenido relevante
        - 👁️ Visualización completa del documento con galería de páginas
        """)

        with gr.Row():
            file_selector = gr.Dropdown(
                label="📁 Seleccionar documento",
                choices=analysis_page.document_manager.get_pdf_names(),
                multiselect=False,
                interactive=True,
                info="Documentos disponibles en data/uploads"
            )
            refresh_btn = gr.Button("🔄 Refrescar archivos", variant="secondary")

        # Estado del análisis
        with gr.Row():
            resumen = gr.Textbox(
                label="📋 Resumen del análisis",
                lines=3,
                interactive=False,
                info="Estado general del análisis y validaciones RUC"
            )

        with gr.Row():
            # Panel izquierdo: Análisis y navegación
            with gr.Column(scale=3):
                gr.Markdown("### 🧭 Navegación Inteligente")
                section_jump = gr.Dropdown(
                    label="🎯 Filtrar por sección",
                    choices=["Todas las secciones"],
                    interactive=True,
                    info="Selecciona una sección para filtrar el análisis",
                    value="Todas las secciones"
                )
                
                with gr.Tabs():
                    with gr.Tab("📊 Secciones Analizadas"):
                        sec1 = gr.Dataframe(
                            label="Contenido extraído por sección",
                            interactive=False,
                            wrap=True
                        )
                    
                    with gr.Tab("⚠️ Alertas y Validaciones"):
                        al1 = gr.Dataframe(
                            label="Problemas detectados",
                            interactive=False,
                            wrap=True
                        )

                # Controles de navegación manual
                with gr.Row():
                    prev_btn = gr.Button("◀️ Anterior", variant="secondary", size="sm")
                    page_input = gr.Number(
                        label="Página",
                        minimum=1,
                        precision=0,
                        value=1,
                        scale=2
                    )
                    go_btn = gr.Button("🎯 Ir", variant="primary", size="sm")
                    next_btn = gr.Button("▶️ Siguiente", variant="secondary", size="sm")
                
                nav_info = gr.Textbox(
                    label="📍 Estado de navegación",
                    interactive=False,
                    lines=1
                )

            # Panel derecho: Visor PDF
            with gr.Column(scale=2):
                pdf_image = gr.Image(
                    label="📄 Visualizador de PDF (con resaltados automáticos)",
                    height=500,
                    interactive=False,
                    type="pil",
                    show_label=True
                )
                
                thumbnail_gallery = gr.HTML(
                    label="📋 Navegador de Páginas",
                    value="<p style='text-align: center; color: #666;'>Selecciona un documento para ver la galería de páginas</p>"
                )

        # Estados internos
        section_pages_state = gr.State({})
        current_pdf_path = gr.State("")
        total_pages_state = gr.State(0)
        full_sections_data = gr.State(pd.DataFrame())
        full_alerts_data = gr.State(pd.DataFrame())

        # Eventos
        refresh_btn.click(
            fn=analysis_page.document_manager.refresh_choices,
            inputs=None,
            outputs=file_selector
        )
        
        demo.load(
            fn=analysis_page.document_manager.refresh_choices,
            inputs=None,
            outputs=file_selector
        )

        file_selector.change(
            fn=analysis_page.analyze_document,
            inputs=file_selector,
            outputs=[resumen, sec1, al1, section_jump, section_pages_state, 
                    current_pdf_path, total_pages_state, pdf_image, nav_info, 
                    thumbnail_gallery, full_sections_data, full_alerts_data],
            show_progress="full"
        )

        demo.load(
            fn=analysis_page.analyze_from_query,
            inputs=None,
            outputs=[resumen, sec1, al1, section_jump, section_pages_state,
                    current_pdf_path, total_pages_state, pdf_image, nav_info,
                    thumbnail_gallery, full_sections_data, full_alerts_data]
        )

        section_jump.change(
            fn=analysis_page.navigate_to_section,
            inputs=[section_jump, section_pages_state, current_pdf_path, total_pages_state, 
                   full_sections_data, full_alerts_data],
            outputs=[pdf_image, nav_info, thumbnail_gallery, sec1, al1]
        )

        go_btn.click(
            fn=analysis_page.navigate_to_page,
            inputs=[current_pdf_path, page_input, section_jump, section_pages_state, total_pages_state],
            outputs=[pdf_image, nav_info, thumbnail_gallery]
        )

        next_btn.click(
            fn=lambda pdf_path, nav_txt, section, section_map, total_pages: 
                analysis_page.navigate_relative(pdf_path, nav_txt, 1, section, section_map, total_pages),
            inputs=[current_pdf_path, nav_info, section_jump, section_pages_state, total_pages_state],
            outputs=[pdf_image, nav_info, thumbnail_gallery]
        )
        
        prev_btn.click(
            fn=lambda pdf_path, nav_txt, section, section_map, total_pages: 
                analysis_page.navigate_relative(pdf_path, nav_txt, -1, section, section_map, total_pages),
            inputs=[current_pdf_path, nav_info, section_jump, section_pages_state, total_pages_state],
            outputs=[pdf_image, nav_info, thumbnail_gallery]
        )

        # Documentación
        gr.Markdown("""
        ---
        ### 💡 Cómo usar este análisis:
        
        **🧭 Navegación Inteligente:**
        - Usa "Filtrar por sección" para ver solo el contenido de una sección específica
        - Al seleccionar una sección específica, automáticamente navega a su página en el PDF
        
        **🎯 Navegación por páginas:**
        - Los fragmentos importantes se resaltan automáticamente en amarillo
        - La galería muestra todas las páginas con la página actual destacada
        
        **📊 Análisis filtrado:**
        - **Secciones:** Muestra solo el contenido de la sección seleccionada
        - **Alertas:** Filtra problemas específicos de la sección elegida
        """)

    return demo


# Para mantener compatibilidad
demo = create_analysis_interface()