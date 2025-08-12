import gradio as gr
import pandas as pd
from typing import List, Dict

from src.dashboard.pages.summary import analyze_documents
from src.dashboard.pages.library import get_file_path
from src.dashboard.pages.summary import analyze_documents
from src.dashboard.pages.library import get_file_path
from src.dashboard.pages.modules.visualization_pdf import PDFViewer
from src.dashboard.pages.modules.navigation_section import SectionNavigator
from src.dashboard.pages.modules.filter import DataFilter
from src.dashboard.pages.modules.document_manager import DocumentManager

import fitz  # PyMuPDF
from PIL import Image, ImageDraw, ImageFont
import io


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

        # Cache de miniaturas para la gr.Gallery
        self._thumbnails = []
    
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

        # Generar miniaturas para gr.Gallery (igual que app.py)
        self._thumbnails = self._generate_thumbnails(pdf_path)

        # Generar información inicial de resaltados
        initial_highlights_info = "Documento cargado. Selecciona una sección para ver los resaltados."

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
            self._thumbnails, # thumbnails_gallery (lista de imágenes)
            self.full_sections_data,  # full_sections_data
            self.full_alerts_data,    # full_alerts_data
            initial_highlights_info,  # highlights_info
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
            # Mostrar todas las miniaturas
            filtered_thumbnails = self._thumbnails
        else:
            pages = sorted(section_map.get(section, {}).keys())
            if not pages:
                page = 1
                highlights = []
                nav_text = f"Sección '{section}' sin páginas detectadas"
                filtered_thumbnails = []
            else:
                page = int(pages[0])
                highlights = section_map.get(section, {}).get(page, [])
                nav_text = f"📄 Página {page}/{total_pages} | Sección: {section} | {len(highlights)} fragmentos resaltados"
                # Filtrar miniaturas solo para las páginas de esta sección
                filtered_thumbnails = self._get_section_thumbnails(section, section_map)
        
        # Actualizar el visor PDF
        self.pdf_viewer.current_pdf_path = pdf_path
        self.pdf_viewer.total_pages = total_pages
        img = self.pdf_viewer.render_page(page, highlights)
        
        # Generar información detallada de los resaltados
        highlights_detail = self._generate_highlights_info(section, highlights, section_map)
        
        # Actualizar la galería con solo las páginas de la sección seleccionada
        return img, nav_text, gr.update(value=filtered_thumbnails), filtered_sections, filtered_alerts, highlights_detail
    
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
        
        # Mantener las miniaturas filtradas si hay una sección seleccionada
        if current_section_name and current_section_name != "Todas las secciones":
            filtered_thumbnails = self._get_section_thumbnails(current_section_name, section_map)
        else:
            filtered_thumbnails = self._thumbnails
            
        return img, nav_text, gr.update(value=filtered_thumbnails)
    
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
        
        # Usar navigate_to_page para mantener la consistencia de miniaturas filtradas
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

    def navigate_from_gallery(self, evt: gr.SelectData, pdf_path: str, current_section_name: str,
                              section_map: Dict, total_pages: int):
        """Navega haciendo clic en una miniatura de gr.Gallery (basado en app.py)"""
        if not pdf_path:
            return gr.update(), "Selecciona un documento", gr.update()
        try:
            page_index = int(evt.index)  # índice de la miniatura
            
            # Si hay una sección seleccionada, mapear el índice a la página real
            if current_section_name and current_section_name != "Todas las secciones":
                section_pages = sorted(section_map.get(current_section_name, {}).keys())
                if page_index < len(section_pages):
                    page = section_pages[page_index]
                else:
                    page = 1
            else:
                # Si no hay filtro de sección, usar el índice directamente
                page = page_index + 1
        except Exception:
            page = 1
        return self.navigate_to_page(pdf_path, page, current_section_name, section_map, total_pages)
    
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
            [],  # thumbnail_gallery (lista vacía en gr.Gallery)
            pd.DataFrame(),  # full_sections_data
            pd.DataFrame(),  # full_alerts_data
            "Selecciona un documento para ver información de resaltados",  # highlights_info
        )

    def _generate_thumbnails(self, pdf_path: str) -> List[Image.Image]:
        """Genera miniaturas de todas las páginas (similar a get_page_thumbnail en app.py)"""
        thumbnails: List[Image.Image] = []
        try:
            doc = fitz.open(pdf_path)
            total = len(doc)
            for i in range(total):
                page = doc.load_page(i)
                mat = fitz.Matrix(0.5, 0.5)  # Escala para miniatura
                pix = page.get_pixmap(matrix=mat)
                img_data = pix.tobytes("png")
                img = Image.open(io.BytesIO(img_data))

                # Agregar número de página más prominente
                draw = ImageDraw.Draw(img)
                try:
                    font = ImageFont.truetype("arial.ttf", 20)
                except:
                    font = ImageFont.load_default()
                text = f"Página {i + 1}"
                bbox = draw.textbbox((0, 0), text, font=font)
                tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
                padding = 4
                draw.rectangle([0, 0, tw + padding*2, th + padding*2], fill=(0, 0, 0, 200))
                draw.text((padding, padding), text, fill=(255, 255, 255), font=font)

                thumbnails.append(img)
            doc.close()
        except Exception:
            # En caso de error, retornar lista vacía sin romper la interfaz
            return []
        return thumbnails

    def _get_section_thumbnails(self, section_name: str, section_map: Dict) -> List[Image.Image]:
        """Genera miniaturas solo para las páginas que contienen la sección seleccionada"""
        section_pages = section_map.get(section_name, {})
        if not section_pages:
            return []

        thumbnails: List[Image.Image] = []
        try:
            doc = fitz.open(self.current_pdf)
            # Ordenar las páginas para mantener consistencia
            sorted_pages = sorted(section_pages.keys())
            
            for page_num in sorted_pages:
                page = doc.load_page(page_num - 1)  # PyMuPDF usa 0-index
                mat = fitz.Matrix(0.5, 0.5)
                pix = page.get_pixmap(matrix=mat)
                img_data = pix.tobytes("png")
                img = Image.open(io.BytesIO(img_data))

                # Agregar número de página más prominente para mejor identificación
                draw = ImageDraw.Draw(img)
                try:
                    font = ImageFont.truetype("arial.ttf", 20)  # Fuente más grande
                except:
                    font = ImageFont.load_default()
                text = f"Página {page_num}"
                bbox = draw.textbbox((0, 0), text, font=font)
                tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
                padding = 4
                
                # Fondo más visible
                draw.rectangle([0, 0, tw + padding*2, th + padding*2], fill=(0, 0, 0, 200))
                draw.text((padding, padding), text, fill=(255, 255, 255), font=font)

                thumbnails.append(img)
            doc.close()
        except Exception:
            return []
        return thumbnails

    def _generate_highlights_info(self, section_name: str, highlights: List[str], section_map: Dict) -> str:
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
        
        # Agrupar highlights por tipo de contenido (simulado)
        content_types = {
            "garantías": [],
            "plazos": [],
            "multas": [],
            "obligaciones": [],
            "derechos": [],
            "otros": []
        }
        
        # Clasificar highlights por palabras clave (simplificado)
        for highlight in highlights:
            highlight_lower = highlight.lower()
            if any(word in highlight_lower for word in ["garantía", "garantías", "aval", "fianza"]):
                content_types["garantías"].append(highlight)
            elif any(word in highlight_lower for word in ["plazo", "tiempo", "días", "meses", "años"]):
                content_types["plazos"].append(highlight)
            elif any(word in highlight_lower for word in ["multa", "sanción", "penalización", "castigo"]):
                content_types["multas"].append(highlight)
            elif any(word in highlight_lower for word in ["debe", "obligado", "responsable", "cumplir"]):
                content_types["obligaciones"].append(highlight)
            elif any(word in highlight_lower for word in ["derecho", "puede", "facultad", "libertad"]):
                content_types["derechos"].append(highlight)
            else:
                content_types["otros"].append(highlight)
        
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
        
        # Estadísticas generales
        info_lines.append("### 📊 **Estadísticas Generales:**")
        avg_length = sum(len(h) for h in highlights) / len(highlights) if highlights else 0
        info_lines.append(f"**📏 Longitud promedio de fragmentos:** {avg_length:.0f} caracteres")
        info_lines.append(f"**🔢 Total de palabras:** {sum(len(h.split()) for h in highlights)}")
        info_lines.append("")
        
        # Información de navegación
        info_lines.append("### 🧭 **Cómo Navegar:**")
        info_lines.append("- **Galería de páginas:** Haz clic en cualquier miniatura para ir directamente a esa página")
        info_lines.append("- **Filtros:** Cambia entre secciones para ver diferentes aspectos del documento")
        info_lines.append("- **Navegación inteligente:** La galería se adapta automáticamente al filtrar por sección")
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
                
                # Panel de información de resaltados
                with gr.Accordion("🔍 Información de Resaltados", open=False):
                    highlights_info = gr.Markdown(
                        value="Selecciona una sección para ver información detallada de los fragmentos resaltados",
                        label="Detalles de la información fuente"
                    )
                
                # Cambiar a gr.Gallery para soportar clics como en app.py
                thumbnail_gallery = gr.Gallery(
                    label="📋 Navegador de Páginas",
                    value=[],
                    show_label=True,
                    columns=6,
                    rows=2,
                    height="auto",
                    object_fit="contain",
                    allow_preview=False,
                    interactive=True
                )

        # Estados internos
        section_pages_state = gr.State({})
        current_pdf_path = gr.State("")
        total_pages_state = gr.State(0)
        full_sections_data = gr.State(pd.DataFrame())
        full_alerts_data = gr.State(pd.DataFrame())
        current_highlights_state = gr.State([])  # Estado para los highlights actuales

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
                    thumbnail_gallery, full_sections_data, full_alerts_data, highlights_info],
            show_progress="full"
        )

        demo.load(
            fn=analysis_page.analyze_from_query,
            inputs=None,
            outputs=[resumen, sec1, al1, section_jump, section_pages_state,
                    current_pdf_path, total_pages_state, pdf_image, nav_info,
                    thumbnail_gallery, full_sections_data, full_alerts_data, highlights_info]
        )

        section_jump.change(
            fn=analysis_page.navigate_to_section,
            inputs=[section_jump, section_pages_state, current_pdf_path, total_pages_state, 
                   full_sections_data, full_alerts_data],
            outputs=[pdf_image, nav_info, thumbnail_gallery, sec1, al1, highlights_info]
        )



        # NUEVO: navegación por clic en miniaturas (como en app.py)
        thumbnail_gallery.select(
            fn=analysis_page.navigate_from_gallery,
            inputs=[current_pdf_path, section_jump, section_pages_state, total_pages_state],
            outputs=[pdf_image, nav_info, thumbnail_gallery]
        )

        # Documentación
        gr.Markdown("""
        ---
        ### 💡 Cómo usar este análisis:
        
        **🧭 Navegación Inteligente:**
        - Usa "Filtrar por sección" para ver solo el contenido de una sección específica
        - Al seleccionar una sección específica, automáticamente navega a su página en el PDF
        - **NUEVO:** La galería de páginas se filtra automáticamente para mostrar solo las páginas que contienen la sección seleccionada
        
        **🎯 Navegación por páginas:**
        - **Sistema de resaltado mejorado:** Los fragmentos importantes se resaltan automáticamente con colores inteligentes
        - **🟡 Amarillo:** Fragmentos completos encontrados en el análisis
        - **🟠 Naranja:** Palabras clave relevantes de la sección
        - **🟢 Verde:** Frases cortas significativas extraídas
        - **Galería inteligente:** Navegación principal a través de miniaturas - haz clic en cualquier página para ir directamente
        - **Filtrado automático:** Cuando seleccionas una sección, la galería muestra solo las páginas relevantes
        - **Navegación precisa:** Al hacer clic en una miniatura, te lleva exactamente a la página correcta del PDF
        
        **📊 Análisis filtrado:**
        - **Secciones:** Muestra solo el contenido de la sección seleccionada
        - **Alertas:** Filtra problemas específicos de la sección elegida
        - **Galería:** Se adapta dinámicamente para mostrar solo las páginas fuente de la sección
        - **🔍 Información de Resaltados:** Panel expandible que muestra detalles de cada fragmento encontrado, incluyendo página fuente y contexto
        
        **✨ Mejoras en la información fuente:**
        - **Análisis inteligente por categorías:** Clasifica automáticamente el contenido en garantías, plazos, multas, obligaciones, derechos y otros
        - **Resumen general de sección:** Muestra estadísticas y resumen del contenido encontrado, no solo por página
        - **Información contextual:** Incluye páginas donde se encuentra cada sección y estadísticas generales
        - **Resaltado inteligente:** Identifica automáticamente las partes más relevantes del texto con colores diferenciados
        - **Navegación mejorada:** Incluye instrucciones claras sobre cómo navegar por el documento
        """)

    return demo


# Para mantener compatibilidad
demo = create_analysis_interface()