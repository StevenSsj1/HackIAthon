import gradio as gr
import pandas as pd
from typing import List, Dict, Tuple
import base64

import fitz  # PyMuPDF para renderizar páginas
from PIL import Image
import io

from src.dashboard.summary import analyze_documents
from src.dashboard.library import list_uploaded_pdfs, get_file_path
from src.agents.extractor import ExtractorAgent
from src.agents.section_llm import SECTION_ALIASES
from src.utils.pdf_parser import parse_pdf_text


def _get_pdf_names() -> List[str]:
    """Extrae sólo los nombres de archivo de list_uploaded_pdfs()."""
    rows = list_uploaded_pdfs()
    return [row[1] for row in rows] if rows else []


def refresh_choices():
    """Actualiza las opciones del selector de documentos."""
    return gr.update(choices=_get_pdf_names())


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
            choices=_get_pdf_names(),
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
        # Panel izquierdo: Análisis y navegación (más ancho)
        with gr.Column(scale=3):
            # Navegación por secciones - Ahora está arriba
            gr.Markdown("### 🧭 Navegación Inteligente")
            section_jump = gr.Dropdown(
                label="🎯 Filtrar por sección",
                choices=["Todas las secciones"],
                interactive=True,
                info="Selecciona una sección para filtrar el análisis, o 'Todas las secciones' para ver todo",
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

        # Panel derecho: Visor PDF (más compacto)
        with gr.Column(scale=2):
            pdf_image = gr.Image(
                label="📄 Visualizador de PDF (con resaltados automáticos)",
                height=500,
                interactive=False,
                type="pil",
                show_label=True
            )
            
            # Galería de thumbnails
            thumbnail_gallery = gr.HTML(
                label="📋 Navegador de Páginas",
                value="<p style='text-align: center; color: #666;'>Selecciona un documento para ver la galería de páginas</p>"
            )

    # Estados internos
    section_pages_state = gr.State({})  # Dict[str, Dict[int, List[str]]] -> seccion -> {page_1based: [snippets]}
    current_pdf_path = gr.State("")
    current_section = gr.State("")
    total_pages_state = gr.State(0)
    # Nuevos estados para datos completos del análisis
    full_sections_data = gr.State(pd.DataFrame())  # Datos completos de secciones
    full_alerts_data = gr.State(pd.DataFrame())    # Datos completos de alertas

    # --- Helpers internos ---
    def _norm(s: str) -> str:
        try:
            import unicodedata, re
            s = unicodedata.normalize("NFD", s or "").encode("ascii", "ignore").decode("ascii")
            return (s or "").lower().strip()
        except Exception:
            return (s or "").lower().strip()

    def _canon_from_token(token_norm: str) -> str:
        for canon, variants in SECTION_ALIASES.items():
            if token_norm == _norm(canon) or token_norm in map(_norm, variants):
                return canon
        return ""

    def _build_section_page_map(pdf_path: str) -> Tuple[Dict[str, Dict[int, List[str]]], List[str], int]:
        """Devuelve (mapa, lista_secciones, total_paginas).
        mapa: {seccion: {pagina(1-based): [snippets...]}}
        """
        if not pdf_path:
            return {}, [], 0
        # Total de páginas
        try:
            doc = fitz.open(pdf_path)
            total_pages = len(doc)
            doc.close()
        except Exception:
            total_pages = 0

        # Usamos chunks indexados (rápido si ya está indexado)
        try:
            extractor = ExtractorAgent()
            chunks = extractor.get_indexed_chunks(pdf_path)
        except Exception:
            # Fallback: sin índice
            chunks = []

        section_map: Dict[str, Dict[int, List[str]]] = {}
        for ch in chunks:
            meta = ch.metadata or {}
            raw_sec = meta.get("section") or ""
            canon = _canon_from_token(_norm(raw_sec)) if raw_sec else ""
            if not canon:
                # Fallback: tratar de usar la primera línea como heading aproximado
                head = (ch.page_content or "").splitlines()[0] if ch.page_content else ""
                head = head.split(":")[0].split("-")[0].strip().lower()
                canon = _canon_from_token(_norm(head))
                if not canon:
                    continue
            page0 = meta.get("page", None)
            if page0 is None:
                continue
            page1 = int(page0) + 1
            snippet = (ch.page_content or "").strip().replace("\n", " ")
            if len(snippet) > 180:
                snippet = snippet[:180]
            section_map.setdefault(canon, {}).setdefault(page1, []).append(snippet)

        sections_sorted = sorted(section_map.keys())
        return section_map, sections_sorted, total_pages

    def _create_thumbnail_gallery(pdf_path: str, current_page: int = 1) -> str:
        """Crea la galería HTML de thumbnails al estilo de app.py"""
        if not pdf_path:
            return "<p style='text-align: center; color: #666;'>Selecciona un documento para ver la galería de páginas</p>"
        
        try:
            doc = fitz.open(pdf_path)
            total_pages = len(doc)
            
            html_content = f"""
            <div style="max-height: 300px; overflow-y: auto; padding: 8px; border: 1px solid #e0e0e0; border-radius: 6px; background: #fafafa;">
                <h5 style="margin-top: 0; margin-bottom: 8px; color: #333; font-size: 14px;">📋 Navegador ({total_pages} págs.)</h5>
                <div style="display: grid; grid-template-columns: repeat(auto-fill, minmax(80px, 1fr)); gap: 6px;">
            """
            
            # Generar thumbnails para todas las páginas
            for page_num in range(total_pages):
                try:
                    page = doc[page_num]
                    # Thumbnail pequeño
                    mat = fitz.Matrix(0.4, 0.4)
                    pix = page.get_pixmap(matrix=mat)
                    img_data = pix.tobytes("png")
                    img = Image.open(io.BytesIO(img_data))
                    
                    # Convertir a base64
                    buffered = io.BytesIO()
                    img.save(buffered, format="PNG")
                    img_str = base64.b64encode(buffered.getvalue()).decode()
                    
                    # Resaltar página actual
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
                except Exception as e:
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

    def _filter_data_by_section(sections_df: pd.DataFrame, alerts_df: pd.DataFrame, selected_section: str):
        """Filtra los DataFrames por la sección seleccionada"""
        if not selected_section or selected_section == "Todas las secciones":
            return sections_df, alerts_df
            
        # Filtrar secciones - primero intenta coincidencia exacta, luego parcial
        if not sections_df.empty and 'Sección' in sections_df.columns:
            # Intentar coincidencia exacta primero
            exact_match = sections_df[sections_df['Sección'] == selected_section]
            if not exact_match.empty:
                filtered_sections = exact_match
            else:
                # Fallback a coincidencia parcial
                filtered_sections = sections_df[sections_df['Sección'].str.contains(selected_section, case=False, na=False)]
        else:
            filtered_sections = sections_df
            
        # Filtrar alertas de manera similar
        if not alerts_df.empty and 'Sección' in alerts_df.columns:
            # Intentar coincidencia exacta primero
            exact_match = alerts_df[alerts_df['Sección'] == selected_section]
            if not exact_match.empty:
                filtered_alerts = exact_match
            else:
                # Fallback a coincidencia parcial
                filtered_alerts = alerts_df[alerts_df['Sección'].str.contains(selected_section, case=False, na=False)]
        elif not alerts_df.empty and 'Tipo' in alerts_df.columns:
            # Si no hay columna 'Sección', filtrar por descripción que contenga la sección
            filtered_alerts = alerts_df[alerts_df['Tipo'].str.contains(selected_section, case=False, na=False) | 
                                      alerts_df['Descripción'].str.contains(selected_section, case=False, na=False)]
        else:
            filtered_alerts = alerts_df
            
        return filtered_sections, filtered_alerts

    def _render_page(pdf_path: str, page_num: int, highlights: List[str] | None = None):
        if not pdf_path or not page_num:
            return None
        try:
            doc = fitz.open(pdf_path)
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
                    except Exception:
                        hits = []
                    for rect in hits:
                        try:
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

    # Eventos
    refresh_btn.click(fn=refresh_choices, inputs=None, outputs=file_selector)
    demo.load(fn=refresh_choices, inputs=None, outputs=file_selector)

    # Wrapper para mapear el resultado completo a la UI simplificada (1 doc)
    def _analyze_selection(selection):
        if not selection:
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
        # Analizamos con la API completa y seleccionamos sólo lo necesario
        res = analyze_documents([selection])
        
        # Guardar los datos completos
        full_sections_df = res[1]  # sec1 completo
        full_alerts_df = res[4]    # al1 completo
        
        # Construir mapa seccion->paginas/snippets y cargar PDF
        pdf_path = get_file_path(selection)
        section_map, section_names, total_pages = _build_section_page_map(pdf_path)
        
        # Extraer todas las secciones del DataFrame de análisis
        all_sections = []
        if full_sections_df is not None and not full_sections_df.empty and 'Sección' in full_sections_df.columns:
            all_sections = list(full_sections_df['Sección'].unique())
        
        # Combinar secciones del análisis con las del mapa de páginas
        combined_sections = list(set(all_sections + section_names))
        combined_sections.sort()
        
        # Preparar opciones del dropdown con "Todas las secciones" como primera opción
        dropdown_choices = ["Todas las secciones"] + combined_sections
        
        # Inicializar visor en página 1 (o primera relevante si existe)
        start_page = 1
        if section_names:
            first_sec = section_names[0]
            first_pages = sorted(section_map.get(first_sec, {}).keys())
            start_page = first_pages[0] if first_pages else 1
        
        img = _render_page(pdf_path, start_page, [])
        nav_text = f"📄 Página {start_page}/{total_pages} | Documento: {selection}"
        gallery_html = _create_thumbnail_gallery(pdf_path, start_page)
        
        return (
            res[0],            # resumen
            res[1],            # sec1 (mostrar todo inicialmente)
            res[4],            # al1 (mostrar todo inicialmente)
            gr.update(choices=dropdown_choices, value="Todas las secciones"),  # section_jump
            section_map,       # section_pages_state
            pdf_path,          # current_pdf_path
            total_pages,       # total_pages_state
            img,               # pdf_image
            gr.update(value=nav_text),  # nav_info
            gallery_html,      # thumbnail_gallery
            full_sections_df,  # full_sections_data
            full_alerts_df,    # full_alerts_data
        )

    # Analizar automáticamente al cambiar la selección
    file_selector.change(
        fn=_analyze_selection,
        inputs=file_selector,
        outputs=[
            resumen, sec1, al1,
            section_jump, section_pages_state, current_pdf_path, total_pages_state,
            pdf_image, nav_info, thumbnail_gallery,
            full_sections_data, full_alerts_data,
        ],
        show_progress="full",
    )

    # Si viene ?file=nombre.pdf en la URL, analizar automáticamente ese archivo
    def _analyze_from_query(request: gr.Request):
        # Obtener query param ?file=...
        try:
            qp = getattr(request, "query_params", {}) or {}
            # Gradio expone starlette Request; query_params es Mapping
            fname = qp.get("file") if hasattr(qp, "get") else None
        except Exception:
            fname = None
        if not fname:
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
        return _analyze_selection(fname)

    demo.load(
        fn=_analyze_from_query,
        inputs=None,
        outputs=[
            resumen, sec1, al1,
            section_jump, section_pages_state, current_pdf_path, total_pages_state,
            pdf_image, nav_info, thumbnail_gallery,
            full_sections_data, full_alerts_data,
        ],
    )

    # --- Navegación por sección ---
    def filter_by_section(selected_section: str, full_sections_df: pd.DataFrame, full_alerts_df: pd.DataFrame):
        """Filtra las pestañas de análisis según la sección seleccionada"""
        filtered_sections, filtered_alerts = _filter_data_by_section(full_sections_df, full_alerts_df, selected_section)
        return filtered_sections, filtered_alerts
    
    def go_to_section(section: str, section_map: Dict[str, Dict[int, List[str]]], pdf_path: str, total_pages: int, full_sections_df: pd.DataFrame, full_alerts_df: pd.DataFrame):
        if not pdf_path:
            return None, "Selecciona un documento", gr.update(), gr.update(), gr.update()
        
        # Filtrar datos por sección
        filtered_sections, filtered_alerts = _filter_data_by_section(full_sections_df, full_alerts_df, section)
        
        # Si es "Todas las secciones" o no hay sección específica, no navegar a página específica
        if not section or section == "Todas las secciones":
            nav_text = f"📄 Mostrando todas las secciones del documento"
            gallery_html = _create_thumbnail_gallery(pdf_path, 1)
            img = _render_page(pdf_path, 1, [])
            return img, nav_text, gallery_html, filtered_sections, filtered_alerts
            
        # Navegación específica por sección
        pages = sorted(section_map.get(section, {}).keys())
        if not pages:
            nav_text = f"Sección '{section}' sin páginas detectadas"
            gallery_html = _create_thumbnail_gallery(pdf_path, 1)
            img = _render_page(pdf_path, 1, [])
            return img, nav_text, gallery_html, filtered_sections, filtered_alerts
            
        page = int(pages[0])
        highlights = section_map.get(section, {}).get(page, [])
        img = _render_page(pdf_path, page, highlights)
        nav_text = f"📄 Página {page}/{total_pages} | Sección: {section} | {len(highlights)} fragmentos resaltados"
        gallery_html = _create_thumbnail_gallery(pdf_path, page)
        return img, nav_text, gallery_html, filtered_sections, filtered_alerts

    section_jump.change(
        fn=go_to_section,
        inputs=[section_jump, section_pages_state, current_pdf_path, total_pages_state, full_sections_data, full_alerts_data],
        outputs=[pdf_image, nav_info, thumbnail_gallery, sec1, al1],
    )

    # --- Navegación manual ---
    def go_to_page(pdf_path: str, page: int, current_section_name: str, section_map: Dict[str, Dict[int, List[str]]], total_pages: int):
        if not pdf_path or not page:
            return None, "Selecciona un documento", gr.update()
        p = max(1, int(page))
        highlights = []
        highlight_info = ""
        if current_section_name and current_section_name in section_map:
            highlights = section_map[current_section_name].get(p, [])
            if highlights:
                highlight_info = f" | {len(highlights)} fragmentos de '{current_section_name}'"
        img = _render_page(pdf_path, p, highlights)
        nav_text = f"📄 Página {p}/{total_pages}{highlight_info}"
        gallery_html = _create_thumbnail_gallery(pdf_path, p)
        return img, nav_text, gallery_html

    go_btn.click(
        fn=go_to_page,
        inputs=[current_pdf_path, page_input, section_jump, section_pages_state, total_pages_state],
        outputs=[pdf_image, nav_info, thumbnail_gallery],
    )

    def next_prev(pdf_path: str, nav_txt: str, direction: int, current_section_name: str, section_map: Dict[str, Dict[int, List[str]]], total_pages: int):
        if not pdf_path or not nav_txt:
            return None, "Selecciona un documento", gr.update()
        try:
            # nav_txt formato: "📄 Página X/Y ..."
            part = nav_txt.split("Página ")[1]
            cur = int(part.split("/")[0])
        except Exception:
            cur = 1
        target = max(1, min(cur + direction, int(total_pages)))
        highlights = []
        highlight_info = ""
        if current_section_name and current_section_name in section_map:
            highlights = section_map[current_section_name].get(target, [])
            if highlights:
                highlight_info = f" | {len(highlights)} fragmentos de '{current_section_name}'"
        img = _render_page(pdf_path, target, highlights)
        nav_text = f"📄 Página {target}/{total_pages}{highlight_info}"
        gallery_html = _create_thumbnail_gallery(pdf_path, target)
        return img, nav_text, gallery_html

    next_btn.click(
        fn=next_prev,
        inputs=[current_pdf_path, nav_info, gr.State(1), section_jump, section_pages_state, total_pages_state],
        outputs=[pdf_image, nav_info, thumbnail_gallery],
    )
    prev_btn.click(
        fn=next_prev,
        inputs=[current_pdf_path, nav_info, gr.State(-1), section_jump, section_pages_state, total_pages_state],
        outputs=[pdf_image, nav_info, thumbnail_gallery],
    )

    # Ejemplos y ayuda
    gr.Markdown("""
    ---
    ### 💡 Cómo usar este análisis:
    
    **🧭 Navegación Inteligente:**
    - Usa "Filtrar por sección" para ver solo el contenido de una sección específica
    - Selecciona "Todas las secciones" para ver el análisis completo
    - El filtro afecta tanto las "Secciones Analizadas" como "Alertas y Validaciones"
    - Al seleccionar una sección específica, automáticamente navega a su página en el PDF
    
    **🎯 Navegación por páginas:**
    - Los fragmentos importantes se resaltan automáticamente en amarillo
    - La galería muestra todas las páginas con la página actual destacada
    - Usa Anterior/Siguiente para explorar secuencialmente
    
    **📊 Análisis filtrado:**
    - **Secciones:** Muestra solo el contenido de la sección seleccionada
    - **Alertas:** Filtra problemas específicos de la sección elegida
    - **Validación RUC:** Verificación automática contra el SRI de Ecuador (siempre visible)
    
    **🔍 Tips de navegación:**
    - Haz click en los thumbnails para copiar el número de página
    - El resaltado se mantiene mientras tengas una sección específica seleccionada
    - Cambia entre secciones para comparar diferentes partes del documento
    """)