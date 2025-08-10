import gradio as gr
import pandas as pd
from typing import List

from src.dashboard.summary import analyze_documents
from src.dashboard.library import list_uploaded_pdfs


def _get_pdf_names() -> List[str]:
    """Extrae sólo los nombres de archivo de list_uploaded_pdfs()."""
    rows = list_uploaded_pdfs()
    return [row[1] for row in rows] if rows else []


def refresh_choices():
    """Actualiza las opciones del selector de documentos."""
    return gr.update(choices=_get_pdf_names())


with gr.Blocks() as demo:
    gr.Markdown("## 📊 Análisis de Documentos")
    gr.Markdown("Selecciona un PDF ya subido para visualizar su análisis.")

    with gr.Row():
        file_selector = gr.Dropdown(
            label="Seleccionar documento",
            choices=_get_pdf_names(),
            multiselect=False,
            interactive=True,
        )
        refresh_btn = gr.Button("🔄 Refrescar archivos", variant="secondary")


    resumen = gr.Textbox(label="Resumen del análisis", lines=2)

    with gr.Tabs():
        with gr.Tab("Doc1"):
            sec1 = gr.Dataframe(label="Secciones Doc1", interactive=False)
            al1 = gr.Dataframe(label="Alertas Doc1", interactive=False)


    comp = gr.Dataframe(label="Tabla Comparativa", interactive=False)
    numc = gr.Dataframe(label="Comparación Numérica", interactive=False)

    # Eventos
    refresh_btn.click(fn=refresh_choices, inputs=None, outputs=file_selector)
    demo.load(fn=refresh_choices, inputs=None, outputs=file_selector)

    # Wrapper para mapear el resultado completo a la UI simplificada (1 doc)
    def _analyze_selection(selection):
        if not selection:
            return gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
        # analizamos con la API completa y seleccionamos sólo lo necesario
        res = analyze_documents([selection])
        return res[0], res[1], res[4], res[7], res[8]

    # Analizar automáticamente al cambiar la selección
    file_selector.change(
        fn=_analyze_selection,
        inputs=file_selector,
        outputs=[resumen, sec1, al1, comp, numc],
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
            return gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
        return _analyze_selection(fname)

    demo.load(
        fn=_analyze_from_query,
        inputs=None,
    outputs=[resumen, sec1, al1, comp, numc],
    )

