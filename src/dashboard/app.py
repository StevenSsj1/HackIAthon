import gradio as gr
import sys
import os

from src.dashboard.pages import alignment_page, analysis_page, comparison_page, library

# Aseguramos que src esté en el path (project root)
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

# Importamos las páginas
from src.dashboard.pages import metrics_page

with gr.Blocks(theme=gr.themes.Soft(), title="📄 Documentos y 📊 Análisis") as demo:
    gr.Markdown("# Dashboard de Documentos")
    gr.Markdown("Navega entre páginas: **/Home** (principal), **/Analysis** , **/Comparison** , **/Alignment** y **/Metrics**")

    # Página principal: Subida y listado
    library.demo.render()

# Ruta /analisis
with demo.route("Analysis"):
    analysis_page.demo.render()

# NUEVO: Ruta /comparacion
with demo.route("Comparison"):
    comparison_page.demo.render()

# NUEVO: Ruta /alignment (pliego vs contrato)
with demo.route("Alignment"):
    alignment_page.demo.render()

with demo.route("Metrics"):
    metrics_page.demo.render()

if __name__ == "__main__":
    demo.launch()
