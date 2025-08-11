import gradio as gr
import sys
import os

# Aseguramos que src esté en el path (project root)
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

# Importamos las páginas
from src.dashboard import library, analysis_page, comparison_page

with gr.Blocks(theme=gr.themes.Soft(), title="📄 Documentos y 📊 Análisis") as demo:
    gr.Markdown("# Dashboard de Documentos")
    gr.Markdown("Navega entre páginas: **/Home** (principal), **/Analysis** y **/Comparison**")

    # Página principal: Subida y listado
    library.demo.render()

# Ruta /analisis
with demo.route("Analysis"):
    analysis_page.demo.render()

# NUEVO: Ruta /comparacion
with demo.route("Comparison"):
    comparison_page.demo.render()

if __name__ == "__main__":
    demo.launch()
