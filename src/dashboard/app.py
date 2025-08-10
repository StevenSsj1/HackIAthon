import gradio as gr
import sys
import os

# Aseguramos que src esté en el path (project root)
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

# Importamos las páginas
from src.dashboard import library, analysis_page


with gr.Blocks(theme=gr.themes.Soft(), title="� Documentos y 📊 Análisis") as demo:
    gr.Markdown("# Dashboard de Documentos")
    gr.Markdown("Usa las rutas para navegar entre páginas: / (principal) y /analisis")

    # Página principal: Subida y listado (renderiza el demo existente de library)
    library.demo.render()

with demo.route("analisis"):
    analysis_page.demo.render()


if __name__ == "__main__":
    demo.launch()
