import gradio as gr
import sys
import os

from src.dashboard.pages import alignment_page, analysis_page, comparison_page, library, landing

# Aseguramos que src esté en el path (project root)
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

# Importamos las páginas
from src.dashboard.pages import metrics_page

with gr.Blocks(theme=gr.themes.Soft(), title="🤖 LicitAI") as demo:
    # Página principal: Landing con presentación de la aplicación
    landing.demo.render()

# Ruta /home - Biblioteca de documentos
with demo.route("Biblioteca"):
    gr.Markdown("# 📚 Biblioteca de Documentos")
    gr.Markdown("Gestiona y organiza tus documentos de licitación")
    library.demo.render()

# Ruta /analisis
with demo.route("Analysis"):
    analysis_page.demo.render()

# Ruta /comparacion
with demo.route("Comparison"):
    comparison_page.demo.render()

# Ruta /alignment (pliego vs contrato)
with demo.route("Alignment"):
    alignment_page.demo.render()

# Ruta /metrics
with demo.route("Metrics"):
    metrics_page.demo.render()

if __name__ == "__main__":
    demo.launch()
