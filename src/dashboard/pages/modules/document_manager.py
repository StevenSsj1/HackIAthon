from typing import List

from src.dashboard.pages.library import list_uploaded_pdfs


class DocumentManager:
    """Manejador de documentos y archivos PDF"""
    
    @staticmethod
    def get_pdf_names() -> List[str]:
        """Extrae nombres de archivo de PDFs subidos"""
        rows = list_uploaded_pdfs()
        return [row[1] for row in rows] if rows else []
    
    @staticmethod
    def refresh_choices():
        """Actualiza las opciones del selector de documentos para Gradio"""
        import gradio as gr
        return gr.update(choices=DocumentManager.get_pdf_names())