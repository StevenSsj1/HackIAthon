import os
import sys
import shutil
from typing import List

import gradio as gr


# Aseguramos que src esté en el path del proyecto
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)


# Carpeta persistente donde guardaremos los PDFs
UPLOADS_DIR = os.path.join(PROJECT_ROOT, "data", "uploads")
os.makedirs(UPLOADS_DIR, exist_ok=True)


def list_uploaded_pdfs() -> List[List]:
    files = []
    if os.path.isdir(UPLOADS_DIR):
        for i, name in enumerate(sorted(os.listdir(UPLOADS_DIR)), 1):
            if name.lower().endswith(".pdf"):
                file_path = os.path.join(UPLOADS_DIR, name)
                file_size = os.path.getsize(file_path)
                import time
                file_date = time.ctime(os.path.getctime(file_path))
                
                # Formato para la tabla: [número, título, tamaño, fecha, acciones]
                files.append([
                    i,  # Número
                    name,  # Título
                    round(file_size / 1024, 1),  # Tamaño en KB
                    file_date,  # Fecha
                    "👁️ Ver"  # Acciones
                ])
    return files


def build_files_html() -> str:
    """Construye una tabla HTML con acciones, incluyendo un enlace 'Ver' hacia /analisis?file=<nombre>."""
    rows = list_uploaded_pdfs()
    if not rows:
        return "<p>No hay archivos PDF subidos.</p>"

    html = [
        "<div style='overflow-x:auto'>",
        "<table style='width:100%; border-collapse:collapse'>",
        "<thead>",
        "<tr>",
        "<th style='text-align:left; border-bottom:1px solid #ddd'>#</th>",
        "<th style='text-align:left; border-bottom:1px solid #ddd'>Título</th>",
        "<th style='text-align:right; border-bottom:1px solid #ddd'>Tamaño (KB)</th>",
        "<th style='text-align:left; border-bottom:1px solid #ddd'>Fecha</th>",
        "<th style='text-align:left; border-bottom:1px solid #ddd'>Acción</th>",
        "</tr>",
        "</thead>",
        "<tbody>",
    ]

    for (idx, name, size_kb, date_str, _action) in rows:
        view_link = f"<a href='/analysis?file={name}'>👁️ Ver</a>"
        # eliminar como placeholder (no implementado)
        delete_tag = "<span style='color:#aaa'>🗑️ Eliminar</span>"
        
        # Construir cada fila como una cadena completa y separada
        row_html = (
            "<tr>"
            f"<td style='padding:6px 4px'>{idx}</td>"
            f"<td style='padding:6px 4px'>{name}</td>"
            f"<td style='padding:6px 4px; text-align:right'>{size_kb}</td>"
            f"<td style='padding:6px 4px'>{date_str}</td>"
            f"<td style='padding:6px 4px'>{view_link} | {delete_tag}</td>"
            "</tr>"
        )
        html.append(row_html)

    html += ["</tbody>", "</table>", "</div>"]
    return "".join(html)


def unique_destination_path(dir_path: str, base_name: str) -> str:
    name, ext = os.path.splitext(base_name)
    candidate = os.path.join(dir_path, base_name)
    counter = 1
    while os.path.exists(candidate):
        candidate = os.path.join(dir_path, f"{name} ({counter}){ext}")
        counter += 1
    return candidate


def handle_upload(new_file_path: str):
    if not new_file_path:
        # Sin cambios - siempre retornar HTML
        return gr.update(value=build_files_html()), gr.update(value=None)

    if not new_file_path.lower().endswith(".pdf"):
        raise gr.Error("Solo se permiten archivos PDF")

    # Copiar al repositorio de uploads con nombre único
    dest_path = unique_destination_path(UPLOADS_DIR, os.path.basename(new_file_path))
    shutil.copy2(new_file_path, dest_path)

    # Procesar automáticamente el documento subido (análisis)
    try:
        filename = os.path.basename(dest_path)
        # Importación perezosa para evitar ciclos de importación
        from src.dashboard.pages.summary import analyze_documents
        # Ejecutar análisis con el archivo recién subido (ignoramos salidas en esta página)
        _ = analyze_documents([filename])
    except Exception as e:
        # No interrumpir la subida si el análisis falla
        print(f"[handle_upload] Advertencia: fallo al analizar automáticamente {dest_path}: {e}")
    
    # Retornar: actualizar tabla (HTML) + limpiar campo de subida
    return gr.update(value=build_files_html()), gr.update(value=None)


def refresh_list():
    return gr.update(value=build_files_html())


# Función para obtener la ruta del archivo por nombre
def get_file_path(filename: str) -> str:
    if not filename:
        return None
    file_path = os.path.join(UPLOADS_DIR, filename)
    return file_path if os.path.isfile(file_path) else None


with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("## 📚 Lista de Documentos PDF")

    with gr.Row():
        with gr.Column(scale=1, min_width=100):
            uploader = gr.File(
                label="📁 Subir nuevo PDF",
                file_types=[".pdf"],
                type="filepath",
                scale=1
            )

    # Lista como HTML con enlaces 'Ver'
    with gr.Row():
        pdf_table = gr.HTML(label="")

    # Botón de refrescar
    with gr.Row():
        refresh_btn = gr.Button("🔄 Refrescar lista", size="sm", variant="secondary")
        gr.HTML("<div style='flex-grow: 1;'></div>")

    # Inicializamos la lista al cargar la interfaz
    demo.load(fn=build_files_html, inputs=None, outputs=pdf_table)

    # Eventos
    uploader.change(
        fn=handle_upload,
        inputs=uploader,
        outputs=[pdf_table, uploader],
        show_progress="full",
    )
    refresh_btn.click(fn=refresh_list, inputs=None, outputs=pdf_table)


if __name__ == "__main__":
    demo.launch()


