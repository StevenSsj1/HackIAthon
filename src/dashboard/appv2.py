import gradio as gr
import pandas as pd
import numpy as np
import sys
import os

# Aseguramos que src esté en el path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.config import OPENAI_API_KEY
from src.pipelines.rag_pipeline import RAGGraphPipeline

# ---------- Parámetros de análisis ----------
# Ajusta estos para que coincidan con tu chunking real
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
TOKENIZER_NAME = "cl100k_base"  # para OpenAI embeddings/4o suele funcionar bien

# ---------- Helpers de métricas (auto-contenidos) ----------
def _safe_import_tiktoken():
    try:
        import tiktoken
        return tiktoken
    except Exception as e:
        return None

def _count_tokens(text: str, enc):
    if enc is None:
        # fallback si no hay tiktoken: aprox. 4 chars por token
        return max(1, int(len(text) / 4))
    return len(enc.encode(text or ""))

def _load_chunks_for_metrics(pdf_path: str, doc_name: str):
    """
    Re-usa tu chunker actual de utils (no altera pipeline).
    Si no lo tienes importado aquí, ajusta el import.
    """
    # Import tardío para no romper otros entornos
    from src.utils.pdf_parser import chunk_pdf
    # No rompo tu firma original: si tu utils no tiene kwargs extras, ignóralos
    try:
        chunks = chunk_pdf(pdf_path, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    except TypeError:
        # Compat: por si tu chunk_pdf no acepta kwargs con nombre
        chunks = chunk_pdf(pdf_path, CHUNK_SIZE, CHUNK_OVERLAP)
    # Añado nombre de doc en metadata si no existiera
    for c in chunks:
        c.metadata = {**(c.metadata or {}), "doc_name": c.metadata.get("doc_name", doc_name)}
    return chunks

def _compute_doc_metrics(pdf_path: str, doc_name: str):
    """
    Devuelve:
      stats_df: tabla key-value de métricas del doc
      chunks_df: tabla por chunk (chunk_id, page, chars, tokens)
      pages_df: distribución (page, #chunks)
    """
    tiktoken_mod = _safe_import_tiktoken()
    enc = tiktoken_mod.get_encoding(TOKENIZER_NAME) if tiktoken_mod else None

    chunks = _load_chunks_for_metrics(pdf_path, doc_name)

    rows = []
    for i, d in enumerate(chunks):
        text = d.page_content or ""
        chars = len(text)
        tokens = _count_tokens(text, enc)
        page = d.metadata.get("page", None)
        rows.append({
            "Documento": doc_name,
            "Chunk": i,
            "Página": page,
            "Caracteres": chars,
            "Tokens": tokens,
        })

    if rows:
        chunks_df = pd.DataFrame(rows)
        n_chunks = len(chunks_df)
        total_chars = int(chunks_df["Caracteres"].sum())
        total_tokens = int(chunks_df["Tokens"].sum())
        # páginas estimadas desde metadata (PyPDFLoader suele dar 0-based)
        try:
            max_page = int(chunks_df["Página"].max())
            n_pages = (max_page + 1) if not np.isnan(max_page) else None
        except Exception:
            n_pages = None

        stats_pairs = [
            ("Documento", doc_name),
            ("Páginas (estimadas)", n_pages),
            ("Chunks", n_chunks),
            ("Chars totales (chunks)", total_chars),
            ("Tokens totales (chunks)", total_tokens),
            ("Chars/Chunk promedio", round(float(chunks_df["Caracteres"].mean()), 2)),
            ("Tokens/Chunk promedio", round(float(chunks_df["Tokens"].mean()), 2)),
            ("Tokens/Chunk mediana", round(float(chunks_df["Tokens"].median()), 2)),
            ("Tokens/Chunk p95", round(float(chunks_df["Tokens"].quantile(0.95)), 2)),
            ("Tokens máx por chunk", int(chunks_df["Tokens"].max())),
            ("Tokens mín por chunk", int(chunks_df["Tokens"].min())),
            ("Chunk size (config)", CHUNK_SIZE),
            ("Chunk overlap (config)", CHUNK_OVERLAP),
            ("Tokenizer", TOKENIZER_NAME if enc is not None else "aprox_chars/4"),
        ]
        stats_df = pd.DataFrame(stats_pairs, columns=["Métrica", "Valor"])

        # distribución por página
        if "Página" in chunks_df.columns and chunks_df["Página"].notna().any():
            pages_df = chunks_df.groupby("Página").size().reset_index(name="Chunks en página").sort_values("Página")
        else:
            pages_df = pd.DataFrame(columns=["Página", "Chunks en página"])
    else:
        chunks_df = pd.DataFrame(columns=["Documento", "Chunk", "Página", "Caracteres", "Tokens"])
        stats_df = pd.DataFrame(columns=["Métrica", "Valor"])
        pages_df = pd.DataFrame(columns=["Página", "Chunks en página"])

    return stats_df, chunks_df, pages_df

# ---------- Pipeline ----------
pipeline = RAGGraphPipeline(openai_api_key=OPENAI_API_KEY)

def analyze_documents(files):
    # files es una lista de TempFiles con atributo .name (filepath)
    doc_paths = {os.path.basename(f.name): f.name for f in files}

    # 1) Ejecutar tu pipeline normal (sin tocar nada)
    results = pipeline.run(doc_paths)

    # 2) Métricas por documento (hasta 3)
    names = list(results["sections"].keys())

    section_tables, alert_tables = [], []
    stats_tables, chunks_tables, pages_tables = [], [], []

    for i in range(3):
        if i < len(names):
            nm = names[i]
            # Secciones / Alertas (igual que antes)
            sec_df = pd.DataFrame(
                results["sections"][nm].items(),
                columns=["Sección", "Contenido"]
            )
            al_df = pd.DataFrame(
                [(k, "\n".join(v) if v else "OK") for k, v in results["alerts"][nm].items()],
                columns=["Sección", "Alertas"]
            )
            # Métricas (nuevo)
            pdf_path = doc_paths[nm]
            stats_df, chunks_df, pages_df = _compute_doc_metrics(pdf_path, nm)
        else:
            sec_df  = pd.DataFrame(columns=["Sección", "Contenido"])
            al_df   = pd.DataFrame(columns=["Sección", "Alertas"])
            stats_df = pd.DataFrame(columns=["Métrica", "Valor"])
            chunks_df = pd.DataFrame(columns=["Documento", "Chunk", "Página", "Caracteres", "Tokens"])
            pages_df  = pd.DataFrame(columns=["Página", "Chunks en página"])

        section_tables.append(sec_df)
        alert_tables.append(al_df)
        stats_tables.append(stats_df)
        chunks_tables.append(chunks_df)
        pages_tables.append(pages_df)

    resumen_text = "Procesados: " + ", ".join(names)

    return (
        resumen_text,
        # Secciones
        section_tables[0], section_tables[1], section_tables[2],
        # Alertas
        alert_tables[0], alert_tables[1], alert_tables[2],
        # Comparativas
        results["comparison_table"],
        results["numeric_comparison"],
        # --- NUEVO: Métricas Doc1..Doc3 ---
        stats_tables[0], stats_tables[1], stats_tables[2],
        chunks_tables[0], chunks_tables[1], chunks_tables[2],
        pages_tables[0], pages_tables[1], pages_tables[2],
    )

# ---------- UI ----------
with gr.Blocks() as demo:
    gr.Markdown("## Demo MAS/RAG Licitaciones con LangGraph y OpenAI")
    with gr.Row():
        files = gr.File(
            label="Sube documentos PDF (hasta 3)",
            file_count="multiple",
            file_types=[".pdf"],
            type="filepath"
        )
        run_btn = gr.Button("Analizar", variant="primary")
    resumen = gr.Textbox(label="Resumen", lines=1)

    with gr.Tabs():
        with gr.Tab("Doc1"):
            with gr.Tabs():
                with gr.Tab("Secciones"):
                    sec1 = gr.Dataframe(label="Secciones Doc1", interactive=False)
                with gr.Tab("Alertas"):
                    al1  = gr.Dataframe(label="Alertas Doc1", interactive=False)
                with gr.Tab("Estadísticas"):
                    st1  = gr.Dataframe(label="Estadísticas Doc1", interactive=False)
                with gr.Tab("Chunks"):
                    ch1  = gr.Dataframe(label="Chunks Doc1", interactive=False, max_height=300)
                with gr.Tab("Dist. por página"):
                    pg1  = gr.Dataframe(label="Distribución por página Doc1", interactive=False)
        with gr.Tab("Doc2"):
            with gr.Tabs():
                with gr.Tab("Secciones"):
                    sec2 = gr.Dataframe(label="Secciones Doc2", interactive=False)
                with gr.Tab("Alertas"):
                    al2  = gr.Dataframe(label="Alertas Doc2", interactive=False)
                with gr.Tab("Estadísticas"):
                    st2  = gr.Dataframe(label="Estadísticas Doc2", interactive=False)
                with gr.Tab("Chunks"):
                    ch2  = gr.Dataframe(label="Chunks Doc2", interactive=False, max_height=300)
                with gr.Tab("Dist. por página"):
                    pg2  = gr.Dataframe(label="Distribución por página Doc2", interactive=False)
        with gr.Tab("Doc3"):
            with gr.Tabs():
                with gr.Tab("Secciones"):
                    sec3 = gr.Dataframe(label="Secciones Doc3", interactive=False)
                with gr.Tab("Alertas"):
                    al3  = gr.Dataframe(label="Alertas Doc3", interactive=False)
                with gr.Tab("Estadísticas"):
                    st3  = gr.Dataframe(label="Estadísticas Doc3", interactive=False)
                with gr.Tab("Chunks"):
                    ch3  = gr.Dataframe(label="Chunks Doc3", interactive=False, max_height=300)
                with gr.Tab("Dist. por página"):
                    pg3  = gr.Dataframe(label="Distribución por página Doc3", interactive=False)

    comp = gr.Dataframe(label="Tabla Comparativa", interactive=False)
    numc = gr.Dataframe(label="Comparación Numérica", interactive=False)

    run_btn.click(
        analyze_documents,
        inputs=[files],
        outputs=[
            resumen,
            # Secciones
            sec1, sec2, sec3,
            # Alertas
            al1, al2, al3,
            # Comparativas
            comp, numc,
            # Métricas
            st1, st2, st3,
            ch1, ch2, ch3,
            pg1, pg2, pg3,
        ]
    )

if __name__ == "__main__":
    demo.launch()
