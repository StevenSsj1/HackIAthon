# src/dashboard/metrics_page.py
import os, sys, io, tempfile
from typing import List, Dict, Tuple
import gradio as gr
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from src.dashboard.pages.library import list_uploaded_pdfs, get_file_path
from src.config import OPENAI_API_KEY
from src.agents.extractor import ExtractorAgent

# ---------- Config por defecto (ajústalo si cambia tu chunker) ----------
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 120
TOKENIZER_NAME = "cl100k_base"

# ---------- Helpers ----------
def _get_pdf_names() -> List[str]:
    rows = list_uploaded_pdfs()
    return [row[1] for row in rows] if rows else []

def refresh_choices():
    return gr.update(choices=_get_pdf_names())

def _safe_import_tiktoken():
    try:
        import tiktoken
        return tiktoken
    except Exception:
        return None

def _count_tokens(text: str, enc):
    if enc is None:
        return max(1, int(len(text or "") / 4))
    return len(enc.encode(text or ""))

_EXTRACTOR = ExtractorAgent(api_key=OPENAI_API_KEY, persist_dir=".chroma")

def _load_indexed_chunks_or_chunk(pdf_path: str, doc_name: str):
    """
    Preferimos chunks indexados (con metadata enriquecida) desde Chroma.
    Si no existe la colección, indexamos (caché) y devolvemos chunks.
    Fallback: re-chunk usando utils.chunk_pdf.
    """
    try:
        _ = _EXTRACTOR.build_vectorstore(pdf_path)   # no re-embebe si ya existe
        chunks = _EXTRACTOR.get_indexed_chunks(pdf_path)  # <- debe existir en tu ExtractorAgent
        if chunks and len(chunks) > 0:
            return chunks, "indexed"
    except Exception:
        pass

    # Fallback al chunker directo (mantén tu firma)
    from src.utils.pdf_parser import chunk_pdf
    try:
        chunks = chunk_pdf(pdf_path, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    except TypeError:
        chunks = chunk_pdf(pdf_path, CHUNK_SIZE, CHUNK_OVERLAP)

    # completa doc_name en metadata si no está
    for c in chunks:
        c.metadata = {**(c.metadata or {}), "doc_name": c.metadata.get("doc_name", doc_name)}
    return chunks, "fallback_chunker"

def _compute_doc_metrics(pdf_path: str, doc_name: str):
    """
    Devuelve:
      stats_df (key->value)
      chunks_df (por chunk)
      pages_df (distribución por página)
      sections_df (conteo por sección detectada en metadata)
    """
    tiktoken_mod = _safe_import_tiktoken()
    enc = tiktoken_mod.get_encoding(TOKENIZER_NAME) if tiktoken_mod else None

    chunks, source = _load_indexed_chunks_or_chunk(pdf_path, doc_name)

    rows = []
    for i, d in enumerate(chunks):
        text = d.page_content or ""
        meta = d.metadata or {}
        rows.append({
            "documento": doc_name,
            "chunk_id": i,
            "page": meta.get("page", None),
            "chunk_index": meta.get("chunk_index", None),
            "section": meta.get("section", None),
            "doc_id": meta.get("doc_id", None),
            "chars": len(text),
            "tokens": _count_tokens(text, enc),
        })

    if rows:
        chunks_df = pd.DataFrame(rows)
        # Métricas agregadas
        n_chunks = len(chunks_df)
        total_chars = int(chunks_df["chars"].sum())
        total_tokens = int(chunks_df["tokens"].sum())

        # Páginas estimadas (PyPDFLoader -> page 0-based)
        try:
            max_page = int(chunks_df["page"].max())
            n_pages = (max_page + 1) if not np.isnan(max_page) else None
        except Exception:
            n_pages = None

        # p95/p99 útiles para ajustar chunk_size
        p95 = float(chunks_df["tokens"].quantile(0.95))
        p99 = float(chunks_df["tokens"].quantile(0.99))

        # doc_id consistente si existía
        doc_id = chunks_df["doc_id"].dropna().unique().tolist()
        doc_id = doc_id[0] if doc_id else ""

        stats_pairs = [
            ("Documento", doc_name),
            ("Doc ID", doc_id),
            ("Origen chunks", source),
            ("Páginas (estimadas)", n_pages),
            ("Chunks", n_chunks),
            ("Chars totales", total_chars),
            ("Tokens totales", total_tokens),
            ("Chars/Chunk prom", round(float(chunks_df["chars"].mean()), 2)),
            ("Tokens/Chunk prom", round(float(chunks_df["tokens"].mean()), 2)),
            ("Tokens/Chunk mediana", round(float(chunks_df["tokens"].median()), 2)),
            ("Tokens/Chunk p95", round(p95, 2)),
            ("Tokens/Chunk p99", round(p99, 2)),
            ("Tokens máx chunk", int(chunks_df["tokens"].max())),
            ("Tokens mín chunk", int(chunks_df["tokens"].min())),
            ("Chunk size (cfg)", CHUNK_SIZE),
            ("Chunk overlap (cfg)", CHUNK_OVERLAP),
            ("Tokenizer", TOKENIZER_NAME if enc is not None else "aprox chars/4"),
        ]
        stats_df = pd.DataFrame(stats_pairs, columns=["Métrica", "Valor"])

        # Distribución por página
        if chunks_df["page"].notna().any():
            pages_df = (chunks_df.groupby("page").size()
                        .reset_index(name="chunks_en_pagina")
                        .sort_values("page"))
        else:
            pages_df = pd.DataFrame(columns=["page", "chunks_en_pagina"])

        # Conteo por sección (si metadata.section existe)
        if "section" in chunks_df.columns and chunks_df["section"].notna().any():
            sections_df = (chunks_df.groupby("section").size()
                           .reset_index(name="chunks")
                           .sort_values("chunks", ascending=False))
        else:
            sections_df = pd.DataFrame(columns=["section", "chunks"])
    else:
        chunks_df  = pd.DataFrame(columns=["documento","chunk_id","page","chunk_index","section","doc_id","chars","tokens"])
        stats_df   = pd.DataFrame(columns=["Métrica","Valor"])
        pages_df   = pd.DataFrame(columns=["page","chunks_en_pagina"])
        sections_df= pd.DataFrame(columns=["section","chunks"])

    return stats_df, chunks_df, pages_df, sections_df

def _plot_tokens_hist(chunks_df: pd.DataFrame, title="Distribución de tokens/chunk"):
    fig = plt.figure()
    if chunks_df is None or chunks_df.empty:
        plt.title(title); plt.text(0.5,0.5,"Sin datos",ha="center",va="center"); plt.axis("off"); return fig
    plt.hist(chunks_df["tokens"], bins=30)
    plt.title(title); plt.xlabel("tokens por chunk"); plt.ylabel("frecuencia")
    return fig

def _plot_chunks_per_page(pages_df: pd.DataFrame, title="Chunks por página"):
    fig = plt.figure()
    if pages_df is None or pages_df.empty:
        plt.title(title); plt.text(0.5,0.5,"Sin datos",ha="center",va="center"); plt.axis("off"); return fig
    plt.bar(pages_df["page"].astype(int), pages_df["chunks_en_pagina"])
    plt.title(title); plt.xlabel("página"); plt.ylabel("chunks")
    return fig

def _plot_top_sections(sections_df: pd.DataFrame, title="Top secciones por #chunks", topn=12):
    fig = plt.figure()
    if sections_df is None or sections_df.empty:
        plt.title(title); plt.text(0.5,0.5,"Sin datos",ha="center",va="center"); plt.axis("off"); return fig
    df = sections_df.head(topn)
    plt.barh(df["section"].astype(str), df["chunks"])
    plt.gca().invert_yaxis()
    plt.title(title); plt.xlabel("chunks"); plt.ylabel("sección")
    return fig

def _bytes_to_tempfile(data: bytes, filename: str):
    if not data: return None
    fd, path = tempfile.mkstemp(suffix="__"+filename)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    return path

def _analyze(selected_files: List[str]):
    names = selected_files or []
    if not names:
        empty = pd.DataFrame()
        return ("Selecciona al menos un PDF.", empty, empty, empty, None, None, None, None, None)

    all_stats = []
    all_chunks = []
    all_pages = []
    all_sections = []

    for nm in names:
        p = get_file_path(nm)
        if not p: continue
        stats, chunks, pages, sections = _compute_doc_metrics(p, nm)
        stats.insert(0, "Documento", nm)
        if not stats.empty: all_stats.append(stats)
        if not chunks.empty: all_chunks.append(chunks)
        if not pages.empty:
            dfp = pages.copy(); dfp.insert(0, "documento", nm); all_pages.append(dfp)
        if not sections.empty:
            dfs = sections.copy(); dfs.insert(0, "documento", nm); all_sections.append(dfs)

    stats_df   = pd.concat(all_stats, ignore_index=True) if all_stats else pd.DataFrame(columns=["Documento","Métrica","Valor"])
    chunks_df  = pd.concat(all_chunks, ignore_index=True) if all_chunks else pd.DataFrame(columns=["documento","chunk_id","page","chunk_index","section","doc_id","chars","tokens"])
    pages_df   = pd.concat(all_pages, ignore_index=True) if all_pages else pd.DataFrame(columns=["documento","page","chunks_en_pagina"])
    section_df = pd.concat(all_sections, ignore_index=True) if all_sections else pd.DataFrame(columns=["documento","section","chunks"])

    # CSVs
    csv_stats  = stats_df.to_csv(index=False).encode("utf-8") if not stats_df.empty else b""
    csv_chunks = chunks_df.to_csv(index=False).encode("utf-8") if not chunks_df.empty else b""
    csv_pages  = pages_df.to_csv(index=False).encode("utf-8") if not pages_df.empty else b""
    csv_secs   = section_df.to_csv(index=False).encode("utf-8") if not section_df.empty else b""
    path_stats  = _bytes_to_tempfile(csv_stats,  "metrics_stats.csv")
    path_chunks = _bytes_to_tempfile(csv_chunks, "metrics_chunks.csv")
    path_pages  = _bytes_to_tempfile(csv_pages,  "metrics_pages.csv")
    path_secs   = _bytes_to_tempfile(csv_secs,   "metrics_sections.csv")

    # Gráficos (si hay un solo doc, usa ese; si hay varios, usa agregados)
    if len(names) == 1:
        nm = names[0]
        dfc = chunks_df[chunks_df["documento"] == nm] if not chunks_df.empty else pd.DataFrame()
        dfp = pages_df[pages_df["documento"] == nm] if not pages_df.empty else pd.DataFrame()
        dfs = section_df[section_df["documento"] == nm] if not section_df.empty else pd.DataFrame()
    else:
        dfc, dfp, dfs = chunks_df, pages_df, section_df

    fig_hist  = _plot_tokens_hist(dfc)
    fig_pages = _plot_chunks_per_page(dfp)
    fig_secs  = _plot_top_sections(dfs)

    return (
        f"Métricas generadas: {', '.join(names)}",
        stats_df, chunks_df, pages_df, section_df,
        fig_hist, fig_pages, fig_secs,
        path_stats, path_chunks, path_pages, path_secs
    )

class MetricsPage:
    def render(self):
        with gr.Blocks() as self.demo:
            gr.Markdown("## 📈 Métricas de Chunking e Indexado (agentes)")
            gr.Markdown("Revisa longitudes de chunks, tokens, distribución por página y secciones detectadas (metadata).")

            with gr.Row():
                sel = gr.Dropdown(label="Selecciona documentos", choices=_get_pdf_names(), multiselect=True, interactive=True)
            with gr.Row():
                refresh_btn = gr.Button("🔄 Refrescar", variant="secondary")
                run_btn     = gr.Button("Calcular métricas", variant="primary")

            status = gr.Textbox(label="Estado", lines=1)

            with gr.Tabs():
                with gr.Tab("KPIs"):
                    stats_df = gr.Dataframe(label="Métricas agregadas por documento", wrap=True, interactive=False)
                with gr.Tab("Chunks"):
                    chunks_df = gr.Dataframe(label="Chunks (con metadata)", wrap=True, interactive=False, max_height=320)
                with gr.Tab("Por página"):
                    pages_df = gr.Dataframe(label="Distribución de chunks por página", wrap=True, interactive=False)
                with gr.Tab("Secciones"):
                    sections_df = gr.Dataframe(label="Chunks por sección (metadata.section)", wrap=True, interactive=False)

                with gr.Tab("Gráficos"):
                    hist_fig   = gr.Plot(label="Histograma tokens/chunk")
                    pages_fig  = gr.Plot(label="Chunks por página")
                    secs_fig   = gr.Plot(label="Top secciones por #chunks")

            with gr.Row():
                dl_stats  = gr.File(label="⬇️ KPIs CSV", interactive=False)
                dl_chunks = gr.File(label="⬇️ Chunks CSV", interactive=False)
                dl_pages  = gr.File(label="⬇️ Páginas CSV", interactive=False)
                dl_secs   = gr.File(label="⬇️ Secciones CSV", interactive=False)

            refresh_btn.click(fn=refresh_choices, inputs=None, outputs=sel)
            self.demo.load(fn=refresh_choices, inputs=None, outputs=sel)

            run_btn.click(
                fn=_analyze,
                inputs=[sel],
                outputs=[status, stats_df, chunks_df, pages_df, sections_df,
                         hist_fig, pages_fig, secs_fig,
                         dl_stats, dl_chunks, dl_pages, dl_secs],
                show_progress="full",
            )

        return self.demo

demo = MetricsPage()
