# src/dashboard/alignment_page.py
import tempfile, os, sys, io
from typing import List, Dict, Tuple
import gradio as gr
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from src.dashboard.pages.library import list_uploaded_pdfs, get_file_path
from src.config import OPENAI_API_KEY
from src.agents.extractor import ExtractorAgent
from src.agents.section_llm import SectionLLMAgent, SECTION_ALIASES
from src.agents.align_sheets import AlignmentAgent
from src.utils.openai_llm import OpenAIProvider

# ---------- Helpers ----------
def _get_pdf_names() -> List[str]:
    rows = list_uploaded_pdfs()
    return [row[1] for row in rows] if rows else []

def refresh_choices():
    opts = _get_pdf_names()
    return gr.update(choices=opts), gr.update(choices=opts)

_SEM_MAP = {
    "Alineado": ("🟢", "#16a34a"),
    "Igual": ("🟢", "#16a34a"),
    "Parcial": ("🟡", "#ca8a04"),
    "Más fuerte": ("🟢", "#16a34a"),
    "Más estricto": ("🟢", "#16a34a"),
    "Más laxo": ("🟠", "#f97316"),
    "Más débil": ("🟠", "#f97316"),
    "Desalineado": ("🔴", "#dc2626"),
    "Incompleto": ("🔴", "#dc2626"),
    "Sin coincidencia": ("🔴", "#dc2626"),
}

def _status_badge(s: str) -> str:
    if not s: return ""
    emoji, color = _SEM_MAP.get(s, ("⚪", "#6b7280"))
    return f'<span style="display:inline-flex;align-items:center;gap:.35rem;padding:.15rem .5rem;border-radius:.6rem;background:{color}1a;color:{color};font-weight:600">{emoji} {s}</span>'

def _df_with_badges(df: pd.DataFrame) -> str:
    if df is None or df.empty:
        return "<div style='opacity:.7'>Sin resultados</div>"
    cols = ["seccion","estado","notas","pliego_extracto","contrato_extracto","referencia_contrato"]
    for c in cols:
        if c not in df.columns: df[c] = ""
    def _clip(x, n=360):
        x = str(x or "")
        return (x[:n] + "…") if len(x) > n else x
    rows = []
    for _, r in df.iterrows():
        rows.append(f"""
        <tr>
          <td style="vertical-align:top"><b>{r['seccion']}</b></td>
          <td style="vertical-align:top">{_status_badge(str(r['estado']))}</td>
          <td style="vertical-align:top">{_clip(r['notas'], 240)}</td>
          <td style="vertical-align:top;white-space:pre-wrap">{_clip(r['pliego_extracto'])}</td>
          <td style="vertical-align:top;white-space:pre-wrap">{_clip(r['contrato_extracto'])}</td>
          <td style="vertical-align:top">{_clip(r['referencia_contrato'], 140)}</td>
        </tr>""")
    head = """
    <thead style="background:#f3f4f6">
      <tr>
        <th>Sección</th><th>Estado</th><th>Notas</th>
        <th>Pliego (extracto)</th><th>Contrato (extracto)</th><th>Ref.</th>
      </tr>
    </thead>"""
    return f"""
    <div style="overflow:auto;border:1px solid #e5e7eb;border-radius:.6rem">
      <table style="width:100%;border-collapse:collapse;font-size:.92rem">
        {head}
        <tbody>{''.join(rows)}</tbody>
      </table>
    </div>"""

def _plot_status_counts(df: pd.DataFrame):
    fig = plt.figure()
    plt.title("Conteo por estado de alineación")
    if df is None or df.empty or "estado" not in df.columns:
        plt.text(0.5, 0.5, "Sin datos suficientes", ha="center", va="center")
        plt.axis("off")
        return fig
    counts = df["estado"].value_counts()
    plt.bar(counts.index, counts.values)
    plt.xticks(rotation=25, ha="right")
    return fig

# ---------- Singletons (evita re-ejecutar RAG completo) ----------
_OPENAI = OpenAIProvider(api_key=OPENAI_API_KEY)
_EXTRACTOR = ExtractorAgent(api_key=OPENAI_API_KEY, persist_dir=".chroma")

def _sections_for_doc(name: str, path: str):
    # Índice cacheado por Chroma persistente
    _ = _EXTRACTOR.build_vectorstore(path)
    chunks = _EXTRACTOR.get_indexed_chunks(path)   # requiere que tu ExtractorAgent tenga este método
    retriever = _EXTRACTOR.get_retriever(path)
    full_text = _EXTRACTOR.extract_full_text(path)
    sec_agent = SectionLLMAgent(_OPENAI, retriever=retriever, render_mode="clean")
    out = sec_agent.classify_sections(full_text, chunks=chunks)
    sections = out.get("sections_clean", out.get("sections_raw", out))
    return sections, chunks

def run_alignment(pliego_name: str, contrato_name: str):
    if not pliego_name or not contrato_name:
        return ("Elige un Pliego y un Contrato.", "", pd.DataFrame(), pd.DataFrame(), "", None, None)
    if pliego_name == contrato_name:
        return ("Debes escoger archivos distintos.", "", pd.DataFrame(), pd.DataFrame(), "", None, None)

    p_path = get_file_path(pliego_name)
    c_path = get_file_path(contrato_name)
    if not p_path or not c_path:
        return ("No se encuentran los archivos seleccionados.", "", pd.DataFrame(), pd.DataFrame(), "", None, None)

    # Secciones/chunks (rápido por cache)
    p_secs, p_chunks = _sections_for_doc(pliego_name, p_path)
    c_secs, c_chunks = _sections_for_doc(contrato_name, c_path)

    sections = {pliego_name: p_secs, contrato_name: c_secs}
    chunks   = {pliego_name: p_chunks, contrato_name: c_chunks}
    doc_paths = {pliego_name: p_path, contrato_name: c_path}

    aligner = AlignmentAgent(llm=_OPENAI, extractor=_EXTRACTOR, api_key=OPENAI_API_KEY)
    result = aligner.compare_pair(
        pliego_name=pliego_name,
        contrato_name=contrato_name,
        sections=sections,
        chunks=chunks,
        doc_paths=doc_paths,
    )

    table = result.get("alignment_table", pd.DataFrame())
    nums  = result.get("numeric_alignment", pd.DataFrame())
    narr  = result.get("alignment_narrative", "")

    html_tbl = _df_with_badges(table)
    status_plot = _plot_status_counts(table)

    # Descargas (usemos DownloadButton para no escribir archivos)
    csv_table = table.to_csv(index=False).encode("utf-8") if isinstance(table, pd.DataFrame) and not table.empty else b""
    csv_nums  = nums.to_csv(index=False).encode("utf-8")   if isinstance(nums,  pd.DataFrame) and not nums.empty  else b""

    # NUEVO: convertir a archivos temporales
    tbl_path  = _bytes_to_tempfile(csv_table, "alineacion_pliego_contrato.csv")
    nums_path = _bytes_to_tempfile(csv_nums,  "alineacion_numericos.csv")

    return (f"Alineados: {pliego_name} ↔ {contrato_name}", html_tbl, table, nums, narr, tbl_path, nums_path)

def _bytes_to_tempfile(data: bytes, filename: str) -> str | None:
    if not data:
        return None
    # Creamos un archivo temporal con el sufijo correcto
    fd, path = tempfile.mkstemp(suffix=("__" + filename))
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    return path

class AlignmentPage:
    def render(self):
        with gr.Blocks() as self.demo:
            gr.Markdown("## 🔗 Alineación Pliego ↔ Contrato (mismo oferente)")
            gr.Markdown("Selecciona **un Pliego** y **un Contrato** (ya subidos en /Home). No se re-ejecuta todo el RAG; se usa cache del índice.")

            with gr.Row():
                pliego_dd   = gr.Dropdown(label="Pliego", choices=_get_pdf_names(), interactive=True)
                contrato_dd = gr.Dropdown(label="Contrato", choices=_get_pdf_names(), interactive=True)
            with gr.Row():
                refresh_btn = gr.Button("🔄 Refrescar")
                run_btn     = gr.Button("Alinear", variant="primary")

            status = gr.Textbox(label="Estado", lines=1)
            html_table = gr.HTML(label="Alineación por sección (Semáforo)")

            with gr.Tabs():
                with gr.Tab("Tabla (raw)"):
                    align_df = gr.Dataframe(label="Alineación (extractos y estado)", interactive=False, wrap=True)
                with gr.Tab("Números"):
                    align_num = gr.Dataframe(label="Numéricos (garantía/plazo/presupuesto/sim)", interactive=False)
                with gr.Tab("Narrativa"):
                    narrativa = gr.Textbox(label="Narrativa ejecutiva", lines=10)
                with gr.Tab("Resumen por estado"):
                    status_fig = gr.Plot(label="Conteo por estado")

            with gr.Row():
                dl_tbl  = gr.File(label="⬇️ Alineación CSV", interactive=False)
                dl_nums = gr.File(label="⬇️ Numéricos CSV", interactive=False)

            refresh_btn.click(fn=refresh_choices, inputs=None, outputs=[pliego_dd, contrato_dd])
            self.demo.load(fn=refresh_choices, inputs=None, outputs=[pliego_dd, contrato_dd])

            run_btn.click(
                fn=run_alignment,
                inputs=[pliego_dd, contrato_dd],
                outputs=[status, html_table, align_df, align_num, narrativa, dl_tbl, dl_nums],
                show_progress="full",
            ).then(
                fn=lambda tbl: _plot_status_counts(tbl),
                inputs=align_df,
                outputs=status_fig
            )

        return self.demo

demo = AlignmentPage()
