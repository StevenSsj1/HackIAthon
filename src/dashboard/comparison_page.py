import os, sys
from typing import List, Dict
import gradio as gr
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from src.dashboard.library import list_uploaded_pdfs, get_file_path
from src.config import OPENAI_API_KEY
from src.pipelines.rag_pipeline import RAGGraphPipeline

def _get_pdf_names() -> List[str]:
    rows = list_uploaded_pdfs()
    return [row[1] for row in rows] if rows else []

def refresh_choices():
    return gr.update(choices=_get_pdf_names())

def _empty_fig(title: str):
    fig = plt.figure()
    plt.title(title)
    plt.text(0.5, 0.5, "Sin datos suficientes", ha="center", va="center")
    plt.axis("off")
    return fig

def _bar_if_possible(x, y, title: str):
    try:
        fig = plt.figure()
        plt.bar(x, y)
        plt.title(title)
        plt.xticks(rotation=20, ha="right")
        return fig
    except Exception:
        return _empty_fig(title)

def _scatter_if_possible(x, y, size=None, title: str = ""):
    try:
        fig = plt.figure()
        if size is not None:
            plt.scatter(x, y, s=size)
        else:
            plt.scatter(x, y)
        plt.title(title or "Gráfico")
        plt.xlabel("Presupuesto (USD)")
        plt.ylabel("Plazo (días)")
        plt.xticks(rotation=20, ha="right")
        return fig
    except Exception:
        return _empty_fig(title or "Gráfico")

def _build_compare_plots(numeric_df: pd.DataFrame, risk_df: pd.DataFrame) -> Dict[str, plt.Figure | None]:
    out = {"presupuesto":None, "plazo":None, "garantia":None,
           "scatter_precio_plazo":None, "riesgos_total":None}

    if numeric_df is None or numeric_df.empty:
        return {k: _empty_fig(k) for k in out.keys()}

    # Garantiza columnas
    for c in ["documento","presupuesto_usd","plazo_dias","garantia_pct","anticipo_pct"]:
        if c not in numeric_df.columns:
            numeric_df[c] = pd.NA
    df = numeric_df.copy()

    out["presupuesto"] = _bar_if_possible(df["documento"], df["presupuesto_usd"], "Presupuesto (USD)")
    out["plazo"]       = _bar_if_possible(df["documento"], df["plazo_dias"], "Plazo (días)")
    out["garantia"]    = _bar_if_possible(df["documento"], df["garantia_pct"], "Garantía (%)")

    # Scatter precio vs plazo (tamaño ~ garantía o anticipo)
    try:
        s = (df["garantia_pct"].fillna(0) * 8)  # tamaño base
        out["scatter_precio_plazo"] = _scatter_if_possible(df["presupuesto_usd"], df["plazo_dias"], size=s, title="Precio vs Plazo (tamaño∝Garantía)")
        plt.xlabel("Presupuesto (USD)"); plt.ylabel("Plazo (días)")
    except Exception:
        out["scatter_precio_plazo"] = _empty_fig("Precio vs Plazo")

    # Barras riesgos totales
    if risk_df is None or risk_df.empty:
        out["riesgos_total"] = _empty_fig("Riesgos totales")
    else:
        try:
            out["riesgos_total"] = _bar_if_possible(risk_df["documento"], risk_df["total_hallazgos"], "Riesgos totales por documento")
        except Exception:
            out["riesgos_total"] = _empty_fig("Riesgos totales")

    return out

_PIPELINE = None
def _get_pipeline():
    global _PIPELINE
    if _PIPELINE is None:
        _PIPELINE = RAGGraphPipeline(openai_api_key=OPENAI_API_KEY)
    return _PIPELINE

def run_comparison(selected_files: List[str]):
    names = selected_files or []
    if not names:
        empty = pd.DataFrame()
        return ("Selecciona al menos un archivo.", empty, empty, empty, empty, "", None, None, None, None)

    doc_paths = {}
    for nm in names:
        p = get_file_path(nm)
        if p:
            doc_paths[nm] = p

    pipe = _get_pipeline()
    results = pipe.run(doc_paths)

    comp_df = results.get("comparison_table", pd.DataFrame())              # secciones texto
    num_df  = results.get("numeric_comparison", pd.DataFrame())            # ahora con columnas extra
    alerts  = results.get("alerts", {})                                    # dict por doc -> seccion -> [findings]

    # DF de riesgos
    risk_df = pipe.comparator.build_risk_df(alerts)

    # Ranking (mantenemos el simple con num_df)
    ranked = pipe.comparator.rank_offers(num_df)

    # Narrativa mejorada con LLM usando ambos DFs
    try:
        from src.agents.compare_llm import CompareNarratorAgent
        narrator = CompareNarratorAgent(api_key=OPENAI_API_KEY)
        # pasamos SOLO el “objeto del contrato” por doc
        sections_lite = {}
        for doc, secs in (results.get("sections") or {}).items():
            obj = (secs.get("objeto del contrato","") or "")[:700]
            sections_lite[doc] = {"objeto del contrato": obj}
        narrative = narrator.summarize(num_df, risk_df, sections_lite)
    except Exception as e:
        narrative = f"(Narrativa no disponible: {e})"

    figs = _build_compare_plots(num_df, risk_df)

    return (
        f"Comparados: {', '.join(names)}",
        comp_df,
        num_df,
        risk_df,
        ranked,
        narrative,
        figs["presupuesto"],
        figs["plazo"],
        figs["garantia"],
        figs["scatter_precio_plazo"],
    )

with gr.Blocks() as demo:
    gr.Markdown("## 🧮 Comparación de Oferentes (multi-documento)")

    with gr.Row():
        file_selector = gr.Dropdown(
            label="Seleccionar documentos",
            choices=_get_pdf_names(),
            multiselect=True,
            interactive=True,
        )
        refresh_btn = gr.Button("🔄 Refrescar", variant="secondary")
        run_btn = gr.Button("Comparar", variant="primary")

    status = gr.Textbox(label="Estado", lines=1)

    with gr.Tabs():
        with gr.Tab("Comparación (texto)"):
            comp = gr.Dataframe(label="Tabla comparativa (secciones)", interactive=False, wrap=True)
            numc = gr.Dataframe(label="Comparación numérica", interactive=False)
            riskc = gr.Dataframe(label="Comparación de riesgos (conteos)", interactive=False)
            ranking = gr.Dataframe(label="Ranking de oferentes", interactive=False)
            narrative = gr.Textbox(label="Resumen comparativo", lines=10)

        with gr.Tab("Gráficos"):
            pres_plot = gr.Plot(label="Presupuesto (USD)")
            plazo_plot = gr.Plot(label="Plazo (días)")
            gar_plot = gr.Plot(label="Garantía (%)")
            sp_plot = gr.Plot(label="Precio vs Plazo (tamaño∝Garantía)")

    refresh_btn.click(fn=refresh_choices, inputs=None, outputs=file_selector)
    demo.load(fn=refresh_choices, inputs=None, outputs=file_selector)

    run_btn.click(
        fn=run_comparison,
        inputs=[file_selector],
        outputs=[status, comp, numc, riskc, ranking, narrative, pres_plot, plazo_plot, gar_plot, sp_plot],
        show_progress="full",
    )
