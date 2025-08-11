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

def _build_compare_plots(numeric_df: pd.DataFrame) -> Dict[str, plt.Figure | None]:
    imgs = {"presupuesto":None, "plazo":None, "garantia":None}
    if numeric_df is None or numeric_df.empty:
        return imgs

    for c in ["documento","presupuesto_usd","plazo_dias","garantia_pct"]:
        if c not in numeric_df.columns:
            numeric_df[c] = pd.NA

    # Presupuesto
    fig1 = plt.figure()
    plt.bar(numeric_df["documento"], numeric_df["presupuesto_usd"])
    plt.title("Presupuesto (USD)")
    plt.xticks(rotation=20, ha="right")
    imgs["presupuesto"] = fig1

    # Plazo
    fig2 = plt.figure()
    plt.bar(numeric_df["documento"], numeric_df["plazo_dias"])
    plt.title("Plazo (días)")
    plt.xticks(rotation=20, ha="right")
    imgs["plazo"] = fig2

    # Garantía
    fig3 = plt.figure()
    plt.bar(numeric_df["documento"], numeric_df["garantia_pct"])
    plt.title("Garantía (%)")
    plt.xticks(rotation=20, ha="right")
    imgs["garantia"] = fig3

    return imgs

def _rank_offers(numeric_df: pd.DataFrame, w_price=0.45, w_time=0.35, w_guarantee=0.20) -> pd.DataFrame:
    if numeric_df is None or numeric_df.empty:
        return pd.DataFrame()
    df = numeric_df.copy()
    for col in ["presupuesto_usd","plazo_dias","garantia_pct"]:
        if col not in df.columns:
            df[col] = pd.NA
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if df["presupuesto_usd"].notna().any():
        m, M = df["presupuesto_usd"].min(), df["presupuesto_usd"].max()
        df["presupuesto_usd_norm"] = (M - df["presupuesto_usd"])/(M - m) if (M is not None and m is not None and M>m) else 1.0
    else:
        df["presupuesto_usd_norm"] = 0.5

    if df["plazo_dias"].notna().any():
        m, M = df["plazo_dias"].min(), df["plazo_dias"].max()
        df["plazo_dias_norm"] = (M - df["plazo_dias"])/(M - m) if (M is not None and m is not None and M>m) else 1.0
    else:
        df["plazo_dias_norm"] = 0.5

    if df["garantia_pct"].notna().any():
        m, M = df["garantia_pct"].min(), df["garantia_pct"].max()
        df["garantia_pct_norm"] = (df["garantia_pct"] - m)/(M - m) if (M is not None and m is not None and M>m) else 1.0
    else:
        df["garantia_pct_norm"] = 0.5

    df["score"] = (
        w_price*df["presupuesto_usd_norm"] +
        w_time*df["plazo_dias_norm"] +
        w_guarantee*df["garantia_pct_norm"]
    )
    ranked = df.sort_values("score", ascending=False).reset_index(drop=True)
    return ranked[["documento","presupuesto_usd","plazo_dias","garantia_pct","score"]]

def _make_narrative(numeric_df: pd.DataFrame, ranked_df: pd.DataFrame) -> str:
    if numeric_df is None or numeric_df.empty:
        return "No hay datos numéricos para comparar."
    top = ranked_df.iloc[0] if not ranked_df.empty else None
    lines = []
    lines.append("Comparación entre oferentes (resumen):")
    if top is not None:
        lines.append(f"- Mejor puntaje: **{top['documento']}** (score {round(top['score'],3)}).")
    try:
        cheapest = numeric_df.sort_values("presupuesto_usd").iloc[0]
        lines.append(f"- Menor presupuesto: **{cheapest['documento']}** (≈ {cheapest['presupuesto_usd']}).")
    except Exception:
        pass
    try:
        fastest = numeric_df.sort_values("plazo_dias").iloc[0]
        lines.append(f"- Menor plazo: **{fastest['documento']}** (≈ {fastest['plazo_dias']} días).")
    except Exception:
        pass
    try:
        strongest = numeric_df.sort_values("garantia_pct", ascending=False).iloc[0]
        lines.append(f"- Mayor garantía: **{strongest['documento']}** (≈ {strongest['garantia_pct']}%).")
    except Exception:
        pass
    lines.append("Considera validar requisitos técnicos y legales específicos antes de decidir.")
    return "\n".join(lines)

_PIPELINE = None
def _get_pipeline():
    global _PIPELINE
    if _PIPELINE is None:
        # compare_with_llm=False (rápido)
        _PIPELINE = RAGGraphPipeline(openai_api_key=OPENAI_API_KEY, compare_with_llm=False)
    return _PIPELINE

def run_comparison(selected_files: List[str]):
    names = selected_files or []
    if not names:
        empty = pd.DataFrame()
        return ("Selecciona al menos un archivo.", empty, empty, empty, "", None, None, None)

    # Mapear a rutas
    doc_paths = {}
    for nm in names:
        p = get_file_path(nm)
        if p:
            doc_paths[nm] = p

    pipe = _get_pipeline()
    results = pipe.run(doc_paths)

    comp_df = results.get("comparison_table", pd.DataFrame())
    num_df  = results.get("numeric_comparison", pd.DataFrame())

    ranked = _rank_offers(num_df)
    narrative = _make_narrative(num_df, ranked)

    figs = _build_compare_plots(num_df)

    return (
        f"Comparados: {', '.join(names)}",
        comp_df,
        num_df,
        ranked,
        narrative,
        figs["presupuesto"],
        figs["plazo"],
        figs["garantia"],
    )

with gr.Blocks() as demo:
    gr.Markdown("## 🧮 Comparación de Oferentes (multi-documento)")
    gr.Markdown("Selecciona uno o más PDF ya subidos.")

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
            comp = gr.Dataframe(label="Tabla comparativa (secciones)", interactive=False)
            numc = gr.Dataframe(label="Comparación numérica normalizada", interactive=False)
            ranking = gr.Dataframe(label="Ranking de oferentes", interactive=False)
            narrative = gr.Textbox(label="Resumen comparativo", lines=8)

        with gr.Tab("Gráficos"):
            pres_plot = gr.Plot(label="Presupuesto (USD)")
            plazo_plot = gr.Plot(label="Plazo (días)")
            gar_plot = gr.Plot(label="Garantía (%)")

    refresh_btn.click(fn=refresh_choices, inputs=None, outputs=file_selector)
    demo.load(fn=refresh_choices, inputs=None, outputs=file_selector)

    run_btn.click(
        fn=run_comparison,
        inputs=[file_selector],
        outputs=[status, comp, numc, ranking, narrative, pres_plot, plazo_plot, gar_plot],
        show_progress="full",
    )
