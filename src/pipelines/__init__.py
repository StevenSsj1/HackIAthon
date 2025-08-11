"""
Paquete `pipelines`.

Expone el constructor principal `RAGGraphPipeline` y un helper
`build_default_pipeline(...)` con parámetros por defecto.

Uso típico:
    from src.pipelines import RAGGraphPipeline
    pipe = RAGGraphPipeline(openai_api_key=API_KEY)

o bien:
    from src.pipelines import build_default_pipeline
    pipe = build_default_pipeline(openai_api_key=API_KEY)
"""

from .rag_pipeline import RAGGraphPipeline
__all__ = ["RAGGraphPipeline", "build_default_pipeline"]


def build_default_pipeline(
    openai_api_key: str | None = None,
    *,
    use_llm_for_verify: bool = True,
    allowed_types: list[str] | set[str] | None = None,
    http_timeout: int = 15,
    compare_with_llm: bool = True,
) -> RAGGraphPipeline:
    """
    Crea una instancia de `RAGGraphPipeline` con valores razonables por defecto.

    Parámetros:
        openai_api_key: API key para LLMs (OpenAI).
        use_llm_for_verify: Si True, `VerifyAgent` usa LLM; si False, solo reglas.
        allowed_types: Tipos permitidos para validación RUC (si aplica).
        http_timeout: Timeout en segundos para consultas HTTP (RUC/SRI).
        compare_with_llm: Si True, genera narrativa comparativa con LLM.

    Devuelve:
        RAGGraphPipeline listo para usar.
    """
    return RAGGraphPipeline(
        openai_api_key=openai_api_key,
        use_llm_for_verify=use_llm_for_verify,
        allowed_types=allowed_types,
        http_timeout=http_timeout,
        compare_with_llm=compare_with_llm,
    )
