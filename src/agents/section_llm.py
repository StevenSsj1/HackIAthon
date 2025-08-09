import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from langchain.text_splitter import RecursiveCharacterTextSplitter

class SectionLLMAgent:
    def __init__(self, llm, secciones_objetivo=None):
        """
        llm: instancia de OpenAIProvider (con llm.model_name ya configurado)
        secciones_objetivo: lista de nombres de secciones a extraer
        """
        self.llm = llm
        self.secciones = secciones_objetivo or [
            "garantías", "multas", "plazos", "presupuesto", "formas de pago",
            "objeto del contrato", "penalidades", "anexos", "requisitos técnicos",
            "condiciones legales", "condiciones económicas"
        ]

        # Patrones regex más precisos por categoría
        self.regex_patterns = {
            'legal': [
                r"\b(?:garant[ií]as?|responsabilidad|obligaci[oó]n|derecho|ley|legal|jur[ií]dico|contrato|cl[aá]usula)\b",
                r"\b(?:multas?|sanci[oó]n|penalidad|incumplimiento|infracci[oó]n|demanda|litigio|tribunal)\b",
                r"\b(?:plazo|t[eé]rmino|vigencia|vencimiento|notificaci[oó]n|intimaci[oó]n)\b",
                r"\b(?:normativa|reglamento|legislaci[oó]n|c[oó]digo|decreto|resoluci[oó]n)\b",
            ],
            'technical': [
                r"\b(?:especificaci[oó]n|t[eé]cnico|calidad|norma|est[aá]ndar|procedimiento|metodolog[ií]a)\b",
                r"\b(?:materiales?|equipos?|herramientas?|maquinaria|tecnolog[ií]a|sistema)\b",
                r"\b(?:construcci[oó]n|instalaci[oó]n|montaje|fabricaci[oó]n|producci[oó]n|manufactura)\b",
                r"\b(?:dise[nñ]o|ingeni[eé]r[ií]a|arquitectura|planificaci[oó]n|desarrollo|implementaci[oó]n)\b",
                r"\b(?:medici[oó]n|ensayo|prueba|control|supervisi[oó]n|inspecci[oó]n|verificaci[oó]n)\b",
            ],
            'economic': [
                r"\b(?:presupuesto|precio|costo|valor|monto|importe|suma|cantidad)\b",
                r"\b(?:pago|facturaci[oó]n|cobranza|honorarios?|remuneraci[oó]n|retribuci[oó]n)\b",
                r"\b(?:financiero|econ[oó]mico|monetario|fiscal|tributario|impuesto)\b",
                r"\b(?:inversi[oó]n|gasto|desembolso|anticipo|se[nñ]a|descuento|recargo)\b",
                r"\b(?:cotizaci[oó]n|oferta|propuesta|licitaci[oó]n|concurso|subasta)\b",
            ],
        }

        # Keywords con pesos por categoría
        self.weighted_keywords = {
            'legal': {
                'garantía': 3, 'responsabilidad': 3, 'obligación': 3, 'contrato': 3,
                'multa': 2, 'sanción': 2, 'penalidad': 2, 'plazo': 2,
                'ley': 2, 'legal': 2, 'jurídico': 2, 'cláusula': 2,
                'derecho': 1, 'normativa': 1, 'reglamento': 1,
            },
            'technical': {
                'especificación': 3, 'técnico': 3, 'calidad': 3, 'material': 3,
                'procedimiento': 2, 'metodología': 2, 'norma': 2, 'estándar': 2,
                'equipo': 2, 'construcción': 2, 'instalación': 2, 'diseño': 2,
                'ingeniería': 1, 'tecnología': 1, 'sistema': 1,
            },
            'economic': {
                'presupuesto': 3, 'precio': 3, 'costo': 3, 'pago': 3,
                'financiero': 2, 'económico': 2, 'valor': 2, 'monto': 2,
                'facturación': 2, 'honorario': 2, 'inversión': 2,
                'descuento': 1, 'anticipo': 1, 'cotización': 1,
            },
        }

        # Mapeo simple seccion -> categoría para filtrar
        self.section_to_category = {
            'garantías': 'legal',
            'multas': 'legal',
            'plazos': 'legal',
            'penalidades': 'legal',
            'condiciones legales': 'legal',
            'requisitos técnicos': 'technical',
            'presupuesto': 'economic',
            'formas de pago': 'economic',
            'condiciones económicas': 'economic',
        }
        # Splitter token-aware para textos largos (usa tiktoken si está disponible)
        try:
            self.splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
                model_name=getattr(self.llm, "model_name", "gpt-3.5-turbo-16k"),
                chunk_size=2000,
                chunk_overlap=200,
            )
        except Exception:
            # Fallback a caracteres
            self.splitter = RecursiveCharacterTextSplitter(
                chunk_size=3000,
                chunk_overlap=300,
                length_function=len
            )

    def _score_chunk(self, text: str) -> tuple[float, set[str]]:
        """Retorna (score, tags) usando regex y keywords ponderadas."""
        score = 0.0
        tags: set[str] = set()
        lowered = text.lower()

        # Regex hits
        for tag, patterns in self.regex_patterns.items():
            for pattern in patterns:
                if re.search(pattern, lowered, flags=re.IGNORECASE):
                    score += 2.0
                    tags.add(tag)
                    break

        # Weighted keywords
        for tag, weights in self.weighted_keywords.items():
            for kw, w in weights.items():
                if kw in lowered:
                    score += float(w)
                    tags.add(tag)

        return score, tags

    def classify_sections(self, text: str) -> dict:
        # Fragmentamos para no exceder contexto
        chunks = self.splitter.split_text(text)

        # Scoring y filtrado rápido para reducir llamadas al LLM
        filter_top_pct = float(os.getenv("SECTION_LLM_FILTER_TOP_PCT", "0.6"))
        min_keep = int(os.getenv("SECTION_LLM_MIN_KEEP", "12"))

        scored = [(chunk, *self._score_chunk(chunk)) for chunk in chunks]
        if scored:
            # Ordenamos por score descendente
            scored.sort(key=lambda x: x[1], reverse=True)
            keep_n = max(min_keep, int(len(scored) * filter_top_pct))
            scored = scored[:keep_n]
            filtered_chunks = [c for c, _, _ in scored]
        else:
            filtered_chunks = chunks

        prompts = [
            (
                "Eres un asistente experto en contratos y pliegos de licitación.\n"
                "Del siguiente fragmento, extrae el contenido de estas secciones y retorna\n"
                "un JSON donde todas las secciones tengan siempre un string (puede estar vacío), nunca null:\n"
                f"{self.secciones}\n\n"
                f"Fragmento:\n{chunk}"
            )
            for chunk in filtered_chunks
        ]

        # Concurrency control (reduce wall-clock). Ajustable por env.
        max_workers = int(os.getenv("SECTION_LLM_MAX_WORKERS", "6"))

        def _call_and_parse(prompt: str) -> dict:
            respuesta = self.llm.generate(
                prompt,
                temperature=0.0,
                max_tokens=2048,
            )
            r = respuesta.strip()
            if r.startswith("```json"):
                r = r.replace("```json", "").replace("```", "").strip()
            elif r.startswith("```"):
                r = r.replace("```", "").strip()
            try:
                parsed = json.loads(r)
            except json.JSONDecodeError:
                parsed = {sec: "" for sec in self.secciones}
            # Normalizamos a strings no vacíos
            return {sec: (parsed.get(sec, "") or "").strip() for sec in self.secciones}

        results = []
        if prompts:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                future_to_idx = {executor.submit(_call_and_parse, p): i for i, p in enumerate(prompts)}
                for future in as_completed(future_to_idx):
                    try:
                        results.append(future.result())
                    except Exception:
                        # En caso de error de red/rate-limit, devolvemos vacíos para ese chunk
                        results.append({sec: "" for sec in self.secciones})

        acumulado = {sec: [] for sec in self.secciones}
        for parsed in results:
            for sec in self.secciones:
                texto = parsed.get(sec, "")
                if texto:
                    acumulado[sec].append(texto)

        return {sec: "\n\n".join(acumulado[sec]) for sec in self.secciones}