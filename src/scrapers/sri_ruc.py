from __future__ import annotations
import time
import requests
from typing import Any, List

class RUCServiceError(Exception):
    pass

class RUCHTTPService:
    BASE = "https://srienlinea.sri.gob.ec/sri-catastro-sujeto-servicio-internet/rest"

    def __init__(self, timeout: int = 15, retries: int = 2, backoff: float = 0.6):
        self.timeout = timeout
        self.retries = retries
        self.backoff = backoff
        self.s = requests.Session()
        self.s.headers.update({
            "Accept": "application/json",
            "User-Agent": "MAS-RUC-HTTP/1.0",
        })

    def get_contribuyente(self, ruc: str) -> List[dict]:
        """
        Llama a:
        /ConsolidadoContribuyente/obtenerPorNumerosRuc?&ruc=<ruc>
        Retorna una lista (normalmente tamaño 1).
        """
        url = f"{self.BASE}/ConsolidadoContribuyente/obtenerPorNumerosRuc?&ruc={ruc}"
        last_err: Exception | None = None
        for i in range(self.retries + 1):
            try:
                resp = self.s.get(url, timeout=self.timeout)
                resp.raise_for_status()
                data = resp.json()
                return data if isinstance(data, list) else [data]
            except Exception as e:
                last_err = e
                time.sleep(self.backoff * (i + 1))
        raise RUCServiceError(f"Error consultando SRI: {last_err}")