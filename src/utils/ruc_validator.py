import re

class RUCValidator:
    def __init__(self):
        pass

    def extract_ruc(self, sections: dict) -> str:
        """
        Busca un RUC en cualquier sección (puedes mejorar para buscar solo en las económicas/identidad).
        """
        ruc_pattern = r"\b09\d{9}\b"  # Patrón típico RUC de Ecuador (puedes ajustar)
        for sec_text in sections.values():
            found = re.findall(ruc_pattern, sec_text)
            if found:
                return found[0]
        return ""

    def validate_ruc(self, ruc: str) -> bool:
        """
        Valida que el RUC tenga la estructura básica. Puedes conectar con una API real si existe.
        """
        return len(ruc) == 11 and ruc.isdigit() and ruc.startswith("09")