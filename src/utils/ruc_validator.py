import re

class RUCValidator:
    def __init__(self):
        pass

    def extract_ruc(self, sections: dict) -> str:
        """
        Busca un RUC en cualquier sección (puedes mejorar para buscar solo en las económicas/identidad).
        """
        ruc_pattern = r"\b\d{13}\b"

        for sec_text in sections.values():
            found = re.findall(ruc_pattern, sec_text)
            if found:
                return found[0]
        return ""

    def validate_ruc(self, ruc: str) -> bool:
        """
        Valida que el RUC tenga la estructura básica. Puedes conectar con una API real si existe.
        """
        return len(ruc) == 13 and ruc.isdigit()
    