# Archivo __init__.py para el directorio de páginas
# Permite importar todos los módulos de páginas

from . import landing
from . import library
from . import analysis_page
from . import comparison_page
from . import alignment_page
from . import metrics_page

__all__ = [
    'landing',
    'library', 
    'analysis_page',
    'comparison_page',
    'alignment_page',
    'metrics_page'
]
