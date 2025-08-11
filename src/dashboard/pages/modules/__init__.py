"""
Módulos para el dashboard de análisis de documentos.

Este paquete contiene los componentes modulares para:
- PDFViewer: Visualización y renderizado de PDFs
- SectionNavigator: Navegación por secciones
- DataFilter: Filtrado de datos del análisis  
- DocumentManager: Gestión de documentos
"""

from .visualization_pdf import PDFViewer
from .navigation_section import SectionNavigator
from .filter import DataFilter
from .document_manager import DocumentManager

__all__ = [
    'PDFViewer',
    'SectionNavigator', 
    'DataFilter',
    'DocumentManager'
]