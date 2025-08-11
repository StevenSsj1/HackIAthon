import pandas as pd
from typing import Tuple


class DataFilter:
    """Utilidades para filtrar datos del análisis por sección"""
    
    @staticmethod
    def filter_by_section(sections_df: pd.DataFrame, alerts_df: pd.DataFrame, selected_section: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Filtra los DataFrames por la sección seleccionada"""
        if not selected_section or selected_section == "Todas las secciones":
            return sections_df, alerts_df
            
        # Filtrar secciones
        filtered_sections = DataFilter._filter_dataframe_by_section(
            sections_df, selected_section, 'Sección'
        )
            
        # Filtrar alertas
        if not alerts_df.empty and 'Sección' in alerts_df.columns:
            filtered_alerts = DataFilter._filter_dataframe_by_section(
                alerts_df, selected_section, 'Sección'
            )
        elif not alerts_df.empty and 'Tipo' in alerts_df.columns:
            # Si no hay columna 'Sección', filtrar por descripción
            filtered_alerts = alerts_df[
                alerts_df['Tipo'].str.contains(selected_section, case=False, na=False) | 
                alerts_df['Descripción'].str.contains(selected_section, case=False, na=False)
            ]
        else:
            filtered_alerts = alerts_df
            
        return filtered_sections, filtered_alerts
    
    @staticmethod
    def _filter_dataframe_by_section(df: pd.DataFrame, section: str, column: str) -> pd.DataFrame:
        """Filtra un DataFrame por sección en una columna específica"""
        if df.empty or column not in df.columns:
            return df
            
        # Intentar coincidencia exacta primero
        exact_match = df[df[column] == section]
        if not exact_match.empty:
            return exact_match
        
        # Fallback a coincidencia parcial
        return df[df[column].str.contains(section, case=False, na=False)]
    
    @staticmethod
    def extract_sections_from_dataframe(df: pd.DataFrame, column: str = 'Sección') -> list[str]:
        """Extrae las secciones únicas de un DataFrame"""
        if df is None or df.empty or column not in df.columns:
            return []
        return list(df[column].unique())