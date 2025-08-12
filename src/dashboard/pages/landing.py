import gradio as gr
import os

def create_landing_page():
    """Crea la página de landing con un diseño moderno, minimalista y oscuro con estilos mejorados."""
    
    # CSS personalizado mejorado para el estilo oscuro y moderno
    custom_css = """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');
    
    .dark-theme {
        background: linear-gradient(135deg, #0a0a0a 0%, #1a1a1a 50%, #0f0f0f 100%);
        color: white;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        min-height: 100vh;
        position: relative;
        overflow-x: hidden;
    }
    
    .dark-theme::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        bottom: 0;
        background: radial-gradient(circle at 20% 80%, rgba(0, 212, 255, 0.1) 0%, transparent 50%),
                    radial-gradient(circle at 80% 20%, rgba(138, 43, 226, 0.1) 0%, transparent 50%);
        pointer-events: none;
        z-index: 0;
    }
    
    .content-wrapper {
        position: relative;
        z-index: 1;
    }
    
    .hero-title {
        font-size: clamp(3rem, 8vw, 5rem);
        font-weight: 900;
        background: linear-gradient(45deg, #ffffff, #00d4ff, #ffffff);
        background-size: 200% 200%;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        text-align: center;
        margin: 3rem 0 2rem 0;
        letter-spacing: 3px;
        animation: gradient-shift 3s ease-in-out infinite;
        text-shadow: 0 0 30px rgba(0, 212, 255, 0.3);
    }
    
    @keyframes gradient-shift {
        0%, 100% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
    }
    
    .hero-subtitle {
        font-size: clamp(1.1rem, 3vw, 1.4rem);
        color: #b0b0b0;
        text-align: center;
        margin: 1rem 0 2.5rem 0;
        max-width: 700px;
        margin-left: auto;
        margin-right: auto;
        line-height: 1.6;
        font-weight: 300;
    }
    
    .section-title {
        font-size: clamp(2rem, 5vw, 3rem);
        font-weight: 800;
        color: #ffffff;
        text-align: center;
        margin: 3rem 0 2rem 0;
        letter-spacing: 2px;
        position: relative;
        text-transform: uppercase;
    }
    
    .section-title::after {
        content: '';
        position: absolute;
        bottom: -10px;
        left: 50%;
        transform: translateX(-50%);
        width: 80px;
        height: 4px;
        background: linear-gradient(90deg, #00d4ff, #8a2be2);
        border-radius: 2px;
    }
    
    .feature-card {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 2rem;
        margin: 1rem;
        backdrop-filter: blur(20px);
        transition: all 0.4s cubic-bezier(0.175, 0.885, 0.32, 1.275);
        position: relative;
        overflow: hidden;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
    }
    
    .feature-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: -100%;
        width: 100%;
        height: 100%;
        background: linear-gradient(90deg, transparent, rgba(255, 255, 255, 0.1), transparent);
        transition: left 0.5s;
    }
    
    .feature-card:hover::before {
        left: 100%;
    }
    
    .feature-card:hover {
        transform: translateY(-6px) scale(1.02);
        box-shadow: 0 20px 40px rgba(0, 0, 0, 0.4);
        border-color: rgba(0, 212, 255, 0.3);
        background: rgba(255, 255, 255, 0.05);
    }
    
    .feature-number {
        font-size: 1.6rem;
        font-weight: 900;
        background: linear-gradient(45deg, #00d4ff, #8a2be2);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 1.2rem;
        display: inline-block;
        padding: 0.4rem 0.8rem;
        border-radius: 12px;
        background: linear-gradient(45deg, rgba(0, 212, 255, 0.1), rgba(138, 43, 226, 0.1));
        border: 1px solid rgba(0, 212, 255, 0.2);
    }
    
    .feature-title {
        font-size: 1.3rem;
        font-weight: 700;
        color: #ffffff;
        margin-bottom: 1.2rem;
        text-transform: uppercase;
        letter-spacing: 0.8px;
        line-height: 1.3;
    }
    
    .feature-desc {
        color: #b0b0b0;
        line-height: 1.6;
        font-size: 1rem;
        font-weight: 400;
    }
    
    .cta-button {
        background: linear-gradient(45deg, #00d4ff, #8a2be2);
        border: none;
        border-radius: 50px;
        color: white;
        padding: 1.2rem 2.5rem;
        font-size: 1.1rem;
        font-weight: 600;
        cursor: pointer;
        transition: all 0.3s cubic-bezier(0.175, 0.885, 0.32, 1.275);
        text-transform: uppercase;
        letter-spacing: 2px;
        position: relative;
        overflow: hidden;
        box-shadow: 0 10px 30px rgba(0, 212, 255, 0.3);
    }
    
    .cta-button::before {
        content: '';
        position: absolute;
        top: 0;
        left: -100%;
        width: 100%;
        height: 100%;
        background: linear-gradient(90deg, transparent, rgba(255, 255, 255, 0.2), transparent);
        transition: left 0.5s;
    }
    
    .cta-button:hover::before {
        left: 100%;
    }
    
    .cta-button:hover {
        transform: translateY(-3px);
        box-shadow: 0 15px 40px rgba(0, 212, 255, 0.4);
        background: linear-gradient(45deg, #8a2be2, #00d4ff);
    }
    
    .cta-button:active {
        transform: translateY(-1px);
    }
    
    .navigation-hint {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 2rem;
        margin: 2.5rem 0;
        text-align: center;
        backdrop-filter: blur(20px);
        box-shadow: 0 15px 35px rgba(0, 0, 0, 0.2);
        position: relative;
        overflow: hidden;
    }
    
    .navigation-hint::before {
        content: '';
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: radial-gradient(circle, rgba(0, 212, 255, 0.05) 0%, transparent 70%);
        animation: rotate 20s linear infinite;
    }
    
    @keyframes rotate {
        from { transform: rotate(0deg); }
        to { transform: rotate(360deg); }
    }
    
    .nav-links {
        display: flex;
        justify-content: center;
        gap: 2rem;
        margin: 1.5rem 0;
        flex-wrap: wrap;
        position: relative;
        z-index: 1;
    }
    
    .nav-link {
        color: #00d4ff;
        text-decoration: none;
        font-weight: 600;
        font-size: 1rem;
        transition: all 0.3s ease;
        padding: 0.7rem 1.3rem;
        border-radius: 20px;
        background: rgba(0, 212, 255, 0.1);
        border: 1px solid rgba(0, 212, 255, 0.2);
        position: relative;
        overflow: hidden;
    }
    
    .nav-link::before {
        content: '';
        position: absolute;
        top: 0;
        left: -100%;
        width: 100%;
        height: 100%;
        background: linear-gradient(90deg, transparent, rgba(0, 212, 255, 0.2), transparent);
        transition: left 0.3s;
    }
    
    .nav-link:hover::before {
        left: 100%;
    }
    
    .nav-link:hover {
        color: #ffffff;
        background: rgba(0, 212, 255, 0.2);
        border-color: rgba(0, 212, 255, 0.4);
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(0, 212, 255, 0.3);
    }
    
    .stats-container {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 1.5rem;
        margin: 3rem auto;
        max-width: 1000px;
        padding: 0 1rem;
    }
    
    .stat-item {
        text-align: center;
        padding: 1.5rem;
        background: rgba(255, 255, 255, 0.03);
        border-radius: 16px;
        border: 1px solid rgba(255, 255, 255, 0.08);
        backdrop-filter: blur(20px);
        transition: all 0.3s ease;
        position: relative;
        overflow: hidden;
    }
    
    .stat-item::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 3px;
        background: linear-gradient(90deg, #00d4ff, #8a2be2);
    }
    
    .stat-item:hover {
        transform: translateY(-4px);
        box-shadow: 0 15px 30px rgba(0, 0, 0, 0.3);
        border-color: rgba(0, 212, 255, 0.3);
    }
    
    .stat-number {
        font-size: 2.8rem;
        font-weight: 900;
        background: linear-gradient(45deg, #00d4ff, #8a2be2);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 1rem;
        text-shadow: 0 0 30px rgba(0, 212, 255, 0.5);
    }
    
    .stat-label {
        color: #b0b0b0;
        font-size: 0.9rem;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        font-weight: 500;
    }
    
    .floating-elements {
        position: absolute;
        top: 0;
        left: 0;
        width: 100%;
        height: 100%;
        pointer-events: none;
        z-index: 0;
        overflow: hidden;
    }
    
    .floating-element {
        position: absolute;
        width: 100px;
        height: 100px;
        background: linear-gradient(45deg, rgba(0, 212, 255, 0.1), rgba(138, 43, 226, 0.1));
        border-radius: 50%;
        animation: float 6s ease-in-out infinite;
    }
    
    .floating-element:nth-child(1) {
        top: 20%;
        left: 10%;
        animation-delay: 0s;
        width: 80px;
        height: 80px;
    }
    
    .floating-element:nth-child(2) {
        top: 60%;
        right: 15%;
        animation-delay: 2s;
        width: 120px;
        height: 120px;
    }
    
    .floating-element:nth-child(3) {
        bottom: 20%;
        left: 20%;
        animation-delay: 4s;
        width: 60px;
        height: 60px;
    }
    
    @keyframes float {
        0%, 100% { transform: translateY(0px) rotate(0deg); }
        50% { transform: translateY(-20px) rotate(180deg); }
    }
    
    @media (max-width: 768px) {
        .hero-title {
            font-size: 2.5rem;
            letter-spacing: 2px;
        }
        
        .nav-links {
            flex-direction: column;
            gap: 1rem;
        }
        
        .feature-card {
            padding: 1.5rem;
            margin: 0.5rem;
        }
        
        .stats-container {
            grid-template-columns: repeat(2, 1fr);
            gap: 1rem;
        }
    }
    </style>
    """
    
    with gr.Blocks(theme=gr.themes.Soft(), css=custom_css) as landing:
        # CSS personalizado
        gr.HTML(custom_css)
        
        # Elementos flotantes de fondo
        gr.HTML("""
        <div class="floating-elements">
            <div class="floating-element"></div>
            <div class="floating-element"></div>
            <div class="floating-element"></div>
        </div>
        """)
        
        # Header principal con estilo hero mejorado
        with gr.Row():
            gr.HTML("""
            <div class="dark-theme content-wrapper" style="width: 100%; padding: 3rem 0;">
                <h1 class="hero-title">LICITAI</h1>
                <p class="hero-subtitle">
                    La agencia de producción de análisis inteligente para documentos de licitación. 
                    Transformamos la revisión manual en análisis automático con IA de última generación.
                </p>
                <div style="text-align: center; margin: 3rem 0;">
                    <button class="cta-button">🚀 Explorar Funcionalidades</button>
                </div>
            </div>
            """)
        
        
        # Grid de funcionalidades con Gradio Rows/Columns (versión original)
        with gr.Row():
            with gr.Column(scale=1):
                gr.HTML("""
                <div class="feature-card">
                    <div class="feature-number">01</div>
                    <div class="feature-title">Procesamiento Automático</div>
                    <div class="feature-desc">
                        Análisis inteligente de pliegos, propuestas y contratos en PDF usando NLP avanzado para extraer información clave automáticamente con precisión del 95%.
                    </div>
                </div>
                """)
            
            with gr.Column(scale=1):
                gr.HTML("""
                <div class="feature-card">
                    <div class="feature-number">02</div>
                    <div class="feature-title">Clasificación Inteligente</div>
                    <div class="feature-desc">
                        Organización automática por secciones: condiciones legales, requisitos técnicos y condiciones económicas con aprendizaje automático continuo.
                    </div>
                </div>
                """)
        
        with gr.Row():
            with gr.Column(scale=1):
                gr.HTML("""
                <div class="feature-card">
                    <div class="feature-number">03</div>
                    <div class="feature-title">Validación Automática</div>
                    <div class="feature-desc">
                        Verificación de RUC, detección de inconsistencias y alertas sobre cláusulas riesgosas para prevenir errores costosos en tiempo real.
                    </div>
                </div>
                """)
            
            with gr.Column(scale=1):
                gr.HTML("""
                <div class="feature-card">
                    <div class="feature-number">04</div>
                    <div class="feature-title">Comparación Inteligente</div>
                    <div class="feature-desc">
                        Análisis comparativo entre múltiples propuestas con evaluación de cumplimiento e identificación automática de diferencias relevantes.
                    </div>
                </div>
                """)
        
        # Sección de beneficios mejorada
        gr.HTML("""
        <div class="dark-theme content-wrapper" style="padding: 2rem 0;">
            <h2 class="section-title">Beneficios Clave</h2>
        </div>
        """)
        
        with gr.Row():
            with gr.Column(scale=1):
                gr.HTML("""
                <div class="feature-card">
                    <div class="feature-title">⏳ Ahorro de Tiempo</div>
                    <div class="feature-desc">
                        Reducción de semanas de revisión manual a minutos de análisis automático, con escalabilidad para múltiples proyectos simultáneos y procesamiento en paralelo.
                    </div>
                </div>
                """)
            
            with gr.Column(scale=1):
                gr.HTML("""
                <div class="feature-card">
                    <div class="feature-title">💰 Reducción de Costos</div>
                    <div class="feature-desc">
                        Prevención de errores que generan sobrecostos, negociación informada de contratos y gestión proactiva de riesgos financieros con alertas tempranas.
                    </div>
                </div>
                """)
            
            with gr.Column(scale=1):
                gr.HTML("""
                <div class="feature-card">
                    <div class="feature-title">🛡️ Gestión de Riesgos</div>
                    <div class="feature-desc">
                        Detección temprana de cláusulas problemáticas, validación automática de cumplimiento y trazabilidad completa de decisiones con auditoría automática.
                    </div>
                </div>
                """)
        
        # Sección de casos de uso mejorada
        gr.HTML("""
        <div class="dark-theme content-wrapper" style="padding: 2rem 0;">
            <h2 class="section-title">Casos de Uso</h2>
        </div>
        """)
        
        with gr.Row():
            with gr.Column(scale=1):
                gr.HTML("""
                <div class="feature-card">
                    <div class="feature-title">🏛️ Sector Público</div>
                    <div class="feature-desc">
                        Licitaciones gubernamentales, contratación de servicios y adquisición de bienes con análisis automatizado, cumplimiento normativo y auditoría transparente.
                    </div>
                </div>
                """)
            
            with gr.Column(scale=1):
                gr.HTML("""
                <div class="feature-card">
                    <div class="feature-title">🏭 Sector Privado</div>
                    <div class="feature-desc">
                        Proveedores, contratistas, departamentos legales y equipos de compras que requieren análisis eficiente, preciso y escalable de documentos complejos.
                    </div>
                </div>
                """)
            
            with gr.Column(scale=1):
                gr.HTML("""
                <div class="feature-card">
                    <div class="feature-title">⚖️ Consultores</div>
                    <div class="feature-desc">
                        Asesoría legal, auditoría de contratos y revisión de propuestas con herramientas de IA para mayor precisión, eficiencia y análisis profundo.
                    </div>
                </div>
                """)
        
        # Sección de navegación mejorada
        gr.HTML("""
        <div class="dark-theme content-wrapper" style="padding: 2rem 0;">
            <div class="navigation-hint">
                <h3 style="color: #ffffff; margin-bottom: 1.5rem; font-size: 1.8rem; font-weight: 700;">🧭 ¿Cómo Empezar?</h3>
                <p style="color: #b0b0b0; margin-bottom: 2rem; font-size: 1.1rem; line-height: 1.6;">
                    Navega por las diferentes secciones para explorar todas las funcionalidades de LicitAI y transformar tu proceso de análisis
                </p>
                <div class="nav-links">
                    <a href="/biblioteca" class="nav-link">📚 Biblioteca</a>
                    <a href="/analysis" class="nav-link">📊 Análisis</a>
                    <a href="/comparison" class="nav-link">🔄 Comparación</a>
                    <a href="/alignment" class="nav-link">⚖️ Alineación</a>
                    <a href="/metrics" class="nav-link">📈 Métricas</a>
                </div>
            </div>
        </div>
        """)
        
        # Call to action final mejorado
        gr.HTML("""
        <div class="dark-theme content-wrapper" style="padding: 3rem 0; text-align: center;">
            <h2 style="color: #ffffff; margin-bottom: 1.5rem; font-size: 2.5rem; font-weight: 800;">🚀 ¡Comienza Ahora!</h2>
            <p style="color: #b0b0b0; margin-bottom: 3rem; max-width: 700px; margin-left: auto; margin-right: auto; font-size: 1.2rem; line-height: 1.6;">
                Transforma tu proceso de análisis de documentos con la potencia de la inteligencia artificial y únete a la revolución digital
            </p>
            <p style="color: #666; margin-top: 3rem; font-size: 1rem; font-weight: 300;">
                Desarrollado con ❤️ para el HackIAthon - Transformando la gestión documental con Inteligencia Artificial
            </p>
        </div>
        """)
    
    return landing

# Crear la instancia de la página
demo = create_landing_page()

# Función para renderizar la página
def render():
    return demo