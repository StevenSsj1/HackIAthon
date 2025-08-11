import gradio as gr
import fitz  # PyMuPDF para procesar PDFs
from sentence_transformers import SentenceTransformer
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from PIL import Image
import io
import base64
import os

class PDFChatBot:
    def __init__(self):
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.pdf_content = []
        self.embeddings = None
        self.current_pdf = None
        self.pdf_document = None
        self.total_pages = 0
        self.page_thumbnails = []
        self.current_relevant_texts = {}  # Para guardar textos relevantes por página
    
    def load_pdf(self, pdf_file):
        """Carga y procesa el PDF"""
        if pdf_file is None:
            return "Por favor, sube un archivo PDF primero.", None, [], "", ""
        
        try:
            # Abrir el PDF
            self.pdf_document = fitz.open(pdf_file.name)
            self.current_pdf = pdf_file.name
            self.total_pages = len(self.pdf_document)
            self.pdf_content = []
            
            # Generar thumbnails para todas las páginas
            self.generate_thumbnails()
            
            # Extraer texto por página
            for page_num in range(len(self.pdf_document)):
                page = self.pdf_document[page_num]
                text = page.get_text()
                
                # Dividir en párrafos/secciones
                paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
                
                for i, paragraph in enumerate(paragraphs):
                    if len(paragraph) > 50:  # Filtrar párrafos muy cortos
                        self.pdf_content.append({
                            'text': paragraph,
                            'page': page_num + 1,
                            'section': i + 1
                        })
            
            # Crear embeddings para búsqueda semántica
            texts = [content['text'] for content in self.pdf_content]
            self.embeddings = self.model.encode(texts)
            
            # Mostrar la primera página
            first_page_image = self.get_page_image(1)
            
            # Generar galería de thumbnails
            thumbnail_gallery = self.create_thumbnail_gallery()
            
            return (f"✅ PDF cargado exitosamente!\n📄 {len(self.pdf_document)} páginas\n📝 {len(self.pdf_content)} secciones de texto encontradas", 
                    first_page_image, [], f"📄 Página 1/{self.total_pages} | PDF cargado", thumbnail_gallery)
            
        except Exception as e:
            return f"❌ Error al cargar el PDF: {str(e)}", None, [], "", ""
    
    def generate_thumbnails(self):
        """Genera thumbnails para todas las páginas"""
        self.page_thumbnails = []
        
        for page_num in range(self.total_pages):
            try:
                page = self.pdf_document[page_num]
                # Thumbnail más pequeño para la galería
                mat = fitz.Matrix(0.5, 0.5)  # Factor de zoom menor para thumbnails
                pix = page.get_pixmap(matrix=mat)
                img_data = pix.tobytes("png")
                img = Image.open(io.BytesIO(img_data))
                self.page_thumbnails.append(img)
            except Exception as e:
                print(f"Error generando thumbnail página {page_num + 1}: {e}")
                self.page_thumbnails.append(None)
    
    def create_thumbnail_gallery(self):
        """Crea la galería HTML de thumbnails"""
        if not self.page_thumbnails:
            return "<p>No hay páginas para mostrar</p>"
        
        html_content = """
        <div style="max-height: 500px; overflow-y: auto; padding: 10px;">
            <h3>📋 Navegador de Páginas</h3>
            <div style="display: grid; grid-template-columns: repeat(auto-fill, minmax(120px, 1fr)); gap: 10px;">
        """
        
        for i, thumbnail in enumerate(self.page_thumbnails):
            if thumbnail:
                # Convertir imagen a base64 para mostrar en HTML
                buffered = io.BytesIO()
                thumbnail.save(buffered, format="PNG")
                img_str = base64.b64encode(buffered.getvalue()).decode()
                
                html_content += f"""
                <div style="text-align: center; border: 2px solid #e0e0e0; border-radius: 8px; padding: 5px; 
                           cursor: pointer; transition: all 0.3s; background: white;"
                     onmouseover="this.style.borderColor='#4CAF50'; this.style.transform='scale(1.05)'"
                     onmouseout="this.style.borderColor='#e0e0e0'; this.style.transform='scale(1)'"
                     onclick="navigator.clipboard.writeText('{i+1}').then(() => alert('Página {i+1} copiada. Pégala en el campo \\'Ir a página\\' y presiona el botón Ir'))">
                    <img src="data:image/png;base64,{img_str}" 
                         style="width: 100%; height: auto; border-radius: 4px;" />
                    <div style="font-weight: bold; margin-top: 5px; color: #333;">
                        Página {i+1}
                    </div>
                </div>
                """
            else:
                html_content += f"""
                <div style="text-align: center; border: 2px solid #e0e0e0; border-radius: 8px; padding: 20px; 
                           background: #f5f5f5; color: #888;">
                    <div>Página {i+1}</div>
                    <div style="font-size: 12px;">Error al cargar</div>
                </div>
                """
        
        html_content += """
            </div>
            <p style="color: #666; font-size: 12px; margin-top: 10px;">
                💡 <strong>Tip:</strong> Haz click en cualquier página para copiar su número, 
                luego pégalo en el campo "Ir a página" y presiona "Ir".
            </p>
        </div>
        """
        
        return html_content
    
    def get_page_image(self, page_num, highlight_texts=None):
        """Convierte una página del PDF en imagen con resaltados opcionales"""
        if not self.pdf_document or page_num < 1 or page_num > self.total_pages:
            return None
        
        try:
            page = self.pdf_document[page_num - 1]
            
            # Renderizar página como imagen (300 DPI para buena calidad)
            mat = fitz.Matrix(2.0, 2.0)  # Factor de zoom para mejor resolución
            pix = page.get_pixmap(matrix=mat)
            
            # Si hay textos para resaltar
            if highlight_texts:
                # Crear un nuevo documento temporal para los resaltados
                temp_doc = fitz.open()
                temp_page = temp_doc.new_page(width=page.rect.width, height=page.rect.height)
                
                # Copiar el contenido de la página original
                temp_page.show_pdf_page(temp_page.rect, self.pdf_document, page_num - 1)
                
                # Buscar y resaltar cada texto
                for text_to_highlight in highlight_texts:
                    if len(text_to_highlight.strip()) > 10:  # Solo resaltar textos significativos
                        # Buscar el texto en la página
                        text_instances = temp_page.search_for(text_to_highlight[:100])  # Primeras 100 chars
                        
                        # Resaltar cada instancia encontrada
                        for inst in text_instances:
                            # Crear anotación de resaltado
                            highlight = temp_page.add_highlight_annot(inst)
                            highlight.set_colors(stroke=[1, 1, 0])  # Color amarillo
                            highlight.update()
                
                # Renderizar la página con resaltados
                pix = temp_page.get_pixmap(matrix=mat)
                temp_doc.close()
            
            img_data = pix.tobytes("png")
            img = Image.open(io.BytesIO(img_data))
            return img
            
        except Exception as e:
            print(f"Error al convertir página {page_num} con resaltados: {e}")
            # Fallback: retornar página sin resaltados
            return self.get_page_image_simple(page_num)
    
    def get_page_image_simple(self, page_num):
        """Versión simple sin resaltados para fallback"""
        try:
            page = self.pdf_document[page_num - 1]
            mat = fitz.Matrix(2.0, 2.0)
            pix = page.get_pixmap(matrix=mat)
            img_data = pix.tobytes("png")
            img = Image.open(io.BytesIO(img_data))
            return img
        except Exception as e:
            print(f"Error al convertir página {page_num}: {e}")
            return None
    
    def search_and_respond(self, question, chat_history):
        """Busca en el PDF y responde con navegación automática"""
        if not self.pdf_content:
            return chat_history + [["Por favor, carga un PDF primero.", None]], None, "No hay PDF cargado", []
        
        try:
            # Codificar la pregunta
            question_embedding = self.model.encode([question])
            
            # Calcular similitudes
            similarities = cosine_similarity(question_embedding, self.embeddings)[0]
            
            # Obtener los 3 resultados más relevantes
            top_indices = np.argsort(similarities)[-3:][::-1]
            
            # Construir respuesta con información de páginas
            response_parts = []
            response_parts.append(f"🔍 **Encontré información sobre:** '{question}'\n")
            
            relevant_pages = []
            relevant_texts = []  # Para los resaltados
            
            for i, idx in enumerate(top_indices):
                if similarities[idx] > 0.2:  # Umbral de relevancia
                    content = self.pdf_content[idx]
                    page_num = content['page']
                    relevant_pages.append(page_num)
                    relevant_texts.append(content['text'])  # Guardar texto para resaltar
                    
                    similarity_score = similarities[idx] * 100
                    text_preview = content['text'][:150] + "..." if len(content['text']) > 150 else content['text']
                    
                    response_parts.append(f"\n📍 **Página {page_num}** (Relevancia: {similarity_score:.1f}%)")
                    response_parts.append(f"💬 {text_preview}")
                    response_parts.append(f"🎨 *Esta sección aparecerá resaltada en amarillo*\n")
            
            if not any(similarities > 0.2):
                response_parts = ["❌ No encontré información relevante para tu pregunta. Intenta reformularla o usar términos más específicos."]
                return chat_history + [[question, "\n".join(response_parts)]], None, "Sin resultados", []
            
            # Obtener la página más relevante con resaltados
            best_page = relevant_pages[0] if relevant_pages else 1
            
            # Obtener solo los textos de la página más relevante para resaltar
            texts_to_highlight = [text for i, text in enumerate(relevant_texts) 
                                if relevant_pages[i] == best_page]
            
            best_page_image = self.get_page_image(best_page, texts_to_highlight)
            
            response_parts.append(f"\n🎯 **Navegando automáticamente a la página {best_page}**")
            response_parts.append(f"✨ **Las secciones relevantes están resaltadas en amarillo**")
            response_parts.append(f"👇 **Usa la sección 'Navegación Rápida' para ir a otras páginas relevantes**")
            
            response = "\n".join(response_parts)
            navigation_info = f"📄 Página {best_page}/{self.total_pages} | Páginas relevantes: {', '.join(map(str, relevant_pages[:3]))}"
            
            # Guardar los textos relevantes para uso posterior
            self.current_relevant_texts = {page: [] for page in relevant_pages}
            for i, page in enumerate(relevant_pages):
                self.current_relevant_texts[page].append(relevant_texts[i])
            
            return chat_history + [[question, response]], best_page_image, navigation_info, relevant_pages[:3]
            
        except Exception as e:
            error_msg = f"❌ Error al procesar la pregunta: {str(e)}"
            return chat_history + [[question, error_msg]], None, "Error en búsqueda", []
    
    def navigate_to_page(self, page_num):
        """Navega manualmente a una página específica"""
        if not self.pdf_document:
            return None, "No hay PDF cargado"
        
        if page_num < 1:
            page_num = 1
        elif page_num > self.total_pages:
            page_num = self.total_pages
            
        page_image = self.get_page_image(page_num)
        navigation_info = f"📄 Página {page_num}/{self.total_pages} | Navegación manual"
        
        return page_image, navigation_info

# Inicializar el chatbot
chatbot = PDFChatBot()

# Función para cargar PDF
def load_pdf_file(pdf_file):
    message, first_page, history, nav_info, thumbnail_gallery = chatbot.load_pdf(pdf_file)
    return message, first_page, history, nav_info, thumbnail_gallery, gr.update(visible=False, choices=[]), gr.update(visible=False)

# Función para el chat
def respond(message, chat_history):
    if not message.strip():
        return "", chat_history, None, "Escribe una pregunta", gr.update(visible=False, choices=[]), gr.update(visible=False)
    
    updated_history, page_image, nav_info, relevant_pages = chatbot.search_and_respond(message, chat_history)
    
    # Mostrar botones de navegación si hay páginas relevantes
    if len(relevant_pages) > 0:
        nav_buttons_update = gr.update(visible=True, choices=[f"📄 Página {p}" for p in relevant_pages], value=None)
        nav_btn_update = gr.update(visible=False)  # Inicialmente oculto hasta que seleccionen
    else:
        nav_buttons_update = gr.update(visible=False, choices=[], value=None)
        nav_btn_update = gr.update(visible=False)
    
    return "", updated_history, page_image, nav_info, nav_buttons_update, nav_btn_update

# Función para navegación desde botones de respuesta
def navigate_from_button(button_choice):
    if not button_choice:
        return None, "Selecciona una página", gr.update(visible=False)
    
    # Extraer número de página del texto del botón
    try:
        page_num = int(button_choice.split("Página ")[1])
        
        # Obtener textos relevantes para esta página específica
        texts_to_highlight = chatbot.current_relevant_texts.get(page_num, [])
        
        # Navegar con resaltados
        page_image = chatbot.get_page_image(page_num, texts_to_highlight)
        nav_info = f"📄 Página {page_num}/{chatbot.total_pages} | Con resaltados de información relevante"
        
        return page_image, nav_info, gr.update(visible=False)
    except:
        return None, "Error al navegar", gr.update(visible=False)

# Función para navegación manual
def go_to_page(page_input):
    if page_input is None or page_input < 1:
        return None, "Introduce un número de página válido"
    
    page_image, nav_info = chatbot.navigate_to_page(int(page_input))
    return page_image, nav_info

# Función para navegar con botones
def next_page(current_info):
    if not chatbot.pdf_document:
        return None, "No hay PDF cargado"
    
    try:
        current_page = int(current_info.split("Página ")[1].split("/")[0])
        next_page_num = min(current_page + 1, chatbot.total_pages)
        return go_to_page(next_page_num)
    except:
        return go_to_page(1)

def prev_page(current_info):
    if not chatbot.pdf_document:
        return None, "No hay PDF cargado"
    
    try:
        current_page = int(current_info.split("Página ")[1].split("/")[0])
        prev_page_num = max(current_page - 1, 1)
        return go_to_page(prev_page_num)
    except:
        return go_to_page(1)

# Función para mostrar/ocultar botón de navegación
def toggle_nav_button(choice):
    return gr.update(visible=bool(choice))

# Crear la interfaz
with gr.Blocks(title="🤖 PDF Chat Navigator", theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
    # 🤖 PDF Chat Navigator
    
    **¡Haz preguntas y navega automáticamente al PDF con resaltados!**
    - 📤 Sube tu PDF
    - 💬 Haz preguntas sobre el contenido  
    - 🎯 El sistema te llevará automáticamente a la página relevante
    - ✨ Las secciones relevantes aparecen resaltadas en amarillo
    - 👁️ Visualiza exactamente dónde está la información
    """)
    
    with gr.Row():
        with gr.Column(scale=2):
            # Carga de PDF
            pdf_upload = gr.File(
                label="📁 Subir PDF",
                file_types=[".pdf"],
                type="filepath"
            )
            
            load_status = gr.Textbox(
                label="📊 Estado",
                value="Esperando archivo PDF...",
                interactive=False,
                lines=3
            )
            
            # Chat
            gr.Markdown("### 💬 Haz tu pregunta")
            with gr.Row():
                msg_input = gr.Textbox(
                    placeholder="Ejemplo: '¿Cuál es la conclusión principal?' o '¿Qué dice sobre metodología?'",
                    label="Pregunta",
                    lines=2,
                    scale=4
                )
                submit_btn = gr.Button("🔍 Buscar", variant="primary", scale=1)
            
            # Historial del chat
            chatbot_display = gr.Chatbot(
                label="💬 Conversación",
                height=300,
                show_label=True
            )
            
            # Botones de navegación rápida desde respuestas
            with gr.Group():
                gr.Markdown("### 🚀 Navegación Rápida")
                nav_buttons = gr.Radio(
                    label="Páginas encontradas - Selecciona una:",
                    choices=[],
                    visible=False,
                    interactive=True,
                    value=None
                )
                
                nav_btn = gr.Button("🎯 Ir a Página Seleccionada", variant="primary", visible=False, size="lg")
            
            clear_btn = gr.Button("🗑️ Limpiar Chat", variant="secondary")
        
        with gr.Column(scale=3):
            # Información de navegación
            nav_info = gr.Textbox(
                label="🧭 Navegación",
                value="",
                interactive=False
            )
            
            # Controles de navegación
            with gr.Row():
                prev_btn = gr.Button("◀️ Anterior", variant="secondary")
                
                page_input = gr.Number(
                    label="Ir a página",
                    minimum=1,
                    precision=0,
                    value=1,
                    scale=2
                )
                go_btn = gr.Button("🎯 Ir", variant="secondary")
                
                next_btn = gr.Button("▶️ Siguiente", variant="secondary")
            
            # Visor de páginas PDF
            pdf_image = gr.Image(
                label="📄 Página del PDF (con resaltados amarillos)",
                height=600,
                show_label=True,
                interactive=False
            )
            
            # Galería de thumbnails navegable
            thumbnail_gallery = gr.HTML(
                label="📋 Navegador de Páginas",
                value="<p>Sube un PDF para ver la galería de páginas</p>"
            )
    
    # Ejemplos de preguntas
    gr.Markdown("""
    ### 💡 Ejemplos de preguntas que puedes hacer:
    - *"¿De qué trata este documento?"*
    - *"¿Cuáles son las conclusiones principales?"*  
    - *"Explícame la metodología"*
    - *"¿Hay datos estadísticos importantes?"*
    - *"¿Qué recomendaciones se mencionan?"*
    """)
    
    # Event handlers
    pdf_upload.upload(
        load_pdf_file,
        inputs=[pdf_upload],
        outputs=[load_status, pdf_image, chatbot_display, nav_info, thumbnail_gallery, nav_buttons, nav_btn]
    )
    
    submit_btn.click(
        respond,
        inputs=[msg_input, chatbot_display],
        outputs=[msg_input, chatbot_display, pdf_image, nav_info, nav_buttons, nav_btn]
    )
    
    msg_input.submit(
        respond,
        inputs=[msg_input, chatbot_display],
        outputs=[msg_input, chatbot_display, pdf_image, nav_info, nav_buttons, nav_btn]
    )
    
    # Navegación desde botones de respuesta
    nav_btn.click(
        navigate_from_button,
        inputs=[nav_buttons],
        outputs=[pdf_image, nav_info, nav_btn]
    )
    
    # Mostrar/ocultar botón de navegación basado en selección
    nav_buttons.change(
        toggle_nav_button,
        inputs=[nav_buttons],
        outputs=[nav_btn]
    )
    
    # Navegación manual
    go_btn.click(
        go_to_page,
        inputs=[page_input],
        outputs=[pdf_image, nav_info]
    )
    
    next_btn.click(
        next_page,
        inputs=[nav_info],
        outputs=[pdf_image, nav_info]
    )
    
    prev_btn.click(
        prev_page,
        inputs=[nav_info],
        outputs=[pdf_image, nav_info]
    )
    
    clear_btn.click(
        lambda: ([], gr.update(visible=False, choices=[], value=None), gr.update(visible=False)),
        outputs=[chatbot_display, nav_buttons, nav_btn]
    )

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=True
    )