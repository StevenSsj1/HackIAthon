# HackIAthon

Este proyecto contiene el código y los tests para el hackathon **HackIAthon**.

## 📦 Requisitos previos
Asegúrate de tener instalado en tu sistema:
- [Python 3.13+](https://www.python.org/downloads/)
- `pip` (incluido con Python)
- `git` (opcional, si vas a clonar el repositorio)

---

## 🚀 Instalación y ejecución de tests

1. **Clonar el repositorio** (opcional, si aún no lo tienes)
   ```bash
   git clone https://github.com/usuario/HackIAthon.git
   cd HackIAthon
    ```

2. **Crear un entorno virtual**

   ```bash
   python -m venv test
   ```

3. **Activar el entorno virtual**

   * En **Windows**:

     ```bash
     .\test\Scripts\activate
     ```
   * En **macOS / Linux**:

     ```bash
     source test/bin/activate
     ```

4. **Instalar dependencias**

   ```bash
   pip install -r requirements.txt
   pip install -U pytest hypothesis matplotlib
   ```

5. **Ejecutar los tests**

   ```bash
   pytest -q
   ```

---

## 🧪 Notas

* El archivo `requirements.txt` debe estar en la raíz del proyecto.
* `pytest` ejecutará automáticamente todos los archivos que sigan el patrón `test_*.py` o `*_test.py` dentro del proyecto.
* El flag `-q` ejecuta en modo **quiet** para mostrar solo lo esencial.