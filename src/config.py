import os
from dotenv import load_dotenv

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENV_PATH = os.path.join(BASE_DIR, ".env")
load_dotenv(dotenv_path=ENV_PATH, override=True)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
DEBUG = os.getenv("DEBUG", "false").lower() == "true"

# DATA_DIR = os.path.join(BASE_DIR, "data")
# UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
