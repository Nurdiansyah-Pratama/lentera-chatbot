"""Entrypoint standar untuk deployment Lentera di Streamlit Community Cloud / Docker."""
from pathlib import Path
import runpy

APP_PATH = Path(__file__).resolve().parent / "Chatbot Ketenagakerjaan.py"
runpy.run_path(str(APP_PATH), run_name="__main__")
