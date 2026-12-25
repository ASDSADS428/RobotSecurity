@echo off
cd /d "%~dp0"
if not exist ".venv-ui\Scripts\python.exe" (
  uv venv .venv-ui --python 3.12 || exit /b 1
)
uv pip install --python .venv-ui\Scripts\python.exe -r requirements.txt || exit /b 1
".venv-ui\Scripts\python.exe" -m streamlit run app.py --server.port 8501
