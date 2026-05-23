@echo off
cd /d "%~dp0"
call .venv\Scripts\activate
pip install streamlit -q
streamlit run app.py
