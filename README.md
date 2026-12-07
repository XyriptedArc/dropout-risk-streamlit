# Student Dropout Risk — Streamlit Web App

Streamlit web interface connecting the **NLP Group 2 — Dropout Risk** Colab pipeline (XGBoost + SHAP + Zero-Shot LLM + Guardrailed FAISS RAG via Kenari.id).

## Project Structure

- `app.py` — Streamlit web UI (4 tabs: Single Student Predictor, Guardrailed RAG Chat, 2×2 Benchmark & SHAP, Dataset Explorer)
- `pipeline.py` — Refactored ML, FAISS, and Kenari.id RAG backend extracted from the Colab script
- `requirements.txt` — Python dependencies

## Quick Start

1. **Install dependencies** (recommended inside a virtual environment):
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Add the dataset**:
   - Place `student_dropout_risk_2026.csv` in this folder for automatic loading, **or** upload it directly from the Streamlit sidebar.

3. **Provide your Kenari.id API key** (optional if you only want XGBoost + SHAP):
   - Either enter `kn-...` in the Streamlit sidebar, or set an environment variable before launching:
     ```powershell
     $env:KENARI_API_KEY="kn-your-key-here"
     ```
   - Or create `.streamlit/secrets.toml`:
     ```toml
     KENARI_API_KEY = "kn-your-key-here"
     ```

4. **Launch the Streamlit app**:
   ```bash
   streamlit run app.py
   ```
