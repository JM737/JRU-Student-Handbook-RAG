# JRU Student Handbook Assistant

A Streamlit RAG demo that searches JRU student handbooks and guides, then uses Groq (`openai/gpt-oss-20b`) to answer questions based on retrieved passages. It uses the existing documents; no model training is required.

## Run locally

1. Install Python 3.10 or newer.
2. Create and activate a virtual environment.
3. Install dependencies: `pip install -r requirements.txt`
4. Copy `.env.example` to `.env` and set `GROQ_API_KEY` in `.env`.
5. Start the app: `streamlit run app.py`

The first launch downloads the sentence-transformer embedding model and indexes the PDFs. Keep `.env` private; it is ignored by Git.

## Deploy for free with Streamlit Community Cloud

1. Push `app.py`, `requirements.txt`, `documents/`, `.gitignore`, and `.env.example` to a GitHub repository. Never commit `.env`.
2. Create a Streamlit Community Cloud app and select this repository, branch, and `app.py` as the entry point.
3. In the app's settings, add a secret named `GROQ_API_KEY` with your Groq key.
4. Deploy. The first startup may take several minutes while dependencies install and documents are indexed.

Free hosting and API usage are subject to the providers' current limits. The app indexes the included files at startup; no persistent vector database is required.
