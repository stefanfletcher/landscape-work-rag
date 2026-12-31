# Landscape work finder

Created by Stefan Fletcher.

A chat that shows past landscaping work like yours: patios, drives, fencing, walls, lawns,
planting, tree work and more. Upload a photo or ask a question to see similar jobs, before and
after photos and what they cost.

It is a local project for trying out retrieval augmented generation with Gemini Embedding 2
and Pinecone.

## Run it

Put your own `GEMINI_API_KEY` and `PINECONE_API_KEY` in a file named `.env`, then:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```
