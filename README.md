# Landscape work finder

Created by Stefan Fletcher.

A chat that shows past landscaping work like yours: patios, drives, fencing, walls, lawns,
planting, tree work and more. Upload a photo or ask a question to see similar jobs, before and
after photos and what they cost.

It is a local project for trying out retrieval augmented generation with Gemini Embedding 2
and Pinecone.

## Sample data

The 50 jobs are made up for testing: before and after pictures in `tree-images`, videos for the
first ten, and their details in `tree-images/job-details.csv`. The pictures in
`tree-images/test-before` are kept out of the catalogue, to try the search with.

## Online

It runs on Render's free plan. Put `GEMINI_API_KEY` and `PINECONE_API_KEY` in the service's
environment settings. Adding jobs is turned off online unless you also set `APP_PASSWORD`. Files
added online are lost when the server restarts, so add jobs on your own computer and push them.

## Run it

Put your own `GEMINI_API_KEY` and `PINECONE_API_KEY` in a file named `.env`, then:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```
