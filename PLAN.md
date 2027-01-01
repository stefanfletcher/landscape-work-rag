# Past work finder: plan and state

## Goal

Someone uploads a photo of their garden or outdoor space (patios, drives, fencing, lawns, planting, tree work and so on) and sees the most similar past jobs: before and after photos, what each job was listed at, and a short written comparison. It is also a test of retrieval augmented generation. No paid credit.

## How it works

```
Add a job:  before photo, after photo, price, details -> Gemini Embedding 2 -> Pinecone
Ask:        new photo -> Gemini Embedding 2 -> closest "before" photos in Pinecone
            -> their price and after photo -> Gemini Flash-Lite writes the comparison
```

A question without a photo is matched against the job details and the insides of each job's files. It is an open chat: up to three photos a message, and a follow-up question keeps the last photo and its jobs in view. Files are added only with a job, under "Other files for this job".

## Extra files on a job

| Type | Searched as |
|---|---|
| .txt, .md, .csv, .docx | Pieces of about 500 words. Pictures inside a Word file are not read |
| .pdf | One piece per page |
| .png, .jpg, .bmp, .webp | One piece per picture |
| .mp4, .mov | Whole, up to 120 seconds and 70 MB. Sound is ignored; longer ones are kept but not searched |

They are stored in Pinecone `jobs-files`, and the files themselves in `media/jobs/`. They never change a photo's match score. Excel (.xlsx), old Word (.doc) and HEIC files are not accepted. 

## What is stored

| Where | What |
|---|---|
| Pinecone `jobs-before` | Vector of the before photo, with the price and all job details |
| Pinecone `jobs-after` | Vector of the after photo, with the same details. Stored, not used for matching yet |
| Pinecone `jobs-details` | Vector of the written details, with the same details |
| `media/jobs/` | The two photos and a copy of the details. Pinecone does not hold picture files |

The match score compares the pictures only. Price and details do not change it. The page shows it as a percentage (rounded down). It says how alike two photos are, not how likely the match is right. A job under 50% is not shown.

## The job form

| Needed | Optional |
|---|---|
| Before photo, after photo, job name, type of work, what was done, price, quoted or charged | Plants or materials, size, access, people on site, days taken, VAT, date, area, notes |

Photos can be JPG, PNG, WebP or BMP. They are turned upright, shrunk to 2048 pixels at most and saved without the phone's location data.

## Pages

| Address | Page |
|---|---|
| `/` | Home page, with a "Get a Free Estimate" button. Works without Gemini or Pinecone |
| `/estimate` | The chat |
| `/add-a-past-job` | The job form, behind `may_add_jobs` |

The business name (TreeMate) is a constant at the top of `app.py`. The site shows no contact details. The home page photos were supplied by Stefan and are in `static/`; check the rights to them before the site is used for real.

## Page styling

Light theme with teal and green: colours in `.streamlit/config.toml`, layout in `style.css`, which targets the keyed containers and `tm-` classes in `app.py`. The home page photos are plain `img` tags so they can carry descriptions, which needs `enableStaticServing`. Fonts are ones Streamlit ships with. Two Streamlit traps: it pulls the next line up under text, so lines can overlap in a tight container, and it sets an image caption's width on the element, so only `!important` changes it.

## Choices

| Part | Choice |
|---|---|
| Embeddings | `gemini-embedding-2`, 1536 numbers, cosine |
| Database | Pinecone Starter, Documents API |
| Written comparison | `gemini-3.5-flash-lite`, free tier |
| Jobs used for a photo | The closest, plus any doing the same work within 0.01 of it, three at most |
| Jobs used for a typed question | The closest, plus any within 0.15 of it, three at most |

## Commands

Run these from this folder.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## State (31 December 2026)

50 made-up tree jobs are loaded through the job form, the first ten with a video. Matching on the `test-before` pictures has not been measured; one try (`image 1.jpg`, meant for crown thinning) matched an uplighting job at 82%. No real jobs are saved.

## Scope

A local, theoretical project that no customers use, run on the free tiers.

## Expected cost

For an uploaded photo, the page shows the price, or price range, of the closest job and any that did the same work and score within 0.01 of it. The code works it out, not Gemini. A customer's photo is used for the search and is not added to the catalogue.

## Not built

| Item | Note |
|---|---|
| Editing or removing a job | Ask for it to be removed for now |
| A picture of the customer's own garden after the work | The page shows past after photos as examples |
| iPhone HEIC photos | Export them as JPG |



## Sources (checked 31 December 2026)

| Fact | Primary source | Backup source |
|---|---|---|
| Embedding model limits | [Gemini embeddings](https://aistudio.google.com/docs/embeddings) | [Google Cloud model page](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/gemini/embedding-2) |
| Comparison model is free on the free tier | [Gemini pricing](https://aistudio.google.com/docs/pricing) | [Model page](https://aistudio.google.com/docs/models/gemini-3.5-flash-lite) |
| Pinecone free plan | [Pinecone pricing](https://www.pinecone.io/pricing/) | [Pinecone limits](https://docs.pinecone.io/reference/api/database-limits/object-limits) |
| Paid tier for UK users, and UK data terms | [Gemini API terms](https://aistudio.google.com/docs/terms) | None found |
