# Farmer Assistant System

Ask a question about Indian farming schemes or crop practices in plain language, and get an answer drawn from the source documents.

The assistant searches a set of agriculture PDFs for the passages closest to your question, then passes them to an LLM with instructions to answer only from that text. The passages come back with the answer, so you can check it.

<!-- Add a screenshot: save it as docs/screenshot.png, then uncomment the next line. -->
<!-- ![Chat screen showing a question and its answer](docs/screenshot.png) -->

## How it works

```mermaid
flowchart LR
    A[PDF documents] --> B[Extract text]
    B --> C[Split into chunks]
    C --> D[(FAISS index)]
    Q[Question] --> E[Embed question]
    E --> D
    D --> F[Top 3 passages]
    F --> G[Llama 3.1 on Groq]
    G --> H[Answer and sources]
```

- **Embeddings:** `all-MiniLM-L6-v2` from Sentence Transformers (384 dimensions)
- **Search:** FAISS over 704 chunks of about 500 characters each
- **Answers:** `llama-3.1-8b-instant` through the Groq API
- **Backend:** Flask, with SQLite for accounts and question history
- **Frontend:** one HTML page with chat, a scheme directory and FAQs

Without a Groq key the app still runs, and returns the matching passages instead of a written answer.

## Setup

You need **Python 3.10 or 3.11**. The pinned NumPy version doesn't support 3.12 or later.

```bash
git clone https://github.com/Anjlovrgse/farmer-assistant-system.git
cd farmer-assistant-system/module1_scheme_advisor

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirement.txt "huggingface_hub<0.26" "httpx<0.28" "transformers<4.42" "torch<2.6"
```

The extra version limits matter: newer releases of those packages break the pinned `sentence-transformers` and `groq` versions.

To get written answers, create a file named `.env` in `module1_scheme_advisor` with a [Groq API key](https://console.groq.com/keys):

```
GROQ_API_KEY=your_key_here
```

Never commit this file.

## Run

```bash
python api/app.py
```

The first start downloads the embedding model (about 90 MB). When the server is running on `http://127.0.0.1:5000`, open `frontend/index.html` in your browser and create an account.

You can also call the API directly:

```bash
curl -X POST http://127.0.0.1:5000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How do I apply for a Kisan Credit Card?"}'
```

## API

| Method | Endpoint | Purpose |
| :-- | :-- | :-- |
| POST | `/ask` | Answer a question, with its source passages |
| POST | `/search` | Return matching passages without the LLM |
| POST | `/register` | Create an account |
| POST | `/login` | Check a username and password |
| GET | `/history` | List recent questions |
| GET | `/stats` | Show index details |
| GET | `/health` | Check that each component loaded |

## Use your own documents

1. Put the PDFs in `data/schemes/`.
2. Add their file names to `target_pdfs` in `scripts/extract_text.py`.
3. Rebuild the index from inside the `scripts` folder:

```bash
cd scripts
python extract_text.py
python build_vector_db.py
```

Scanned PDFs need OCR first, because the script only reads text that is already in the file.

## Limitations

- This is a learning project meant to run on your own computer. The API doesn't check logins on `/ask` or `/history`, so don't put it on a public server.
- Answers are only as current as the PDFs. Confirm eligibility and deadlines with the official scheme website.
- The documents and the interface are in English only.
