# QuillShift

Ask questions about your own documents and get answers that quote them. Every quote is checked word for word against the document before you see it, and every answer shows how it was found, how long it took and what it cost.

**[Live demo](https://quillshift.saakura.dev)**. It spends real API credits, so it needs a login: [ask me for one](https://harshit.saakura.dev/projects/#login).

![An answer with its quote checked, the steps that found it, and its cost: 3.2 seconds, 0.59 cents](docs/preview.webp)

## How an answer is made

```mermaid
flowchart LR
  U[Upload PDF, DOCX,<br/>TXT, MD, CSV] --> M[PII Shield masks<br/>emails, phones, IDs,<br/>card numbers]
  M --> C[Cut into passages<br/>1000 characters]
  C --> V[(FAISS: meaning<br/>local embeddings)]
  C --> K[(BM25: keywords)]
  Q([Your question]) --> V & K
  V & K --> R[Top 6 by<br/>reciprocal rank]
  R --> L[Claude writes,<br/>citing passages as n]
  L --> X{Check in code:<br/>quotes word for word,<br/>citations point at<br/>passages shown}
  X --> A([Answer + steps + cost])
```

The answer comes with its own receipt, the line of steps in the picture above: what was read, which passages were searched and kept (with their scores), when the model started writing, what the check found, and the tokens and cents it took.

| | |
|---|---|
| A typical answer on Claude Sonnet 5.5 | about 0.6 cents, 3 seconds |
| Search over 3 READMEs, 26 questions I wrote | right passage in the top 6 for 25 of 26 |
| Embeddings | `BAAI/bge-small-en-v1.5` on this server, so uploads cost nothing |
| Models you can pick | Claude Haiku, Sonnet or Opus 5.5, or Grok. If Claude fails, Grok takes over |

## Why it works this way

- **Quotes you can trust.** A model can write a quote that sounds right and is not in the document. Here the code looks for every quoted sentence in your files and marks it "found word for word", or says it was not found.
- **Meaning and keywords together.** Meaning search finds "how is spending limited" when the document says "budget". Keyword search finds part numbers and names that meaning search blurs. Both vote, and the top 6 go to the model.
- **Personal data stays out.** Uploads go through [PII Shield](https://github.com/harshitrajchaurasia/pii-shield) before they are indexed, so emails, phone numbers, IDs and card numbers never reach the model. If PII Shield is down, the upload is refused instead of sent unmasked.
- **Spend you can see.** Every model call is priced and added to a dollar budget with a daily cap. The sidebar shows what is used, and a question is refused before it starts if the worst case would go over.

## Limits

- 5 MB per file, 5 files and about 130 pages of text per conversation, questions up to 1000 characters.
- Old `.doc` files are refused with a hint to save them as `.docx`. Scanned PDFs without a text layer cannot be read.
- Conversations and their documents are kept in memory for 2 hours, then deleted.
- Web search is off by default. When turned on, Claude can search up to twice per question, which adds about 6 cents on Sonnet.

## Run it

You need an [Anthropic](https://console.anthropic.com/) or [xAI](https://console.x.ai/) key (Gemini and OpenAI also work), and [PII Shield](https://github.com/harshitrajchaurasia/pii-shield) running for uploads.

```bash
git clone https://github.com/harshitrajchaurasia/My-Own-RAG-Bot.git
cd My-Own-RAG-Bot
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env      # set ANTHROPIC_API_KEY and/or XAI_API_KEY, PII_SHIELD_URL
bash run.sh               # or: uvicorn app.main:app --reload --port 8000
```

Open http://localhost:8000. With Docker: `docker compose up --build`.

Settings in `.env`: `BUDGET_USD` (default 5) and `DAILY_BUDGET_USD` (1.50), `CLAUDE_MODEL`, `LOGIN_USER` and `LOGIN_PASS` to put it behind a sign-in page, `PII_MASK_NAMES=1` to mask names and places too.

## Tests

Offline, with fake models, so they need no key and spend nothing:

```bash
python tests/test_trip.py               # the answer pipeline (the Docker command is in its docstring)
python -m pytest -q tests/test_mask.py  # masking before indexing, and refusing when PII Shield is down
```

## API

| Method | Path | What it does |
|---|---|---|
| `POST` | `/api/session` | Start a conversation |
| `POST` | `/api/upload/{id}` | Add documents (multipart) |
| `POST` | `/api/chat/{id}/stream` | Ask, with the steps and the answer streamed as server-sent events |
| `POST` | `/api/chat/{id}` | Ask, one JSON reply with `answer` and `sources` |
| `GET` | `/api/budget` | Dollars spent against the budget |
| `GET` | `/api/health` | Health check |

Interactive docs at `/docs`.

## What is inside

```
app/main.py         FastAPI: sessions, uploads, chat (streamed), sign-in, budget
app/rag.py          parse, mask, chunk, embed, hybrid search, prompt, quote and citation checks, pricing
app/static/         the page: index.html, login.html, style.css, app.js (no framework)
tests/              test_trip.py and test_mask.py
Dockerfile          non-root image
```

## License

[MIT](LICENSE)
