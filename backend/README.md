# AI Interview Practice — Backend (LangChain + RAG)

FastAPI service that powers the AI interviewer:

- **Résumé RAG** — parse PDF/DOCX → chunk → OpenAI embeddings → Chroma vector store
- **Question generation** — LangChain chain retrieves résumé chunks and asks GPT-4o-mini for a tailored question
- **Answer evaluation** — LangChain JSON-output chain scores transcripts (clarity / structure / specificity) + follow-up

## Setup

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# edit .env and put your OPENAI_API_KEY
```

## Run

```bash
python main.py
# → http://localhost:8001
```

Then open the frontend at `../InterviewChatbot/index.html` (or via `python3 -m http.server 8000` from that folder) and click the 💬 button.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET  | `/`               | Health check |
| POST | `/upload-resume`  | multipart `file`; parses + embeds + stores in Chroma. Returns `session_id`. |
| POST | `/next-question`  | `{session_id, track, role}` → tailored question (uses RAG). |
| POST | `/evaluate-answer`| `{session_id, question, answer}` → JSON score + follow-up. |

## Architecture

```
PDF/DOCX → PyPDFLoader/Docx2txtLoader
        → RecursiveCharacterTextSplitter (800/120)
        → OpenAIEmbeddings (text-embedding-3-small)
        → Chroma (persisted to ./chroma_db, one collection per session)

next-question:
  retrieve top-4 chunks → ChatPromptTemplate → ChatOpenAI (gpt-4o-mini) → StrOutputParser

evaluate-answer:
  ChatPromptTemplate → ChatOpenAI(temp=0.2) → JsonOutputParser → score/strengths/improvements/followup
```
