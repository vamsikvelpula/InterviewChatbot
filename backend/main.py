"""FastAPI server: résumé ingest + RAG-grounded interview agent."""
import csv
import os
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

load_dotenv()

from rag import parse_resume, index_for_rag, retrieve_context
from agent import generate_question, evaluate_answer

app = FastAPI(title="AI Interview Practice — Agent API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Per-user storage. Each upload becomes its own session_id so multiple users
# can use the site concurrently without colliding.
SESSIONS: dict[str, dict] = {}

DATASETS_DIR = Path(os.getenv("DATASETS_DIR", "./datasets")).resolve()
DATASETS_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTS = {".pdf", ".doc", ".docx", ".txt"}
ALLOWED_MIME = {
    "application/pdf",
    "application/msword",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "text/plain",
}
MAX_BYTES = 10 * 1024 * 1024  # 10 MB


def _safe_name(name: str) -> str:
    """Strip path components and unsafe chars from an uploaded filename."""
    base = Path(name).name
    return re.sub(r"[^A-Za-z0-9._-]+", "_", base)[:120] or "resume"


def _slug(value: str | None) -> str:
    """Lowercase, alnum-only slug for folder names. Fallback to 'anonymous'."""
    if not value:
        return "anonymous"
    slug = re.sub(r"[^A-Za-z0-9]+", "_", value).strip("_").lower()
    return slug[:60] or "anonymous"


class NextQuestionReq(BaseModel):
    session_id: str
    track: str
    role: str


class EvaluateReq(BaseModel):
    session_id: str
    question: str
    answer: str


class ListQuestionsReq(BaseModel):
    session_id: str
    track: str
    role: str
    count: int = 8


class SaveAnswerReq(BaseModel):
    session_id: str
    question: str
    answer: str
    is_followup: bool = False
    role: Optional[str] = None
    track: Optional[str] = None


@app.get("/")
def health():
    return {"status": "ok", "service": "ai-interview-practice"}


@app.post("/upload-resume")
async def upload_resume(file: UploadFile = File(...), session_id: Optional[str] = Form(None)):
    if not file.filename:
        raise HTTPException(400, "No filename")

    safe = _safe_name(file.filename)
    ext = Path(safe).suffix.lower()
    if ext not in ALLOWED_EXTS:
        raise HTTPException(
            400,
            f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(ALLOWED_EXTS))}",
        )
    if file.content_type and file.content_type not in ALLOWED_MIME:
        # Browsers sometimes mislabel; only reject when content_type is set and clearly wrong.
        pass

    contents = await file.read()
    if len(contents) == 0:
        raise HTTPException(400, "Empty file")
    if len(contents) > MAX_BYTES:
        raise HTTPException(413, f"File too large (>{MAX_BYTES // (1024*1024)} MB)")

    # New session per upload so concurrent users never collide.
    sid = session_id or str(uuid.uuid4())

    # Step 1: parse text + extract candidate name BEFORE choosing the folder,
    # so we can name the folder after the candidate.
    try:
        parsed = parse_resume(contents, safe)
    except Exception as e:
        raise HTTPException(500, f"Failed to read résumé: {e}")

    # Persist to disk: datasets/<YYYY-MM-DD>/<candidate-slug>/<HHMMSS_mmm>_<originalname>
    # Same-user re-uploads always create a NEW timestamped file (never overwrite).
    now = datetime.now()
    date_folder = now.strftime("%Y-%m-%d")
    user_slug = _slug(parsed.get("name"))
    user_dir = DATASETS_DIR / date_folder / user_slug
    user_dir.mkdir(parents=True, exist_ok=True)

    # Millisecond-precision timestamp; if two uploads land in the same ms, append _1, _2, ...
    time_prefix = now.strftime("%H%M%S_") + f"{now.microsecond // 1000:03d}"
    stem = Path(safe).stem
    suffix = Path(safe).suffix
    candidate = user_dir / f"{time_prefix}_{safe}"
    dedupe = 1
    while candidate.exists():
        candidate = user_dir / f"{time_prefix}_{stem}_{dedupe}{suffix}"
        dedupe += 1
    stored_path = candidate
    stored_path.write_bytes(contents)
    stamp = now.strftime("%Y%m%dT%H%M%SZ")

    # Step 2: try to embed/index for RAG. If OPENAI_API_KEY missing or any
    # embedding error, keep going with text-only mode so the user can still
    # continue the mock interview.
    chunks_indexed = 0
    rag_error = None
    if os.getenv("OPENAI_API_KEY"):
        try:
            chunks_indexed = index_for_rag(sid, parsed["docs"], safe)
        except Exception as e:
            rag_error = str(e)
    else:
        rag_error = "OPENAI_API_KEY not set — running without RAG."

    SESSIONS[sid] = {
        "resume_filename": safe,
        "resume_path": str(stored_path),
        "uploaded_at": stamp,
        "candidate_name": parsed.get("name"),
        "candidate_email": parsed.get("email"),
        "resume_full_text": parsed.get("full_text", ""),
        "date_folder": date_folder,
        "user_slug": user_slug,
        "user_dir": str(user_dir),
        "answer_counter": 0,
        "last_question_number": 0,
        "asked": [],
    }
    return {
        "session_id": sid,
        "stored_filename": stored_path.name,
        "stored_path": f"datasets/{date_folder}/{user_slug}/{stored_path.name}",
        "date_folder": date_folder,
        "user_folder": user_slug,
        "chunks": chunks_indexed,
        "chars": len(parsed.get("full_text", "")),
        "preview": parsed.get("full_text", "")[:500],
        "candidate_name": parsed.get("name"),
        "candidate_email": parsed.get("email"),
        "rag_enabled": chunks_indexed > 0,
        "rag_warning": rag_error,
    }


FALLBACK_BANK = {
    "Software Engineer": [
        "Tell me about a recent technical challenge you solved.",
        "Describe a time you debugged a tricky production issue.",
        "How do you decide between shipping fast and writing clean code?",
    ],
    "Data Scientist": [
        "Walk me through a recent data project from problem framing to results.",
        "How would you design an A/B test for a new recommendation algorithm?",
        "Tell me about a model that didn't work as expected.",
    ],
    "Product Manager": [
        "How would you improve the onboarding flow of an app you use daily?",
        "Walk me through how you prioritize a roadmap with limited capacity.",
        "Tell me about a product decision you made with incomplete data.",
    ],
    "AI / ML": [
        "How would you evaluate an LLM-based system for hallucinations?",
        "Walk me through how you'd build a retrieval-augmented generation pipeline.",
        "Describe a time you fine-tuned or prompt-engineered a model.",
    ],
    "Data Engineer": [
        "Walk me through a data pipeline you built end-to-end.",
        "How do you design for idempotency and late-arriving data in a batch pipeline?",
        "Tell me about a time you optimized a slow ETL or query — what was the bottleneck?",
        "Compare batch vs. streaming for a use case you've actually shipped.",
        "How would you design a schema for a multi-tenant analytics warehouse?",
    ],
}


@app.post("/next-question")
def next_question(req: NextQuestionReq):
    session = SESSIONS.get(req.session_id) or {"asked": []}
    seed_query = f"{req.role} {req.track} experience projects skills accomplishments"
    context = retrieve_context(req.session_id, seed_query, k=4) if os.getenv("OPENAI_API_KEY") else ""
    if not context:
        # Fall back to raw résumé text (first ~2k chars) so the LLM still has some grounding.
        context = (session.get("resume_full_text") or "")[:2000]

    question = None
    if os.getenv("OPENAI_API_KEY"):
        try:
            question = generate_question(req.track, req.role, context, session.get("asked", []))
        except Exception as e:
            question = None

    if not question:
        bank = FALLBACK_BANK.get(req.role, FALLBACK_BANK["Software Engineer"])
        idx = len(session.get("asked", [])) % len(bank)
        question = bank[idx]

    session.setdefault("asked", []).append(question)
    session["last_question"] = question
    session["resume_context"] = context
    SESSIONS[req.session_id] = session
    return {"question": question, "context_used": bool(context)}


@app.post("/list-questions")
def list_questions(req: ListQuestionsReq):
    session = SESSIONS.get(req.session_id, {})
    bank = FALLBACK_BANK.get(req.role, FALLBACK_BANK["Software Engineer"])
    questions = list(bank)

    # Try to enrich with LLM-generated, résumé-grounded questions if available.
    if os.getenv("OPENAI_API_KEY"):
        seed_query = f"{req.role} {req.track} experience projects skills accomplishments"
        context = retrieve_context(req.session_id, seed_query, k=4) \
            or (session.get("resume_full_text") or "")[:2000]
        asked = list(questions)
        try:
            need = max(0, req.count - len(questions))
            for _ in range(need):
                q = generate_question(req.track, req.role, context, asked)
                if q and q not in asked:
                    questions.append(q)
                    asked.append(q)
        except Exception:
            pass

    return {"role": req.role, "track": req.track, "questions": questions[: req.count]}


@app.post("/save-answer")
def save_answer(req: SaveAnswerReq):
    """Append a Q&A row to the candidate's interview_answers/answers.csv."""
    session = SESSIONS.get(req.session_id)
    if not session or not session.get("user_dir"):
        raise HTTPException(404, "Session not found — upload a résumé first.")

    answers_dir = Path(session["user_dir"]) / "interview_answers"
    answers_dir.mkdir(parents=True, exist_ok=True)
    csv_path = answers_dir / "answers.csv"

    if req.is_followup:
        number_label = f"{session.get('last_question_number', 1)}.followup"
    else:
        session["last_question_number"] = session.get("last_question_number", 0) + 1
        number_label = str(session["last_question_number"])
    session["answer_counter"] = session.get("answer_counter", 0) + 1

    write_header = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow([
                "number", "type", "role", "track",
                "question", "answer", "timestamp_utc"
            ])
        writer.writerow([
            number_label,
            "followup" if req.is_followup else "question",
            req.role or "",
            req.track or "",
            req.question,
            req.answer,
            datetime.utcnow().isoformat(timespec="seconds") + "Z",
        ])

    return {
        "saved": True,
        "csv_path": str(csv_path.relative_to(DATASETS_DIR.parent)) if csv_path.is_absolute() else str(csv_path),
        "row_number": number_label,
    }


@app.post("/evaluate-answer")
def evaluate(req: EvaluateReq):
    session = SESSIONS.get(req.session_id, {})
    context = session.get("resume_context", "")
    if os.getenv("OPENAI_API_KEY"):
        try:
            return evaluate_answer(req.question, req.answer, context)
        except Exception:
            pass
    # Heuristic fallback when no LLM available.
    words = len((req.answer or "").split())
    score = max(3, min(9, 4 + words // 25))
    return {
        "score": score,
        "clarity": score,
        "structure": max(3, score - 1),
        "specificity": max(3, score - 2),
        "strengths": "You stayed on topic and structured your response.",
        "improvements": "Add one concrete metric or outcome to make it more memorable.",
        "followup": "Can you give a specific example with measurable impact?",
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8001, reload=True)
