"""LangChain chains for question generation and answer evaluation."""
import os
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser

CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")


def _llm(temperature: float = 0.6):
    return ChatOpenAI(model=CHAT_MODEL, temperature=temperature)


QUESTION_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are an experienced technical interviewer at a top tech company. "
     "Generate one interview question tailored to the candidate's résumé.\n"
     "- Track: {track}\n"
     "- Role: {role}\n"
     "- Previously asked (avoid duplicates): {asked}\n\n"
     "Use the résumé context below to ground the question in the candidate's actual experience. "
     "Reference a specific project, skill, or company from the résumé when possible. "
     "Keep the question to 1-2 sentences. Do not include preamble — output the question only."),
    ("human", "RÉSUMÉ CONTEXT:\n{resume_context}\n\nGenerate the next question."),
])

EVAL_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are an expert interview coach. Evaluate the candidate's spoken answer to an interview question. "
     "Return STRICT JSON with these fields:\n"
     "  score: integer 1-10 overall\n"
     "  clarity: integer 1-10\n"
     "  structure: integer 1-10 (STAR / logical flow)\n"
     "  specificity: integer 1-10 (concrete metrics / examples)\n"
     "  strengths: short string (one sentence)\n"
     "  improvements: short string (one actionable sentence)\n"
     "  followup: a single short follow-up question to probe deeper\n"
     "Output JSON only — no markdown fences."),
    ("human",
     "QUESTION: {question}\n\nCANDIDATE ANSWER: {answer}\n\nRÉSUMÉ CONTEXT (for grounding): {resume_context}"),
])


def generate_question(track: str, role: str, resume_context: str, asked: list[str]) -> str:
    chain = QUESTION_PROMPT | _llm(0.7) | StrOutputParser()
    return chain.invoke({
        "track": track,
        "role": role,
        "resume_context": resume_context or "(no résumé provided)",
        "asked": " | ".join(asked) if asked else "(none yet)",
    }).strip()


def evaluate_answer(question: str, answer: str, resume_context: str) -> dict:
    chain = EVAL_PROMPT | _llm(0.2) | JsonOutputParser()
    return chain.invoke({
        "question": question,
        "answer": answer,
        "resume_context": resume_context or "(no résumé provided)",
    })
