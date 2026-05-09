# -*- coding: utf-8 -*-
"""
SHL Assessment Recommender - FastAPI Server
Using HuggingFace Inference Client (2026 updated API)
"""

import json
import pickle
import logging
import numpy as np
import faiss
import os
import re

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from huggingface_hub import InferenceClient
from dotenv import load_dotenv  

load_dotenv()  

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
log = logging.getLogger(__name__)

# ── Config ─────────────────────────────────────────────────────────────────────
INDEX_FILE     = "catalog.faiss"
META_FILE      = "catalog_meta.pkl"
EMBED_MODEL    = "all-MiniLM-L6-v2"
TOP_K_RETRIEVE = 15
MAX_TURNS      = 8

# Paste your HuggingFace token here (hf_xxxx)
HF_TOKEN = os.environ.get("HF_TOKEN", "")

# Best free model available via HF Inference Providers
HF_MODEL = "mistralai/Mistral-7B-Instruct-v0.3"

# ── Load FAISS index at startup ────────────────────────────────────────────────
log.info("Loading FAISS index and metadata...")
faiss_index = faiss.read_index(INDEX_FILE)

with open(META_FILE, "rb") as f:
    CATALOG_META: list = pickle.load(f)

from sentence_transformers import SentenceTransformer
EMBED = SentenceTransformer(EMBED_MODEL)
log.info(f"Ready. {faiss_index.ntotal} assessments indexed.")

# ── HuggingFace client ─────────────────────────────────────────────────────────
hf_client = InferenceClient(
    provider="hf-inference",   # picks fastest free provider automatically
    api_key=HF_TOKEN,
)

# ── FastAPI app ────────────────────────────────────────────────────────────────
app = FastAPI(title="SHL Assessment Recommender")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)

# ── Pydantic schemas ───────────────────────────────────────────────────────────
class Message(BaseModel):
    role: str       # "user" or "assistant"
    content: str

class ChatRequest(BaseModel):
    messages: list[Message]

class Recommendation(BaseModel):
    name: str
    url: str
    test_type: str

class ChatResponse(BaseModel):
    reply: str
    recommendations: list[Recommendation]
    end_of_conversation: bool


# ── Retrieval helpers ──────────────────────────────────────────────────────────
def retrieve(query: str, top_k: int = TOP_K_RETRIEVE) -> list:
    if not query.strip():
        return []
    vec = EMBED.encode([query], normalize_embeddings=True)
    vec = np.array(vec, dtype="float32")
    scores, idxs = faiss_index.search(vec, top_k)
    results = []
    for score, idx in zip(scores[0], idxs[0]):
        if idx >= 0:
            item = dict(CATALOG_META[idx])
            item["_score"] = float(score)
            results.append(item)
    return results


def format_catalog_context(items: list) -> str:
    lines = []
    for i, item in enumerate(items, 1):
        types  = ", ".join(item.get("test_types", [])) or "Unknown"
        codes  = "/".join(item.get("test_type_codes", []))
        levels = ", ".join(item.get("job_levels", [])) or "All levels"
        desc   = item.get("description", "")[:150]
        dur    = f"{item['duration_minutes']} min" if item.get("duration_minutes") else "N/A"
        lines.append(
            f"{i}. [{codes}] {item['name']}\n"
            f"   URL: {item['url']}\n"
            f"   Types: {types} | Levels: {levels} | Duration: {dur}\n"
            f"   Desc: {desc}"
        )
    return "\n\n".join(lines)


def build_query(messages: list) -> str:
    user_msgs = [m.content for m in messages if m.role == "user"]
    return " ".join(user_msgs[-3:])


# ── System prompt ──────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are an SHL Assessment Advisor. Help hiring managers choose the right SHL assessments.

STRICT RULES:
1. ONLY recommend assessments listed in CATALOG CONTEXT. Never invent names or URLs.
2. If query is vague (no role or skills mentioned), ask ONE clarifying question. Do NOT recommend yet.
3. Once you know the job role + seniority or skills, recommend 1 to 10 assessments.
4. Mid-conversation refinements: UPDATE shortlist, do not restart.
5. Comparisons: answer using catalog data only.
6. Refuse off-topic questions (salary, legal, general HR advice).

YOU MUST RESPOND ONLY WITH VALID JSON — no markdown, no explanation outside JSON:
{
  "reply": "your message to the user",
  "recommendations": [
    {"name": "Assessment Name", "url": "https://www.shl.com/...", "test_type": "K"}
  ],
  "end_of_conversation": false
}

recommendations = [] when still clarifying or refusing.
end_of_conversation = true only after giving final shortlist.
test_type = single letter code: A, B, C, E, K, M, P, S, or W.
"""


# ── LLM call via HuggingFace ───────────────────────────────────────────────────
def call_llm(system: str, messages: list[Message]) -> str:
    # Build OpenAI-compatible message format
    hf_messages = [{"role": "system", "content": system}]
    for m in messages:
        hf_messages.append({"role": m.role, "content": m.content})

    try:
        completion = hf_client.chat.completions.create(
            model=HF_MODEL,
            messages=hf_messages,
            max_tokens=800,
            temperature=0.2,
        )
        return completion.choices[0].message.content.strip()

    except Exception as e:
        err = str(e)
        log.error(f"LLM error: {err}")

        # Model not available - try fallback model
        if "404" in err or "not found" in err.lower():
            log.info("Trying fallback model: Qwen/Qwen2.5-72B-Instruct")
            completion = hf_client.chat.completions.create(
                model="Qwen/Qwen2.5-72B-Instruct",
                messages=hf_messages,
                max_tokens=800,
                temperature=0.2,
            )
            return completion.choices[0].message.content.strip()
        raise


# ── Parse LLM output ───────────────────────────────────────────────────────────
def parse_response(raw: str) -> dict:
    # Direct JSON parse
    try:
        return json.loads(raw.strip())
    except Exception:
        pass

    # Find JSON block inside text
    match = re.search(r'\{[\s\S]*\}', raw)
    if match:
        try:
            return json.loads(match.group())
        except Exception:
            pass

    log.warning(f"Could not parse JSON. Raw output: {raw[:300]}")
    return {
        "reply": raw.strip() or "Sorry, I could not generate a response. Please try again.",
        "recommendations": [],
        "end_of_conversation": False
    }


# ── Core agent ─────────────────────────────────────────────────────────────────
def run_agent(messages: list[Message]) -> ChatResponse:
    turn_count = len(messages)

    # Retrieve relevant assessments
    query       = build_query(messages)
    catalog     = retrieve(query)
    catalog_ctx = format_catalog_context(catalog)

    system = SYSTEM_PROMPT + f"\n\nCATALOG CONTEXT (use ONLY these):\n{catalog_ctx}"

    # Nudge agent to conclude if near turn limit
    msgs = list(messages)
    if turn_count >= 6:
        last = msgs[-1]
        msgs[-1] = Message(
            role=last.role,
            content=last.content + f"\n\n[System: Turn {turn_count}/8. Please give your final shortlist now.]"
        )

    raw  = call_llm(system, msgs)
    data = parse_response(raw)

    # Safety: validate all URLs against actual catalog
    valid_urls = {item["url"] for item in CATALOG_META}
    safe_recs  = []
    for rec in data.get("recommendations", []):
        if rec.get("url") in valid_urls:
            safe_recs.append(Recommendation(
                name=rec.get("name", ""),
                url=rec.get("url", ""),
                test_type=rec.get("test_type", ""),
            ))
        else:
            log.warning(f"Hallucinated URL dropped: {rec.get('url')}")

    return ChatResponse(
        reply=data.get("reply", ""),
        recommendations=safe_recs[:10],
        end_of_conversation=bool(data.get("end_of_conversation", False)),
    )


# ── Endpoints ──────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    if not req.messages:
        raise HTTPException(status_code=400, detail="messages cannot be empty")

    if len(req.messages) > MAX_TURNS:
        raise HTTPException(status_code=400, detail=f"Max {MAX_TURNS} turns allowed.")

    if "YOUR_TOKEN_HERE" in HF_TOKEN:
        raise HTTPException(status_code=500, detail="Set your HuggingFace token in main.py")

    try:
        return run_agent(req.messages)
    except Exception as e:
        log.error(f"Agent error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ── Run ────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)