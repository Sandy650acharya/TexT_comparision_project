import os
from typing import Optional
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer, util
import torch

# --------- config ----------
MODEL_ID = os.getenv("MODEL_ID", "ai4bharat/indic-sbert")
DEVICE = "cpu"  # Render free tier doesn't have GPU
# ---------------------------

app = FastAPI(
    title="Indic SBERT Similarity API",
    description="Kannada↔Kannada and English↔English semantic similarity using ai4bharat/indic-sbert"
)

_model = None


def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_ID, device=DEVICE)
        _model.max_seq_length = 256
    return _model


class CompareRequest(BaseModel):
    text1: str
    text2: str


def score(text1: str, text2: str) -> float:
    model = get_model()
    with torch.no_grad():
        emb = model.encode([text1, text2], convert_to_tensor=True, normalize_embeddings=True)
        sim = util.cos_sim(emb[0], emb[1]).item()
    return float(sim)


@app.get("/")
def root():
    return {
        "ok": True,
        "model": MODEL_ID,
        "endpoints": ["/similarity", "/similarity/kannada", "/similarity/english"]
    }


@app.get("/healthz")
def health():
    _ = get_model()
    return {"status": "ok"}


@app.post("/similarity")
def similarity(body: CompareRequest):
    if not body.text1.strip() or not body.text2.strip():
        raise HTTPException(400, "Both text1 and text2 are required.")
    return {"similarity": round(score(body.text1, body.text2), 6)}


@app.post("/similarity/kannada")
def similarity_kn(body: CompareRequest, strict: Optional[bool] = Query(False, description="If true, reject non-Kannada")):
    if strict:
        # Kannada Unicode block check
        def is_kannada(s: str) -> bool:
            return any(0x0C80 <= ord(ch) <= 0x0CFF for ch in s if ch.strip())

        if not (is_kannada(body.text1) and is_kannada(body.text2)):
            raise HTTPException(400, "Both texts must be Kannada when strict=true.")

    return {"similarity": round(score(body.text1, body.text2), 6)}


@app.post("/similarity/english")
def similarity_en(body: CompareRequest, strict: Optional[bool] = Query(False, description="If true, reject non-English letters")):
    if strict:
        def is_english(s: str) -> bool:
            return all((c.isascii() and (c.isalnum() or c.isspace() or c in ".,;:!?'-\"()")) for c in s)

        if not (is_english(body.text1) and is_english(body.text2)):
            raise HTTPException(400, "Both texts must be English when strict=true.")

    return {"similarity": round(score(body.text1, body.text2), 6)}
