from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .qwen_llm import MODEL_NAME, pick_tags_with_qwen, generate_tags_with_explanation
from .rag_store import (
    best_group_for_query,
    ingest_groups,
    list_all_groups,
    query_tags,
    reset_store,
    split_groups,
    load_split_config,
    save_split_config,
)


app = FastAPI(title="Tag RAG (split by ！！！ then ,)")

_STATIC_DIR = Path(__file__).resolve().parents[1] / "static"
app.mount("/static", StaticFiles(directory=_STATIC_DIR.as_posix()), name="static")


def _decode_bytes(data: bytes) -> str:
    # Avoid latin-1 fallback which can silently garble UTF-8 into mojibake.
    for enc in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


@app.get("/health")
def health():
    return {"ok": True}


@app.get("/config")
def get_config():
    """Get current split delimiters configuration."""
    config = load_split_config()
    return config


class SplitConfigReq(BaseModel):
    primary_delimiter: str = Field(..., description="Primary delimiter for splitting groups (e.g., '!!!')")
    secondary_delimiter: str = Field(..., description="Secondary delimiter for splitting tags within a group (e.g., ',')")


@app.post("/config")
def set_config(req: SplitConfigReq):
    """Set split delimiters configuration."""
    config = save_split_config(req.primary_delimiter, req.secondary_delimiter)
    return config


@app.get("/")
def index():
    return FileResponse((_STATIC_DIR / "index.html").as_posix())


@app.post("/ingest")
async def ingest(file: UploadFile = File(...)):
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty file.")

    text = _decode_bytes(data)
    
    # Load current split configuration
    config = load_split_config()
    groups = split_groups(text, config["primary_delimiter"], config["secondary_delimiter"])
    
    res = ingest_groups(groups, source=file.filename or "uploaded_file")
    return {
        "source": file.filename,
        "split_rule": [config["primary_delimiter"], config["secondary_delimiter"]],
        "groups_total": res.groups_total,
        "groups_added": res.groups_added,
        "total_tags": res.total,
        "unique_tags": res.unique,
        "added_groups": res.added,
    }


class QueryReq(BaseModel):
    query: str = Field(..., min_length=1, description="Your question / keyword")
    top_k: int = Field(10, ge=1, le=50)


@app.post("/query")
def query(req: QueryReq):
    candidates = query_tags(req.query, top_k=req.top_k)
    try:
        selected_tags = pick_tags_with_qwen(req.query, candidates=candidates)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e

    best, score, score_method = best_group_for_query(req.query, selected_tags)
    groups = [best] if best else []
    answer = ",".join(best) if best else ""
    return {
        "model": MODEL_NAME,
        "answer": answer,
        "selected_tags": selected_tags,
        "groups": groups,
        "score": score,
        "score_method": score_method,
        "top_k": req.top_k,
        "candidates": candidates,
    }


class GenerateTagsReq(BaseModel):
    query: str = Field(..., min_length=1, description="Your question, e.g., '我想要生成一个 xxx 相关的图片，给我一组 tag'")
    top_k: int = Field(20, ge=5, le=100, description="Number of KB tags to retrieve")
    use_web_search: bool = Field(True, description="Whether to allow web search supplementation")
    kb_ratio: float = Field(70, ge=0, le=100, description="Knowledge base ratio percentage (0-100)")


@app.post("/generate-tags")
def generate_tags(req: GenerateTagsReq):
    kb_candidates = query_tags(req.query, top_k=req.top_k)
    
    try:
        result = generate_tags_with_explanation(
            req.query,
            kb_tags=kb_candidates,
            use_web_search=req.use_web_search,
            kb_ratio=req.kb_ratio
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e
    
    best, score, score_method = best_group_for_query(req.query, result["tags"])
    groups = [best] if best else []
    
    return {
        "model": MODEL_NAME,
        "explanation": result["explanation"],
        "tags": result["tags"],
        "source_ratio": result["source_ratio"],
        "kb_count": result["kb_count"],
        "total": result["total"],
        "groups": groups,
        "score": score,
        "score_method": score_method,
        "kb_candidates_used": len(kb_candidates),
    }


@app.post("/reset")
def reset():
    deleted = reset_store()
    return {"ok": True, "deleted": deleted}


@app.get("/groups")
def groups():
    gs = list_all_groups()
    lines = "\n".join([",".join(g["tags"]) for g in gs if g.get("tags")])
    return {"count": len(gs), "lines": lines, "groups": gs}
