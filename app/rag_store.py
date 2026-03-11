from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


_STORE_PATH = Path(__file__).resolve().parents[1] / "vector_store.joblib"
_CONFIG_PATH = Path(__file__).resolve().parents[1] / "split_config.json"
_STORE_VERSION = 2


def reset_store() -> bool:
    """
    Delete the persisted KB file.
    Returns True if deleted, False if it didn't exist.
    """
    if _STORE_PATH.exists():
        _STORE_PATH.unlink()
        return True
    return False


def list_all_groups() -> list[dict]:
    """
    Return all first-split groups in the KB.
    Each item: { key, source, idx, tags }.
    """
    store = _load_store()
    groups: list[dict] = list(store.get("groups") or [])
    out: list[dict] = []
    for g in groups:
        if not isinstance(g, dict):
            continue
        key = g.get("key")
        if not isinstance(key, str) or not key:
            continue
        source = g.get("source") if isinstance(g.get("source"), str) else ""
        idx = g.get("idx")
        if not isinstance(idx, int):
            # Backward compat: parse from "source::idx::..."
            try:
                parts = key.split("::", 2)
                idx = int(parts[1]) if len(parts) >= 2 else -1
            except Exception:
                idx = -1
        tags = [t for t in (g.get("tags") or []) if t and str(t).strip()]
        out.append({"key": key, "source": source, "idx": idx, "tags": tags})

    # Stable ordering: by source then idx
    out.sort(key=lambda x: (x.get("source") or "", int(x.get("idx") or -1)))
    return out


def _load_store() -> dict:
    if _STORE_PATH.exists():
        store = joblib.load(_STORE_PATH)
        if isinstance(store, dict) and store.get("version") == _STORE_VERSION:
            return store
        # Old schema: readable but not group-aware; requires re-ingest.
        return {
            "version": _STORE_VERSION,
            "groups": [],
            "tag_to_groups": {},
            "tags": list((store or {}).get("tags") or []),
            "vectorizer": (store or {}).get("vectorizer"),
            "matrix": (store or {}).get("matrix"),
        }
    return {
        "version": _STORE_VERSION,
        "groups": [],
        "tag_to_groups": {},
        "tags": [],
        "vectorizer": None,
        "matrix": None,
    }


def _save_store(store: dict) -> None:
    _STORE_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(store, _STORE_PATH)


def _rebuild_matrix(tags: list[str]) -> tuple[TfidfVectorizer, Any]:
    # Char n-grams work reasonably for CN/EN tags without external downloads.
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(1, 4))
    matrix = vectorizer.fit_transform(tags) if tags else None
    return vectorizer, matrix


def load_split_config() -> dict:
    """Load split delimiter configuration."""
    if _CONFIG_PATH.exists():
        try:
            import json
            with open(_CONFIG_PATH, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            pass
    return {"primary_delimiter": "!!!", "secondary_delimiter": ","}


def save_split_config(primary: str, secondary: str) -> dict:
    """Save split delimiter configuration."""
    import json
    config = {
        "primary_delimiter": primary,
        "secondary_delimiter": secondary
    }
    _CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(_CONFIG_PATH, 'w', encoding='utf-8') as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
    return config


def split_groups(text: str, primary_delimiter: str = "!!!", secondary_delimiter: str = ",") -> list[list[str]]:
    """
    Split rule:
    1) first split by primary_delimiter (default '!!!')
    2) then split each group by secondary_delimiter (default ',')
    """
    parts = [p.strip() for p in text.split(primary_delimiter) if p.strip()]
    groups: list[list[str]] = []
    for part in parts:
        tags = [t.strip() for t in part.split(secondary_delimiter) if t.strip()]
        if tags:
            groups.append(tags)
    return groups


def split_tags(text: str, primary_delimiter: str = "!!!", secondary_delimiter: str = ",") -> list[str]:
    """
    Split rule:
    1) first split by primary_delimiter (default '!!!')
    2) then split each part by secondary_delimiter (default ',')
    """
    parts = [p.strip() for p in text.split(primary_delimiter) if p.strip()]
    tags: list[str] = []
    for part in parts:
        tags.extend([t.strip() for t in part.split(secondary_delimiter) if t.strip()])
    return tags


@dataclass(frozen=True)
class IngestResult:
    total: int
    unique: int
    added: int
    groups_total: int
    groups_added: int


def ingest_tags(tags: Iterable[str], *, source: str) -> IngestResult:
    # Backward-compatible ingest (tag-only). Prefer ingest_groups().
    tag_list = [t.strip() for t in tags if t and t.strip()]
    total = len(tag_list)
    if total == 0:
        return IngestResult(
            total=0, unique=0, added=0, groups_total=0, groups_added=0
        )
    return ingest_groups([tag_list], source=source, total_tags=total)


def ingest_groups(
    groups: Iterable[list[str]], *, source: str, total_tags: int | None = None
) -> IngestResult:
    cleaned_groups: list[list[str]] = []
    for g in groups:
        gg = [t.strip() for t in (g or []) if t and str(t).strip()]
        if gg:
            cleaned_groups.append(gg)

    groups_total = len(cleaned_groups)
    if groups_total == 0:
        return IngestResult(
            total=0, unique=0, added=0, groups_total=0, groups_added=0
        )

    store = _load_store()
    existing_groups: list[dict] = list(store.get("groups") or [])
    existing_keys: set[str] = set()
    for gr in existing_groups:
        k = (gr or {}).get("key")
        if isinstance(k, str) and k:
            existing_keys.add(k)

    groups_added = 0
    new_groups: list[dict] = []
    for idx, tags in enumerate(cleaned_groups):
        key = f"{source}::{idx}::" + "\u001f".join(tags)
        if key in existing_keys:
            continue
        existing_keys.add(key)
        groups_added += 1
        new_groups.append({"key": key, "source": source, "idx": idx, "tags": tags})

    all_groups = existing_groups + new_groups

    tag_to_groups: dict[str, list[str]] = {}
    uniq_tags: list[str] = []
    seen_tags: set[str] = set()
    for gr in all_groups:
        gkey = gr["key"]
        for t in gr.get("tags") or []:
            if t not in tag_to_groups:
                tag_to_groups[t] = [gkey]
            else:
                if gkey not in tag_to_groups[t]:
                    tag_to_groups[t].append(gkey)
            if t not in seen_tags:
                seen_tags.add(t)
                uniq_tags.append(t)

    vectorizer, matrix = _rebuild_matrix(uniq_tags)
    _save_store(
        {
            "version": _STORE_VERSION,
            "groups": all_groups,
            "tag_to_groups": tag_to_groups,
            "tags": uniq_tags,
            "vectorizer": vectorizer,
            "matrix": matrix,
        }
    )

    total = total_tags if total_tags is not None else sum(len(g) for g in cleaned_groups)
    unique = len(uniq_tags)
    return IngestResult(
        total=total,
        unique=unique,
        added=len(new_groups),
        groups_total=groups_total,
        groups_added=groups_added,
    )


def query_tags(query: str, *, top_k: int = 10) -> list[str]:
    top_k = max(1, min(int(top_k), 50))
    store = _load_store()
    tags: list[str] = list(store.get("tags") or [])
    vectorizer: TfidfVectorizer | None = store.get("vectorizer")
    matrix = store.get("matrix")
    if not tags or vectorizer is None or matrix is None:
        return []

    q_vec = vectorizer.transform([query])
    if q_vec.nnz == 0:
        return []

    sims = cosine_similarity(q_vec, matrix).ravel()
    if sims.size == 0:
        return []

    top_idx = np.argsort(-sims)[:top_k]
    out: list[str] = []
    seen: set[str] = set()
    for i in top_idx:
        t = tags[int(i)]
        if t and t not in seen:
            seen.add(t)
            out.append(t)
    return out


def expand_groups_for_tags(selected_tags: Iterable[str]) -> list[list[str]]:
    store = _load_store()
    groups: list[dict] = list(store.get("groups") or [])
    tag_to_groups: dict[str, list[str]] = dict(store.get("tag_to_groups") or {})
    if not groups or not tag_to_groups:
        return []

    key_to_group: dict[str, dict] = {
        g["key"]: g
        for g in groups
        if isinstance(g, dict) and isinstance(g.get("key"), str) and g.get("key")
    }

    out: list[list[str]] = []
    seen_keys: set[str] = set()
    for t in selected_tags:
        for gkey in tag_to_groups.get(t, []):
            if gkey in seen_keys:
                continue
            gr = key_to_group.get(gkey)
            if not gr:
                continue
            seen_keys.add(gkey)
            out.append([x for x in (gr.get("tags") or []) if x and str(x).strip()])
    return out


def best_group_for_query(
    query: str, selected_tags: Iterable[str]
) -> tuple[list[str], float, str]:
    """
    Return only the highest-matching first-split group for the query.
    Matching uses cosine similarity between query and group-text vectors,
    with a fallback to overlap count with selected_tags.
    """
    store = _load_store()
    groups: list[dict] = list(store.get("groups") or [])
    tag_to_groups: dict[str, list[str]] = dict(store.get("tag_to_groups") or {})
    vectorizer: TfidfVectorizer | None = store.get("vectorizer")
    if not groups or not tag_to_groups or vectorizer is None:
        return ([], 0.0, "no_store")

    key_to_group: dict[str, dict] = {
        g["key"]: g
        for g in groups
        if isinstance(g, dict) and isinstance(g.get("key"), str) and g.get("key")
    }

    candidate_keys: list[str] = []
    seen: set[str] = set()
    for t in selected_tags:
        for k in tag_to_groups.get(t, []):
            if k not in seen:
                seen.add(k)
                candidate_keys.append(k)

    if not candidate_keys:
        return ([], 0.0, "no_candidates")

    candidate_groups: list[list[str]] = []
    for k in candidate_keys:
        gr = key_to_group.get(k)
        if not gr:
            continue
        tags = [x for x in (gr.get("tags") or []) if x and str(x).strip()]
        if tags:
            candidate_groups.append(tags)

    if not candidate_groups:
        return ([], 0.0, "no_groups")

    q_vec = vectorizer.transform([query])
    if q_vec.nnz > 0:
        texts = [",".join(g) for g in candidate_groups]
        g_mat = vectorizer.transform(texts)
        sims = cosine_similarity(q_vec, g_mat).ravel()
        if sims.size:
            best_i = int(np.argmax(sims))
            return (candidate_groups[best_i], float(sims[best_i]), "tfidf_cosine")

    # Fallback: pick the group with max overlap with selected_tags.
    sel = set([t for t in selected_tags if t and str(t).strip()])
    best = candidate_groups[0]
    best_score = -1
    for g in candidate_groups:
        score = len(sel.intersection(g))
        if score > best_score:
            best_score = score
            best = g
    denom = max(1, len(sel))
    return (best, float(best_score) / float(denom), "overlap_ratio")
