from __future__ import annotations

import os
from typing import Iterable

import httpx
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    OpenAI,
    OpenAIError,
    RateLimitError,
)


MODEL_NAME = "qwen3-max"
_DASHSCOPE_COMPAT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
_DIAG_ENV_KEYS = (
    "OPENAI_BASE_URL",
    "OPENAI_API_KEY",
    "DASHSCOPE_API_KEY",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
)


def _is_ascii(s: str) -> bool:
    try:
        s.encode("ascii")
        return True
    except UnicodeEncodeError:
        return False


def _diag_non_ascii_env() -> list[str]:
    bad: list[str] = []
    for k in _DIAG_ENV_KEYS:
        v = os.getenv(k)
        if v and not _is_ascii(v):
            bad.append(k)
    return bad


def _client() -> OpenAI:
    """
    Qwen (DashScope) provides an OpenAI-compatible endpoint.
    Configure via env:
      - OPENAI_API_KEY: your DashScope API key
      - OPENAI_BASE_URL: e.g. https://dashscope.aliyuncs.com/compatible-mode/v1
      - OPENAI_TRUST_ENV: set to "1" to allow proxy env vars
    """
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    dashscope_key = os.getenv("DASHSCOPE_API_KEY", "").strip()

    # Pick the first ASCII-safe key. Non-ASCII key will break HTTP headers.
    api_key = ""
    if openai_key and _is_ascii(openai_key):
        api_key = openai_key
    elif dashscope_key and _is_ascii(dashscope_key):
        api_key = dashscope_key
    elif openai_key and not _is_ascii(openai_key):
        raise RuntimeError(
            "OPENAI_API_KEY contains non-ASCII characters, which will break request headers. "
            "Please reset it to your real DashScope key (ASCII only), or set DASHSCOPE_API_KEY instead."
        )
    elif dashscope_key and not _is_ascii(dashscope_key):
        raise RuntimeError(
            "DASHSCOPE_API_KEY contains non-ASCII characters. Please reset it to your real DashScope key (ASCII only)."
        )
    else:
        raise RuntimeError(
            "Missing API key. Set OPENAI_API_KEY (preferred) or DASHSCOPE_API_KEY."
        )
    base_url_env = os.getenv("OPENAI_BASE_URL", "").strip()
    # If user-provided base_url contains non-ASCII, ignore it to avoid http stack encoding issues.
    if base_url_env and not _is_ascii(base_url_env):
        base_url = _DASHSCOPE_COMPAT_BASE_URL
    else:
        base_url = base_url_env or _DASHSCOPE_COMPAT_BASE_URL

    # Avoid UnicodeEncodeError caused by proxy environment variables
    # (e.g. HTTP_PROXY contains non-ASCII chars). Can be re-enabled if needed.
    trust_env = os.getenv("OPENAI_TRUST_ENV", "").strip() in {"1", "true", "True", "yes"}
    # Default is False (ignore proxy env). When trust_env=True, ensure proxy vars are ASCII-safe.
    if trust_env:
        bad = _diag_non_ascii_env()
        if bad:
            raise RuntimeError(
                "OPENAI_TRUST_ENV=1 but these env vars contain non-ASCII characters: "
                + ", ".join(bad)
                + ". Please fix them or unset OPENAI_TRUST_ENV."
            )

    http_client = httpx.Client(trust_env=trust_env, timeout=60.0)
    return OpenAI(api_key=api_key, base_url=base_url, http_client=http_client)


def pick_tags_with_qwen(query: str, *, candidates: Iterable[str]) -> list[str]:
    cand = [c.strip() for c in candidates if c and str(c).strip()]
    cand = list(dict.fromkeys(cand))
    if not cand:
        return []

    system = (
        "You are a strict tag selector.\n"
        "Return ONLY tags selected from the provided candidate list.\n"
        "Output format: comma-separated tags, no extra words, no punctuation other than commas.\n"
        "If none apply, return an empty string."
    )
    user = (
        f"Query: {query}\n"
        f"Candidate tags ({len(cand)}):\n"
        + "\n".join(f"- {t}" for t in cand)
    )

    try:
        resp = _client().chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0,
        )
    except (AuthenticationError,) as e:
        raise RuntimeError(f"Qwen auth failed: {e}") from e
    except (RateLimitError,) as e:
        raise RuntimeError(f"Qwen rate limited: {e}") from e
    except (BadRequestError,) as e:
        raise RuntimeError(f"Qwen bad request (model name / params?): {e}") from e
    except (APITimeoutError,) as e:
        raise RuntimeError(f"Qwen timeout: {e}") from e
    except (APIConnectionError,) as e:
        raise RuntimeError(f"Qwen connection error (base_url/network): {e}") from e
    except (APIStatusError,) as e:
        raise RuntimeError(f"Qwen API status error: {e.status_code} {e}") from e
    except (UnicodeEncodeError,) as e:
        bad = _diag_non_ascii_env()
        raise RuntimeError(
            "Qwen call failed due to UnicodeEncodeError. This is often caused by proxy "
            "environment variables containing non-ASCII characters. "
            + (f"Non-ASCII env vars detected: {', '.join(bad)}. " if bad else "")
            + "Try clearing HTTP_PROXY/HTTPS_PROXY/ALL_PROXY (or keep OPENAI_TRUST_ENV=0). "
            "If you need proxies, ensure proxy URLs are ASCII-safe, then set OPENAI_TRUST_ENV=1."
        ) from e
    except (OpenAIError, Exception) as e:
        raise RuntimeError(f"Qwen call failed: {type(e).__name__}: {e}") from e

    content = (resp.choices[0].message.content or "").strip()
    if not content:
        return []

    picked = [t.strip() for t in content.split(",") if t.strip()]
    allowed = set(cand)
    out: list[str] = []
    seen: set[str] = set()
    for t in picked:
        if t in allowed and t not in seen:
            seen.add(t)
            out.append(t)
    return out


def generate_tags_with_explanation(
    query: str,
    *,
    kb_tags: Iterable[str],
    use_web_search: bool = True,
    kb_ratio: float = 70.0
) -> dict:
    """
    Generate tags with explanation, combining knowledge base and web search.
    
    Args:
        kb_ratio: Percentage of tags that should come from knowledge base (0-100)
    """
    kb_tags_list = [t.strip() for t in kb_tags if t and str(t).strip()]
    kb_tags_list = list(dict.fromkeys(kb_tags_list))

    system = (
        "你是一个专业的标签生成助手。\n"
        "你的任务是根据用户的问题，结合知识库标签生成一组合适的标签。\n"
        "回答格式必须严格遵守：\n"
        "根据您的要求，有以下 tag 符合描述：tag1, tag2, tag3, ...\n"
        "说明：知识库标签占比应约为 70%，其余 30% 可根据需要补充常见相关标签。\n"
        "注意：只需输出一行，不要额外的解释或说明。"
    )

    kb_section = ""
    if kb_tags_list:
        kb_section = (
            f"\n\n知识库中的候选标签（请优先使用这些，约占 {kb_ratio}%）：\n"
            + "\n".join(f"- {t}" for t in kb_tags_list[:30])
        )

    web_instruction = ""
    if use_web_search:
        web_instruction = (
            f"\n\n你可以基于自己的知识补充约 {100 - kb_ratio}% 的相关标签，但要确保与查询高度相关。"
        )
    else:
        web_instruction = (
            "\n\n请仅从知识库标签中选择，不要补充新的标签。"
        )

    user = (
        f"用户问题：{query}"
        f"{kb_section}"
        f"{web_instruction}"
        "\n\n请按照指定格式输出："
    )

    try:
        resp = _client().chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.3,
        )
    except (AuthenticationError,) as e:
        raise RuntimeError(f"Qwen auth failed: {e}") from e
    except (RateLimitError,) as e:
        raise RuntimeError(f"Qwen rate limited: {e}") from e
    except (BadRequestError,) as e:
        raise RuntimeError(f"Qwen bad request: {e}") from e
    except (APITimeoutError,) as e:
        raise RuntimeError(f"Qwen timeout: {e}") from e
    except (APIConnectionError,) as e:
        raise RuntimeError(f"Qwen connection error: {e}") from e
    except (APIStatusError,) as e:
        raise RuntimeError(f"Qwen API status error: {e.status_code} {e}") from e
    except (UnicodeEncodeError,) as e:
        bad = _diag_non_ascii_env()
        raise RuntimeError(
            "Qwen call failed due to UnicodeEncodeError. "
            + (f"Non-ASCII env vars detected: {', '.join(bad)}. " if bad else "")
            + "Try clearing HTTP_PROXY/HTTPS_PROXY/ALL_PROXY."
        ) from e
    except (OpenAIError, Exception) as e:
        raise RuntimeError(f"Qwen call failed: {type(e).__name__}: {e}") from e

    content = (resp.choices[0].message.content or "").strip()
    tags = []
    explanation = content

    if "有以下 tag 符合描述" in content:
        parts = content.split("有以下 tag 符合描述：", 1)
        if len(parts) > 1:
            tags_part = parts[1].strip()
            if "说明：" in tags_part:
                tags_part = tags_part.split("说明：")[0].strip()
            tags = [t.strip() for t in tags_part.replace("\n", ",").split(",") if t.strip()]

    if not tags:
        lines = [l.strip() for l in content.split("\n") if l.strip()]
        if lines:
            last_line = lines[-1]
            tags = [t.strip() for t in last_line.replace(",", ",").split(",") if t.strip()]

    kb_set = set(kb_tags_list)
    kb_count = sum(1 for t in tags if t in kb_set)
    total = len(tags) if tags else 1
    actual_kb_ratio = round(kb_count / total * 100)
    actual_web_ratio = 100 - actual_kb_ratio

    return {
        "tags": tags,
        "explanation": explanation,
        "source_ratio": f"知识库：{actual_kb_ratio}% (目标：{kb_ratio}%) | 补充：{actual_web_ratio}%",
        "kb_count": kb_count,
        "total": total,
        "target_kb_ratio": kb_ratio
    }
