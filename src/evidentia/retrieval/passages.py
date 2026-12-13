"""Lightweight, dependency-free passage selection for long source documents.

LLM context per source is limited, so instead of always sending the first N characters of a page
(often navigation, intros, or boilerplate) we split the text into passages, score each one against
the research topic with a BM25-style lexical score, and keep the lead passage plus the best-matching
passages in their original order.
"""

from __future__ import annotations

import math
import re

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")

_STOPWORDS = frozenset({
    "a", "about", "after", "again", "all", "also", "am", "an", "and", "any", "are", "as", "at",
    "be", "because", "been", "before", "being", "between", "both", "but", "by", "can", "could",
    "did", "do", "does", "doing", "during", "each", "few", "for", "from", "further", "had", "has",
    "have", "having", "how", "however", "if", "in", "into", "is", "it", "its", "just", "more",
    "most", "no", "nor", "not", "now", "of", "off", "on", "once", "only", "or", "other", "our",
    "out", "over", "own", "same", "should", "so", "some", "such", "than", "that", "the", "their",
    "them", "then", "there", "these", "they", "this", "those", "through", "to", "too", "under",
    "until", "up", "very", "was", "we", "were", "what", "when", "where", "which", "while", "who",
    "whom", "why", "will", "with", "would", "you", "your", "vs", "versus", "today", "currently",
})

PASSAGE_SEPARATOR = "\n\n[…]\n\n"


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens without stopwords (numbers are kept: they matter for facts)."""
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS and len(t) > 1]


def split_passages(text: str, *, target_chars: int = 900) -> list[str]:
    """Split text on line breaks, merging short lines and windowing very long paragraphs."""
    raw_parts = [p.strip() for p in re.split(r"\n+", text) if p.strip()]
    passages: list[str] = []
    buffer = ""
    for part in raw_parts:
        if len(part) > target_chars * 1.6:
            if buffer:
                passages.append(buffer)
                buffer = ""
            sentences = re.split(r"(?<=[.!?])\s+", part)
            chunk = ""
            for sentence in sentences:
                if chunk and len(chunk) + len(sentence) + 1 > target_chars:
                    passages.append(chunk)
                    chunk = sentence
                else:
                    chunk = f"{chunk} {sentence}".strip()
            if chunk:
                passages.append(chunk)
            continue
        if buffer and len(buffer) + len(part) + 1 > target_chars:
            passages.append(buffer)
            buffer = part
        else:
            buffer = f"{buffer}\n{part}".strip() if buffer else part
    if buffer:
        passages.append(buffer)
    return passages


def score_passages(passages: list[str], query: str, *, k1: float = 1.4, b: float = 0.75) -> list[float]:
    """BM25 scores of each passage against the query terms."""
    q_terms = list(dict.fromkeys(tokenize(query)))
    if not q_terms or not passages:
        return [0.0] * len(passages)

    tokenized = [tokenize(p) for p in passages]
    n_docs = len(tokenized)
    avg_len = sum(len(t) for t in tokenized) / max(1, n_docs) or 1.0
    doc_freq = {term: sum(1 for toks in tokenized if term in toks) for term in q_terms}

    scores: list[float] = []
    for toks in tokenized:
        if not toks:
            scores.append(0.0)
            continue
        tf: dict[str, int] = {}
        for tok in toks:
            tf[tok] = tf.get(tok, 0) + 1
        score = 0.0
        for term in q_terms:
            freq = tf.get(term, 0)
            if not freq:
                continue
            idf = math.log(1 + (n_docs - doc_freq[term] + 0.5) / (doc_freq[term] + 0.5))
            score += idf * (freq * (k1 + 1)) / (freq + k1 * (1 - b + b * len(toks) / avg_len))
        scores.append(score)
    return scores


def select_relevant_passages(text: str, query: str, *, max_chars: int = 5500) -> str:
    """Return the most query-relevant parts of `text` within `max_chars`, in document order.

    Short documents are returned unchanged. The first passage (lead) is always kept because it
    usually carries the article's thesis, title context, and dates.
    """
    text = (text or "").strip()
    if len(text) <= max_chars:
        return text

    passages = split_passages(text)
    if len(passages) <= 1:
        return text[:max_chars]

    scores = score_passages(passages, query)
    chosen: set[int] = {0}
    budget = max_chars - len(passages[0])

    ranked = sorted(range(1, len(passages)), key=lambda i: scores[i], reverse=True)
    for idx in ranked:
        if scores[idx] <= 0:
            break
        cost = len(passages[idx]) + len(PASSAGE_SEPARATOR)
        if cost <= budget:
            chosen.add(idx)
            budget -= cost

    # Fill any remaining budget with the passages that follow the lead (natural reading order)
    for idx in range(1, len(passages)):
        if idx in chosen:
            continue
        cost = len(passages[idx]) + len(PASSAGE_SEPARATOR)
        if cost > budget:
            break
        chosen.add(idx)
        budget -= cost

    ordered = sorted(chosen)
    parts: list[str] = []
    prev = -1
    for idx in ordered:
        if parts and idx != prev + 1:
            parts.append(PASSAGE_SEPARATOR)
        elif parts:
            parts.append("\n\n")
        parts.append(passages[idx])
        prev = idx
    return "".join(parts)[:max_chars]
