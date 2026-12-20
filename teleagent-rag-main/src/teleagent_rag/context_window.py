"""Deterministic, model-free selection of excerpts for the generation prompt."""

from bisect import bisect_right
from collections import Counter
import re

from .ingestion.keyword_index import chunk_id, tokenize


# Keep telecom identifiers and terms such as UE, NR, timer, and T304.
_STOP_WORDS = frozenset(
    "a an the and or of in on to for from by with at as is are was were "
    "be been being do does did can could should would will what which who "
    "when where why how it its this that these those please about tell me "
    "my your their our i we you they have has had if not than".split()
)


def select_window(text: str, query: str, char_budget: int) -> str:
    """Return one contiguous excerpt within the existing character budget.

    Prefer windows covering more distinct query terms, then rarer terms within
    the passage. With no useful matches, keep the original prefix behavior.
    """
    if char_budget <= 0:
        raise ValueError("char_budget must be positive")
    prefix = text[:char_budget].strip()
    if len(text) <= char_budget:
        return prefix

    terms = set(tokenize(query)) - _STOP_WORDS
    if not terms:
        return prefix

    words = list(re.finditer(r"\S+", text))
    ends = [word.end() for word in words]
    hits = [terms.intersection(tokenize(word.group())) for word in words]
    frequency = Counter(term for matched in hits for term in matched)
    if not frequency:
        return prefix

    best = None
    best_score = None
    for i, word in enumerate(words):
        start = word.start()
        stop = bisect_right(ends, start + char_budget)
        if stop <= i:
            continue
        end = ends[stop - 1]
        covered = set().union(*hits[i:stop])
        if not covered:
            continue

        # Prefer some surrounding text over putting the last matching token
        # directly at the window boundary. Earlier windows break exact ties.
        center = (start + end) / 2
        proximity = sum(
            max(1 - abs((words[j].start() + words[j].end()) / 2 - center)
                / char_budget for j in range(i, stop) if term in hits[j])
            for term in sorted(covered)
        )
        score = (len(covered),
                 sum(1 / frequency[term] for term in sorted(covered)),
                 proximity, -start)
        if best_score is None or score > best_score:
            best_score = score
            best = text[start:end].strip()
    return best if best is not None else prefix


def select_context_chunks(chunks, query="", *, max_chunks=4, char_budget=600):
    """Keep retrieval order and source identity, while copying visible excerpts."""
    if max_chunks < 0:
        raise ValueError("max_chunks cannot be negative")
    if char_budget <= 0:
        raise ValueError("char_budget must be positive")
    return [
        dict(chunk, chunk_id=chunk_id(chunk),
             text=select_window(chunk["text"], query, char_budget))
        for chunk in chunks[:max_chunks]
    ]


def format_context(chunks):
    """Render the selected excerpts with stable 1-based source numbers."""
    parts = []
    for i, chunk in enumerate(chunks, 1):
        tag = f"{chunk.get('doc', '')} {chunk.get('section_id', '')}".strip()
        header = f"[Source {i}]" + (f" ({tag})" if tag else "")
        parts.append(f"{header}\n{chunk['text']}")
    return "\n\n".join(parts)
