"""Session lookup for the conversation pipeline."""

import re
from typing import Any


def matching_turns(query: str, turns: list[dict[str, Any]], limit: int = 4) -> list[dict[str, Any]]:
    words = set(re.findall(r"\w+", query.casefold()))
    if not words:
        return []
    ranked = []
    for turn in reversed(turns):
        content = f"{turn['user']} {turn['assistant']}".casefold()
        score = len(words.intersection(re.findall(r"\w+", content)))
        if score:
            ranked.append((score, turn))
    ranked.sort(key=lambda item: item[0], reverse=True)
    return [turn for _, turn in ranked[:limit]]
