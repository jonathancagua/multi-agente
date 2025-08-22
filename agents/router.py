# ===============================
# FILE: agents/router.py
# ===============================
from __future__ import annotations
import re, unicodedata
from typing import Dict, List

DEFAULT_PERSON = "Alumno"

def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"\s+", " ", s.strip().lower())

def person_aliases(person: str, alumno_alias: str | None) -> List[str]:
    aliases: List[str] = []
    raw = person.strip()
    aliases.append(raw)
    # camelCase → espacio
    camel_spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", raw)
    if camel_spaced != raw:
        aliases.append(camel_spaced)
    # tokens
    parts = re.split(r"[^A-Za-z]+", camel_spaced)
    if len(parts) >= 2:
        aliases.append(" ".join(parts))
    if parts and parts[0]:
        aliases.append(parts[0])
    # Alumno
    if raw.lower() == DEFAULT_PERSON.lower():
        aliases.extend([DEFAULT_PERSON, "Estudiante"])
        if alumno_alias:
            aliases.append(alumno_alias)
    # dedup normalizado
    seen = set(); out: List[str] = []
    for a in aliases:
        a_norm = _norm(a)
        if a_norm and a_norm not in seen:
            seen.add(a_norm); out.append(a)
    return out

def build_alias_map(people: List[str], alumno_alias: str | None) -> Dict[str, List[str]]:
    return {p: person_aliases(p, alumno_alias) for p in people}

def extract_people(question: str, people: List[str], alias_map: Dict[str, List[str]]) -> List[str]:
    q_norm = f" {_norm(question)} "
    found: List[str] = []
    for p in people:
        for alias in alias_map.get(p, [p]):
            a = _norm(alias)
            toks = [t for t in a.split(" ") if t]
            if toks and all(re.search(rf"\b{re.escape(t)}\b", q_norm) for t in toks):
                found.append(p); break
    return found or [DEFAULT_PERSON]