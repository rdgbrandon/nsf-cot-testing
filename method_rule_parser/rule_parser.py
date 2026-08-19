from __future__ import annotations

import re
from typing import List, Sequence

from nsfcot.parsing import Parser
from nsfcot.logic import Atom, parse_atoms

STOP = {
    "a", "an", "the", "some", "any", "this", "that", "these", "those",
    "is", "are", "was", "were", "be", "been", "being", "of", "to",
}


FILLER = re.compile(
    r"^(?:the\s+)?(?:process|act|way|means|method|result|reason)\s+"
    r"(?:where|whereby|by\s+which|in\s+which|that|of|for)\s+|"
    r"^(?:generally|usually|typically|often|mainly|mostly|always|only)\s+|"
    r"^(?:described|measured|defined|expressed)\s+in\s+terms\s+of\s+|"
    r"\s+(?:such\s+as|including|e\.?g\.?)\s+.*$|"
    r"^(?:the\s+)?(?:rate|amount|level|speed)\s+of\s+",
    re.I,
)


def norm(phrase: str) -> str:
    s = phrase.lower().strip()
    prev = None
    while prev != s:
        prev = s
        s = FILLER.sub("", s).strip()
    s = re.sub(r"^(a|an|the|some|any|all|most|many)\s+", "", s)
    s = re.sub(r"\s+(?:and|or)\s+.*$", "", s)
    s = re.sub(r"[^a-z0-9\s_-]", " ", s)
    toks = [t for t in s.split() if t and t not in STOP]
    if not toks:
        toks = [t for t in s.split() if t]
    return "_".join(toks[:3]) or "unknown"


REVERSED = {
    r"^(.*?)\s+(?:is|are)?\s*due\s+to\s+(.+)$",
    r"^(.*?)\s+(?:is|are)?\s*(?:caused|driven|produced)\s+by\s+(.+)$",
    r"^(.*?)\s+because\s+of\s+(.+)$",
    r"^(.*?)\s+results?\s+from\s+(.+)$",
}

PATTERNS = [
    (r"^(.*?)\s+(?:is|are)?\s*due\s+to\s+(.+)$",        "Causes"),
    (r"^(.*?)\s+(?:is|are)?\s*(?:caused|driven|produced)\s+by\s+(.+)$", "Causes"),
    (r"^(.*?)\s+because\s+of\s+(.+)$",                  "Causes"),
    (r"^(.*?)\s+results?\s+from\s+(.+)$",               "Causes"),
    (r"^(.*?)\s+causes?\s+(.+)$",                       "Causes"),
    (r"^(.*?)\s+(?:increases?|raises?|speeds?\s+up|accelerates?|promotes?)\s+(.+)$",
     "Causes"),
    (r"^(.*?)\s+(?:decreases?|reduces?|slows?(?:\s+down)?|inhibits?|prevents?|"
     r"stops?|blocks?)\s+(.+)$", "!Causes"),
    (r"^(.*?)\s+(?:changes?|turns?|converts?)\s+in?to\s+(.+)$",    "Causes"),
    (r"^(.*?)\s+(?:changes?|alters?|affects?|damages?|destroys?|kills?)\s+(.+)$",
     "Causes"),
    (r"^(.*?)\s+(?:refers?\s+to|means?)\s+(.+)$",       "IsA"),
    (r"^(.*?)\s+(?:moves?|carries?|transports?)\s+(.+)$", "CapableOf"),
    (r"^(.*?)\s+(?:varies|vary|depends?)\s+(?:according\s+to|on|with)\s+(.+)$",
     "HasProperty"),
    (r"^(.*?)\s+(?:warms?|heats?|cools?|dries|melts?|freezes?)\s+(.+)$", "Causes"),
    (r"^(.*?)\s+(?:allows?|enables?|helps?)\s+(.+)$",   "Causes"),
    (r"^(.*?)\s+(?:can |may |will )?(?:lead|leads)\s+to\s+(.+)$", "Causes"),
    (r"^(.*?)\s+(?:results?|result)\s+in\s+(.+)$",      "HasEffect"),
    (r"^(.*?)\s+(?:provides?|supplies?|gives?)\s+(.+)$", "HasA"),
    (r"^(.*?)\s+(?:is|are)\s+used\s+(?:for|to)\s+(.+)$", "UsedFor"),
    (r"^(.*?)\s+(?:is|are)\s+made\s+(?:of|from)\s+(.+)$", "MadeOf"),
    (r"^(.*?)\s+(?:is|are)\s+(?:a|an)\s+(?:type|kind|form|instance)\s+of\s+(.+)$", "IsA"),
    (r"^(.*?)\s+(?:is|are)\s+part\s+of\s+(.+)$",        "PartOf"),
    (r"^(.*?)\s+(?:is|are)\s+(?:located|found)\s+(?:in|at|on)\s+(.+)$", "AtLocation"),
    (r"^(.*?)\s+(?:live|lives|grow|grows|occurs?)\s+(?:in|at|on)\s+(.+)$", "AtLocation"),
    (r"^(.*?)\s+requires?\s+(.+)$",                     "HasPrerequisite"),
    (r"^(.*?)\s+needs?\s+(.+)$",                        "HasPrerequisite"),
    (r"^(.*?)\s+(?:can|could)\s+(.+)$",                 "CapableOf"),
    (r"^(.*?)\s+(?:has|have|contains?|possess(?:es)?)\s+(.+)$", "HasA"),
    (r"^(.*?)\s+(?:is|are)\s+(?:a|an)\s+(.+)$",         "IsA"),
    (r"^(.*?)\s+(?:is|are)\s+(.+)$",                    "HasProperty"),
]

PREAMBLE = re.compile(
    r"^(therefore|thus|so|hence|then|first|second|third|next|finally|also|"
    r"in\s+addition|as\s+a\s+result|this\s+means|we\s+know\s+that|"
    r"it\s+follows\s+that|because|since)\b[,:]?\s*",
    re.I,
)


def _split_clauses(sentence: str) -> List[str]:
    s = sentence.strip().rstrip(".!?")
    s = PREAMBLE.sub("", s).strip()
    parts = re.split(r",\s+(?:and\s+)?(?=\w+\s+(?:is|are|has|have|causes?|can)\b)", s)
    return [p for p in (p.strip() for p in parts) if p]


def parse_sentence(sentence: str) -> List[str]:
    out: List[str] = []
    for clause in _split_clauses(sentence):
        if re.match(r"^[A-Z][A-Za-z]+\([^()]+,[^()]+\)$", clause.strip()):
            out.append(clause.strip())
            continue
        for pat, pred in PATTERNS:
            m = re.match(pat, clause, re.I)
            if not m:
                continue
            lhs, rhs = norm(m.group(1)), norm(m.group(2))
            if pat in REVERSED:
                lhs, rhs = rhs, lhs
            if lhs == "unknown" or rhs == "unknown" or lhs == rhs:
                continue
            if pred.startswith("!"):
                out.append(f"not {pred[1:]}({lhs}, {rhs})")
            else:
                out.append(f"{pred}({lhs}, {rhs})")
            break
    seen, uniq = set(), []
    for a in out:
        if a not in seen:
            seen.add(a); uniq.append(a)
    return uniq


class RuleParser(Parser):

    def __init__(self) -> None:
        self.n_seen = 0
        self.n_parsed = 0

    def parse(self, sentence: str) -> List[Atom]:
        self.n_seen += 1
        atoms = parse_sentence(sentence)
        if atoms:
            self.n_parsed += 1
        return parse_atoms(atoms)

    def parse_report(self) -> str:
        pct = 100.0 * self.n_parsed / max(self.n_seen, 1)
        return f"parser coverage: {self.n_parsed}/{self.n_seen} sentences ({pct:.1f}%)"


if __name__ == "__main__":
    tests = [
        "Evaporation is the process where liquid water changes into water vapor.",
        "Heat increases the rate of evaporation.",
        "Sunlight can warm objects by providing heat energy.",
        "Wet clothing contains liquid water.",
        "Therefore, the shirt dries due to evaporation.",
        "Climate is generally described in terms of temperature and moisture.",
        "Dogs are mammals.",
        "Heavy rain causes flooding.",
        "The Eiffel Tower is located in Paris.",
        "Photosynthesis requires sunlight.",
    ]
    for t in tests:
        print(f"{t}\n   -> {parse_sentence(t) or 'None'}")
