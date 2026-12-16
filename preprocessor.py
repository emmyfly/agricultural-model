import re

PIDGIN_MAP = [
    (r"\bwater\s+no\s+dey\b", "there is no water"),
    (r"\brain\s+no\s+dey\b", "there is no rain"),
    (r"\bdon\s+spoil\b", "has spoiled"),
    (r"\bdon\s+die\b", "has died"),
    (r"\bdon\s+yellow\b", "has turned yellow"),
    (r"\bdon\s+dry\b", "has dried"),
    (r"\bdon\s+rot\b", "has rotted"),
    (r"\bdon\s+finish\b", "has finished"),
    (r"\bna\s+wetin\b", "what is"),
    (r"\bhow\s+i\s+go\b", "how do I"),
    (r"\bwhich\s+kain\b", "what kind of"),
    (r"\bno\s+dey\b", "is not"),
    (r"\be\s+don\b", "it has"),
    (r"\bwetin\b", "what"),
    (r"\bdey\b", "is"),
    (r"\babeg\b", "please"),
    (r"\bdem\b", "them"),
    (r"\bdis\b", "this"),
    (r"\bdat\b", "that"),
    (r"\bsabi\b", "know"),
    (r"\bwey\b", "that"),
    (r"\buna\b", "you"),
]

WORD_MAP = {
    "tomatoe": "tomato",
    "cassva": "cassava",
    "cassawa": "cassava",
    "fertlizer": "fertilizer",
    "fertliser": "fertilizer",
    "pestside": "pesticide",
    "hervest": "harvest",
    "irigation": "irrigation",
    "okoro": "okra",
    "okro": "okra",
    "ugu": "fluted pumpkin",
    "egusi": "melon seed",
    "ewedu": "jute mallow",
    "ogbono": "bush mango",
    "ata rodo": "scotch bonnet pepper",
    "gbure": "waterleaf",
    "tete": "amaranth",
    "ila": "okra",
    "efo": "leafy vegetable",
    "agbado": "maize",
    "oka": "maize",
    "dawa": "millet",
    "gero": "millet",
    "shinkafa": "rice",
    "iresi": "rice",
    "rogo": "cassava",
}

# One regex over every local name, longest first, so multi-word names like "ata rodo"
# match before their parts and each word is annotated at most once.
_WORD_RE = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in sorted(WORD_MAP, key=len, reverse=True)) + r")\b",
    flags=re.IGNORECASE,
)


def preprocess(text):
    """Normalise Pidgin phrases to English and annotate local crop names / misspellings.

    Local names are kept and the English name is added in brackets, e.g. "ugu (fluted pumpkin)",
    so the language model still sees the farmer's own words.
    """
    if not text:
        return ""
    # Step 1: Pidgin to English (multi-word patterns are listed first)
    for pattern, replacement in PIDGIN_MAP:
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    # Step 2: Local names and misspellings to English
    text = _WORD_RE.sub(lambda m: f"{m.group(0)} ({WORD_MAP[m.group(0).lower()]})", text)
    return " ".join(text.split())


if __name__ == "__main__":
    tests = [
        "wetin make my ugu dey yellow",
        "how i go plant egusi dis season",
        "my rogo don rot",
        "abeg which kain fertlizer good for agbado",
        "water no dey, how i go do irigation",
        "where i fit buy ata rodo seed",
    ]
    for q in tests:
        print(f"IN:  {q}")
        print(f"OUT: {preprocess(q)}")
        print()
