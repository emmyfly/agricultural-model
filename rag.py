"""Retrieval over the local knowledge base using BM25 ranking (no external dependencies)."""
import math
import os
import re
from collections import Counter

import config

STOPWORDS = set("""
a about above after again against all am an and any are as at be because been before being below
between both but by can could did do does doing down during each few for from further had has have
having he her here hers him his how i if in into is it its itself just me more most my no nor not
now of off on once only or other our out over own same she should so some such than that the their
them then there these they this those through to too under until up very was we were what when where
which while who whom why will with would you your yours please tell give know want need get make
""".split())

TOKEN_RE = re.compile(r"[a-z0-9]+")
MIN_SCORE = 2.5  # below this a chunk is considered unrelated to the question
RELATIVE_CUTOFF = 0.5  # also drop chunks scoring under half of the best match


def stem(word):
    """Very light suffix stripping so 'tomatoes'/'tomato' and 'planting'/'plant' match."""
    if len(word) <= 4:
        return word
    for suffix, repl in (("ies", "y"), ("oes", "o"), ("sses", "ss"), ("ing", ""), ("ed", "")):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)] + repl
    if word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def tokenize(text):
    # Underscores split words too, so classifier labels like "Tomato___Late_blight" are searchable.
    words = TOKEN_RE.findall(text.lower().replace("_", " "))
    return [stem(w) for w in words if w not in STOPWORDS]


def load_knowledge(directory=None):
    directory = directory or config.KNOWLEDGE_DIR
    docs = []
    for filename in sorted(os.listdir(directory)):
        if not filename.endswith(".txt"):
            continue
        with open(os.path.join(directory, filename), encoding="utf-8") as f:
            content = f.read()
        for section in re.split(r"\n\s*\n", content.strip()):
            if section.strip():
                docs.append({"source": filename, "text": section.strip()})
    return docs


class BM25Index:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.docs = docs
        self.k1, self.b = k1, b
        self.doc_tokens = [Counter(tokenize(d["text"])) for d in docs]
        self.doc_lens = [sum(c.values()) for c in self.doc_tokens]
        self.avg_len = (sum(self.doc_lens) / len(docs)) if docs else 0
        df = Counter(term for c in self.doc_tokens for term in c)
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def score(self, query_terms, i):
        tf, length, s = self.doc_tokens[i], self.doc_lens[i], 0.0
        for term in query_terms:
            if term in tf:
                freq = tf[term]
                norm = freq + self.k1 * (1 - self.b + self.b * length / self.avg_len)
                s += self.idf[term] * freq * (self.k1 + 1) / norm
        return s

    def search(self, query, top_k=3, min_score=MIN_SCORE):
        terms = set(tokenize(query))
        if not terms:
            return []
        scored = [(self.score(terms, i), i) for i in range(len(self.docs))]
        scored.sort(reverse=True)
        if not scored or scored[0][0] < min_score:
            return []
        threshold = max(min_score, scored[0][0] * RELATIVE_CUTOFF)
        scored = [(s, i) for s, i in scored if s >= threshold]
        return [self.docs[i] for _, i in scored[:top_k]]


index = BM25Index(load_knowledge())


def search_knowledge(query, top_k=3):
    return [d["text"] for d in index.search(query, top_k=top_k)]


def get_context(question, top_k=3):
    relevant = search_knowledge(question, top_k=top_k)
    if not relevant:
        return ""
    return (
        "REFERENCE DATA:\n" + "\n---\n".join(relevant)
        + "\n\nUsing the reference data above and your own knowledge, answer the farmer's question:"
    )
