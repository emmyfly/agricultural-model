"""Benchmark response time and answer quality of whatever model llama-server is serving.

Usage: python benchmark.py [--label "Qwen2.5-3B Q4_K_M"] [--rag] [--out results.json]
"""
import argparse
import json
import time

import config
import llm
from rag import get_context

# Each question lists keywords a good answer should mention (a rough, automatic quality check).
QUESTIONS = [
    ("What crops grow best in Lagos Nigeria during rainy season?", ["cassava", "maize", "vegetable"]),
    ("What is the best soil type for growing cassava in Nigeria?", ["loam", "drain", "ph"]),
    ("How do I prevent tomato blight during rainy season?", ["fungicide", "spacing", "mancozeb"]),
    ("When should I plant maize in southwestern Nigeria?", ["march", "april", "rain"]),
    ("What organic fertilizers work for yam farming?", ["manure", "compost", "poultry"]),
    ("How do I control fall armyworm on my maize farm?", ["neem", "early", "spray"]),
]


def run(use_rag):
    system = config.load_system_prompt()
    results = []
    for question, keywords in QUESTIONS:
        prompt = question
        if use_rag:
            context = get_context(question)
            prompt = f"{context}\n\n{question}" if context else question
        start = time.time()
        answer = llm.chat(llm.build_messages(system, [], prompt))
        elapsed = time.time() - start
        hits = [k for k in keywords if k in answer.lower()]
        results.append({"question": question, "answer": answer, "time_seconds": round(elapsed, 2),
                        "keyword_hits": f"{len(hits)}/{len(keywords)}"})
        print(f"Q: {question}\nA: {answer[:400]}\nTime: {elapsed:.2f}s | keywords: {len(hits)}/{len(keywords)}\n")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--label", default="unknown model", help="model name to print in the summary")
    parser.add_argument("--rag", action="store_true", help="add knowledge-base context to each question")
    parser.add_argument("--out", help="save results as JSON to this file")
    args = parser.parse_args()

    print(f"=== AgriLM Benchmark: {args.label} (RAG {'on' if args.rag else 'off'}) ===\n")
    results = run(args.rag)
    avg = sum(r["time_seconds"] for r in results) / len(results)
    print(f"=== Average response time: {avg:.2f}s ===")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"label": args.label, "rag": args.rag, "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
