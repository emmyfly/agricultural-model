"""AgriLM terminal chat."""
import re

import config
import llm
from preprocessor import preprocess
from rag import get_context

SYSTEM = config.load_system_prompt()


def extract_suggestions(answer):
    """Pick out follow-up suggestions written as '>> 1. ...' lines."""
    suggestions = []
    for line in answer.split("\n"):
        match = re.match(r">>\s*(\d+)\.\s*(.+)", line.strip())
        if match:
            suggestions.append(match.group(2).strip())
    return suggestions


def ask(question, history):
    question = preprocess(question)
    context = get_context(question)
    enriched = f"{context}\n\n{question}" if context else question
    answer = llm.chat(llm.build_messages(SYSTEM, history, enriched))
    history.extend([{"role": "user", "content": question}, {"role": "assistant", "content": answer}])
    return answer


def main():
    history = []
    last_suggestions = []
    print("=" * 50)
    print("  AgriLM - Nigerian Agricultural Advisor")
    print("  Offline AI · No Internet Required")
    print("  Type 'quit' to exit | 'clear' to reset")
    print("  Type a number to select a suggested question")
    print("=" * 50)

    while True:
        try:
            question = input("\nFarmer: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye! Happy farming!")
            break
        if question.lower() in ("quit", "exit", "q"):
            print("Goodbye! Happy farming!")
            break
        if question.lower() == "clear":
            history.clear()
            last_suggestions = []
            print("Conversation cleared.")
            continue
        if not question:
            continue
        if question.isdigit() and last_suggestions:
            idx = int(question) - 1
            if not 0 <= idx < len(last_suggestions):
                print("Invalid selection. Ask your question directly.")
                continue
            question = last_suggestions[idx]
            print(f"  >> {question}")

        try:
            answer = ask(question, history)
        except llm.LLMError as e:
            print(f"\n[Error] {e}\nMake sure llama-server is running (./start.sh).")
            continue
        print("\nAgriLM:", answer)
        last_suggestions = extract_suggestions(answer)


if __name__ == "__main__":
    main()
