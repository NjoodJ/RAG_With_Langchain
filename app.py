import argparse

from rag_chain import NewsRAG


EXAMPLE_QUESTIONS = [
    "ماهو الطقس في الرياض؟",
    "What is the summary of the discussion of cybersecurity issues at the Riyadh forum?",
]


def print_result(result):
    print(f"Q: {result['question']}")
    print(f"A: {result['answer']}")
    for source in result["sources"]:
        score = source["relevance_score"]
        score_text = f" (rerank {score:.2f})" if isinstance(score, float) else ""
        print(f"   [{source['number']}] {source['source']}{score_text}")
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?", default=None)
    ap.add_argument("--chat", action="store_true")
    args = ap.parse_args()

    print("=" * 60)
    print("  News RAG — LangChain · Cohere · Pinecone")
    print("=" * 60)

    rag = NewsRAG()

    if args.chat:
        while True:
            question = input("Question (empty to exit): ").strip()
            if not question:
                break
            print_result(rag.ask(question))
        return

    for question in [args.question] if args.question else EXAMPLE_QUESTIONS:
        print_result(rag.ask(question))


if __name__ == "__main__":
    main()
