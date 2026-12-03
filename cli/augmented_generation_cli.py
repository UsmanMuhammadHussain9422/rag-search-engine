import argparse
from lib.search_utils import DEFAULT_K, DEFAULT_SEARCH_LIMIT
from lib.augmented_search import rag_command, summarize_command, citations_command, question_answer_command


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrieval Augmented Generation CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    rag_parser = subparsers.add_parser(
        "rag", help="Perform RAG (search + generate answer)"
    )
    rag_parser.add_argument("query", type=str, help="Search query for RAG")
    rag_parser.add_argument("--k", type=float, default=DEFAULT_K, help="Constant to controls how much more weight we give to higher-ranked results vs. lower-ranked ones")
    rag_parser.add_argument("--limit", type=int, default=DEFAULT_SEARCH_LIMIT, help="Limit for the search results")
    rag_parser.add_argument("--enhance", type=str, choices=["spell", "rewrite", "expand"], help="Enhances the user query.")
    rag_parser.add_argument("--rerank-method", type=str, choices=["individual", "batch", "cross_encoder"], help="Re-ranking method")
    rag_parser.add_argument("--verbose", action="store_true", help="Prints out results on the console")

    summarize_parser = subparsers.add_parser(
        "summarize", help="Perform RAG (search + generate answer + summarize for user.)"
    )
    summarize_parser.add_argument("query", type=str, help="Search query for RAG")
    summarize_parser.add_argument("--k", type=float, default=DEFAULT_K, help="Constant to controls how much more weight we give to higher-ranked results vs. lower-ranked ones")
    summarize_parser.add_argument("--limit", type=int, default=DEFAULT_SEARCH_LIMIT, help="Limit for the search results")
    summarize_parser.add_argument("--enhance", type=str, choices=["spell", "rewrite", "expand"], help="Enhances the user query.")
    summarize_parser.add_argument("--rerank-method", type=str, choices=["individual", "batch", "cross_encoder"], help="Re-ranking method")
    summarize_parser.add_argument("--verbose", action="store_true", help="Prints out results on the console")

    citations_parser = subparsers.add_parser("citations", help="Generates Citations for the results summarized by an llm.")
    citations_parser.add_argument("query", type=str, help="Search query")
    citations_parser.add_argument("--limit", type=int, default=DEFAULT_SEARCH_LIMIT, help="Limit for the search results")
    citations_parser.add_argument("--k", type=float, default=DEFAULT_K, help="Constant to controls how much more weight we give to higher-ranked results vs. lower-ranked ones")
    citations_parser.add_argument("--enhance", type=str, choices=["spell", "rewrite", "expand"], help="Enhances the user query.")
    citations_parser.add_argument("--rerank-method", type=str, choices=["individual", "batch", "cross_encoder"], help="Re-ranking method")
    citations_parser.add_argument("--verbose", action="store_true", help="Prints out results on the console")

    question_parser = subparsers.add_parser("question", help="Answers questions using an llm.")
    question_parser.add_argument("question", type=str, help="Questions")
    question_parser.add_argument("--limit", type=int, default=DEFAULT_SEARCH_LIMIT, help="Limit for the search results")
    question_parser.add_argument("--k", type=float, default=DEFAULT_K, help="Constant to controls how much more weight we give to higher-ranked results vs. lower-ranked ones")
    question_parser.add_argument("--enhance", type=str, choices=["spell", "rewrite", "expand"], help="Enhances the user query.")
    question_parser.add_argument("--rerank-method", type=str, choices=["individual", "batch", "cross_encoder"], help="Re-ranking method")
    question_parser.add_argument("--verbose", action="store_true", help="Prints out results on the console")

    args = parser.parse_args()

    match args.command:
        case "rag":
            response_text = rag_command(args.query, k=args.k, limit=args.limit, enhance_type=args.enhance, rerank_method=args.rerank_method, verbose=args.verbose)
            print(response_text)
        case "summarize":
            response_text = summarize_command(args.query, k=args.k, limit=args.limit, enhance_type=args.enhance, rerank_method=args.rerank_method, verbose=args.verbose)
            print(response_text)
        case "citations":
            response_text = citations_command(args.query, k=args.k, limit=args.limit, enhance_type=args.enhance, rerank_method=args.rerank_method, verbose=args.verbose)
            print(response_text)
        case "question":
            response_text = question_answer_command(args.question, k=args.k, limit=args.limit, enhance_type=args.enhance, rerank_method=args.rerank_method, verbose=args.verbose)
            print(response_text)
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()