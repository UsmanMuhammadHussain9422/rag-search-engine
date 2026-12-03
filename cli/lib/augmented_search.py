from typing import Literal

from lib.reranker import RerankedSearchResult
from lib.search_utils import DEFAULT_K, DEFAULT_SEARCH_LIMIT, RESET, SearchResult, set_color
from .hybrid_search import HybridSearch, rrf_search_command

from llm.openrouter import openrouter
from openai.types.chat import ChatCompletionMessageParam, ChatCompletionUserMessageParam

def format_rrf_results(results: list[SearchResult]) -> list[str]:
    """Return one string per result with its full document, score, and ranks."""
    formatted_results: list[str] = []
    for index, result in enumerate(results, 1):
        formatted_results.append(
            f"{index}. Title: {result['title']}\n"
            f"Document: {result['document']}\n"
        )
    return formatted_results

def summarize_command(
    query: str,
    *,
    k: int = DEFAULT_K,
    limit: int = DEFAULT_SEARCH_LIMIT,
    enhance_type: Literal["spell", "rewrite", "expand"] | None = None,
    rerank_method: Literal["individual", "batch", "cross_encoder"] | None = None,
    verbose: bool = False
) -> str:

    rrf_search_result = rrf_search_command(query, k=k, limit=limit, enhance_type=enhance_type, rerank_method=rerank_method, verbose=verbose)

    results = rrf_search_result["results"]
    doc_map: dict[int, SearchResult] = {}
    docs = ""
    rrf_search_results_text = "Search Results:\n"
    for result in results:
        doc_id = result["id"]
        doc_map[doc_id] = result
        docs += f"{doc_id}: {result.get('title', '')} - {result.get('document', '')[:200]}\n"
        rrf_search_results_text += f"- {result.get('title', '')}\n"

    rrf_search_results_text.removesuffix('\n')

    if not rrf_search_results_text or rrf_search_results_text.isspace():
        return "No results found"

    prompt = f"""Provide information useful to the query below by synthesizing data from multiple search results in detail.

The goal is to provide comprehensive information so that users know what their options are.
Your response should be information-dense and concise, with several key pieces of information about the genre, plot, etc. of each movie.

This should be tailored to Webflyx users. Webflyx is a movie streaming service.

Query: {query}

Search results:
{docs}

Provide a comprehensive 3–4 sentence answer that combines information from multiple sources:"""

    rag_response = "LLM Summary:\n"

    llm = openrouter()
    prompts:list[ChatCompletionMessageParam] = []
    prompts.append(
        ChatCompletionUserMessageParam(content= prompt, role="user")
    )
    response = llm.trigger_prompt(prompts=prompts)
    if response and response.choices and response.choices[0] and response.choices[0].message and response.choices[0].message.content:
        rag_response += response.choices[0].message.content

    return f"{rrf_search_results_text}\n{rag_response}"

def rag_command(
    query: str,
    *,
    k: int = DEFAULT_K,
    limit: int = DEFAULT_SEARCH_LIMIT,
    enhance_type: Literal["spell", "rewrite", "expand"] | None = None,
    rerank_method: Literal["individual", "batch", "cross_encoder"] | None = None,
    verbose: bool = False
) -> str:

    rrf_search_result = rrf_search_command(query, k=k, limit=limit, enhance_type=enhance_type, rerank_method=rerank_method, verbose=verbose)

    results = rrf_search_result["results"]
    doc_map: dict[int, SearchResult] = {}
    docs = ""
    rrf_search_results_text = "Search Results:\n"
    for result in results:
        doc_id = result["id"]
        doc_map[doc_id] = result
        docs += f"{doc_id}: {result.get('title', '')} - {result.get('document', '')[:200]}\n"
        rrf_search_results_text += f"- {result.get('title', '')}\n"

    rrf_search_results_text.removesuffix('\n')

    if not rrf_search_results_text or rrf_search_results_text.isspace():
        return "No results found"

    prompt = f"""You are a RAG agent for Webflyx, a movie streaming service.
    Your task is to provide a natural-language answer to the user's query based on documents retrieved during search.
    Provide a comprehensive answer that addresses the user's query.

    If the query is regarding a movie remember to sort the movie by thier ratings aswell. 

    Query: {query}

    Documents:
    {docs}

    Answer:"""

    rag_response = "RAG Response:\n"

    llm = openrouter()
    prompts:list[ChatCompletionMessageParam] = []
    prompts.append(
        ChatCompletionUserMessageParam(content= prompt, role="user")
    )
    response = llm.trigger_prompt(prompts=prompts)
    if response and response.choices and response.choices[0] and response.choices[0].message and response.choices[0].message.content:
        rag_response += response.choices[0].message.content

    return f"{rrf_search_results_text}\n{rag_response}"

def citations_command(query: str,
    *,
    k: int = DEFAULT_K,
    limit: int = DEFAULT_SEARCH_LIMIT,
    enhance_type: Literal["spell", "rewrite", "expand"] | None = None,
    rerank_method: Literal["individual", "batch", "cross_encoder"] | None = None,
    verbose: bool = False) -> str:
    results = rrf_search_command(query, k=k, limit=limit, enhance_type=enhance_type, rerank_method=rerank_method, verbose=verbose)["results"]

    context = ""
    rrf_search_results_text = "Search Results:\n"

    for id, result in enumerate(results, start=1):
        context += f"[{id}]: {result['title']}; {result['document']}\n\n"
        rrf_search_results_text += f"[{id}] {result.get('title', '')}\n"

    prompt = f"""Answer the query below and give information based on the provided documents.

    The answer should be tailored to users of Webflyx, a movie streaming service.
    If not enough information is available to provide a good answer, say so, but give the best answer possible while citing the sources available.

    Query: {query}

    Documents:
    {context}

    Instructions:
    - Provide a comprehensive answer that addresses the query
    - Cite sources in the format [1], [2], etc. when referencing information
    - If sources disagree, mention the different viewpoints
    - If the answer isn't in the provided documents, say "I don't have enough information"
    - Be direct and informative

    Answer:"""

    citations_rag_response = "RAG Response:\n"

    llm = openrouter()
    prompts:list[ChatCompletionMessageParam] = []
    prompts.append(
        ChatCompletionUserMessageParam(content= prompt, role="user")
    )
    response = llm.trigger_prompt(prompts=prompts)
    if response and response.choices and response.choices[0] and response.choices[0].message and response.choices[0].message.content:
        citations_rag_response += response.choices[0].message.content

    return f"{rrf_search_results_text}\n{citations_rag_response}"

def question_answer_command(question: str,
    *,
    k: int = DEFAULT_K,
    limit: int = DEFAULT_SEARCH_LIMIT,
    enhance_type: Literal["spell", "rewrite", "expand"] | None = None,
    rerank_method: Literal["individual", "batch", "cross_encoder"] | None = None,
    verbose: bool = False) -> str:
    results = rrf_search_command(question, k=k, limit=limit, enhance_type=enhance_type, rerank_method=rerank_method, verbose=verbose)["results"]
    
    context = ""
    rrf_search_results_text = "Search Results:\n"

    for priority, result in enumerate(results, start=1):
        context += f"[{id}]: {result['title']}; {result['document']}\n\n"
        rrf_search_results_text += f"{priority} {result.get('title', '')}\n"

    prompt = f"""Answer the user's question based on the provided movies that are available on Webflyx, a streaming service.

    Question: {question}

    Documents:
    {context}

    Instructions:
    - Answer questions directly and concisely
    - Be casual and conversational
    - Don't be cringe or hype-y
    - Talk like a normal person would in a chat conversation

    Answer:"""

    answer = "RAG Response:\n"

    llm = openrouter()
    prompts:list[ChatCompletionMessageParam] = []
    prompts.append(
        ChatCompletionUserMessageParam(content= prompt, role="user")
    )
    response = llm.trigger_prompt(prompts=prompts)
    if response and response.choices and response.choices[0] and response.choices[0].message and response.choices[0].message.content:
        answer += response.choices[0].message.content

    return f"{rrf_search_results_text}\n{answer}"