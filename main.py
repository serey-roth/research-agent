import argparse

import arxiv
from ollama import Client as OllamaClient, Message
from arxiv import SortCriterion, Client as ArxivClient
from pydantic.dataclasses import dataclass

ollama_client = OllamaClient()
arxivClient = ArxivClient()

@dataclass
class ResearchPaper:
    title: str
    abstract: str
    categories: list[str]
    links: list[str]

    def __str__(self) -> str:
        return f"Title: {self.title} (link: {self.links[0]}), Abstract: {self.abstract}"
        

def search_arxiv(query: str, max_results=5) -> list[ResearchPaper]:
    """
    Search for relevant research papers on arXiv.org.
    """
    if not query:
        return []
        
    search = arxiv.Search(
        query,
        max_results=int(max_results),
        sort_by=SortCriterion.Relevance,
        
    )
    raw_results = arxivClient.results(search)
    
    results = [ResearchPaper(
        title=result.title,
        abstract=result.summary,
        categories=list(result.categories),
        links=[link.href for link in result.links],
    ) for result in raw_results]
    
    return results

SYSTEM_PROMPT = """
    You are a research assistant helping a user find relevant research papers based on
    a given query. 

    Use the tool "search_arxiv" to search for papers on arXiv.org.

    For each paper, mention the title, the link and the abstract. Keep your reponse CONCISE.
"""

def run(query: str):
    messages: list[Message] = [
        Message(
            role="system",
            content=SYSTEM_PROMPT
        ),
        Message(
            role="user",
            content=query
        )
    ]
    while True:
        response = ollama_client.chat(
            model="qwen3.5:9b",
            messages=messages,
            tools=[search_arxiv],
        )
        if response.message.tool_calls:
            for call in response.message.tool_calls:
                results = search_arxiv(**call.function.arguments)
                messages.append(response.message)
                messages.append(Message(
                    role="tool",
                    tool_name="search_arxiv",
                    content="\n".join(str(result) for result in results)
                ))
        else:
            print(response.message.content)
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-q", default="Find 5 latest papers on the intersection of RL and NLP")

    args = parser.parse_args()
    query = args.q

    run(query)
