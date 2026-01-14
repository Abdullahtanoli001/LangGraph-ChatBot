from langchain_core.tools import tool
from duckduckgo_search import DDGS

@tool
def calculator(expression: str) -> str:
    """
    Calculate mathematical expressions.
    Example: calculator("2+2") or calculator("10*5")
    """
    try:
        result = eval(expression, {"__builtins__": {}}, {})
        return f"Result: {result}"
    except Exception as e:
        return f"Error: {str(e)}"

@tool
def search_duckduckgo(query: str) -> str:
    """
    Search the web using DuckDuckGo.
    Returns top 3 search results with titles and snippets.
    """
    try:
        ddgs = DDGS()
        results = list(ddgs.text(query, max_results=3))
        
        if not results:
            return "No results found."
        
        output = []
        for i, result in enumerate(results, 1):
            title = result.get('title', 'No title')
            body = result.get('body', 'No description')
            link = result.get('href', '')
            
            output.append(f"{i}. {title}\n{body}\nSource: {link}\n")
        
        return "\n".join(output)
    
    except Exception as e:
        return f"Search error: {str(e)}"