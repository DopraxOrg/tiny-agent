import os
from litellm import completion
from duckduckgo_search import DDGS

def web_search(query):
    with DDGS() as ddgs:
        results = [r['body'] for r in ddgs.text(query, max_results=3)]
    return "\n".join(results)

def run_agent(user_prompt):
    # First, search the web for context
    search_results = web_search(user_prompt)

    # Then send the results + prompt to the LLM
    augmented_prompt = f"User question: {user_prompt}\n\nWeb search results:\n{search_results}\n\nPlease summarize."

    response = completion(
        model="gpt-4o-mini",
        messages=[{"content": augmented_prompt, "role": "user"}]
    )
    return response.choices[0].message.content

if __name__ == "__main__":
    print(run_agent("Summarize the latest tech news about Doprax Cloud."))