from langchain_google_genai import ChatGoogleGenerativeAI
import os

def rewriter_agent(state):
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        temperature=0.7
    )
    weak_section = state["gap_analysis"].get("weak_sections", ["experience"])[0]
    prompt = f"""
    Rewrite the '{weak_section}' section of this resume to make it clear, concise, and professional.
    - Use headings to structure major topics.
    - Avoid excessive use of special characters (e.g., **bold** or *italics*).
    - Focus on achievements and technologies, describing them in a clean and readable format.
    - Be specific and avoid overcomplicated sentences.

    Original Resume:
    {state["resume_text"]}

    Return ONLY the rewritten section as plain text with clear sections and no unnecessary formatting.
    """
    response = llm.invoke(prompt)
    return {"rewritten_section": response.content.strip()}