from langchain_google_genai import ChatGoogleGenerativeAI
import os, json

def parser_agent(state):
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        temperature=0.3
    )
    prompt = f"""
    Extract structured information from this resume.
    Return ONLY valid JSON with these exact keys:
    - name (string)
    - skills (list of strings)
    - experience (list of objects with role, company, duration)
    - education (string)
    - summary (string)

    Resume:
    {state["resume_text"]}
    """
    response = llm.invoke(prompt)
    text = response.content.strip().replace("```json", "").replace("```", "")
    parsed = json.loads(text)
    return {"parsed_resume": parsed}