from langchain_google_genai import ChatGoogleGenerativeAI
import os, json

def feedback_agent(state):
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        temperature=0.4
    )
    prompt = f"""
    Based on this gap analysis, give 4-5 specific actionable improvement tips
    for this resume. Return ONLY a JSON array of strings. No extra text.

    Gap Analysis:
    {json.dumps(state["gap_analysis"], indent=2)}
    """
    response = llm.invoke(prompt)
    text = response.content.strip().replace("```json", "").replace("```", "")
    feedback = json.loads(text)
    return {"feedback": feedback}