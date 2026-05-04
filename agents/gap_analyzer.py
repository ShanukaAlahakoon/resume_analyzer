from langchain_google_genai import ChatGoogleGenerativeAI
import os, json

def gap_analyzer_agent(state):
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        temperature=0.3
    )
    prompt = f"""
    You are an experienced HR recruiter. Compare this resume against the job description.
    Be REALISTIC and FAIR with the match score. Use these guidelines:

    Match Score Guidelines:
    - 80-100%: Candidate meets almost all requirements, strong fit
    - 60-79%:  Candidate meets most requirements, good fit with minor gaps
    - 40-59%:  Candidate meets some requirements, moderate fit
    - 20-39%:  Candidate meets few requirements, weak fit
    - 0-19%:   Candidate meets very few requirements, poor fit

    Important scoring rules:
    - If the candidate has the core/primary skills, score should be at least 50%
    - Transferable skills should count positively
    - Partial experience should count (e.g. exposure to a tool counts as partial match)
    - Do NOT penalize heavily for missing nice-to-have skills
    - Consider years of experience, education, and overall profile holistically

    Return ONLY valid JSON with these exact keys:
    - matched_skills (list of strings)
    - missing_skills (list of strings)
    - weak_sections (list of strings)
    - missing_keywords (list of strings)
    - match_score (integer 0-100, be fair and realistic)
    - score_reasoning (string, one sentence explaining the score)

    Resume Skills: {state["parsed_resume"].get("skills", [])}
    Experience: {state["parsed_resume"].get("experience", [])}
    Education: {state["parsed_resume"].get("education", "")}
    Summary: {state["parsed_resume"].get("summary", "")}

    Job Description:
    {state["job_description"]}
    """
    response = llm.invoke(prompt)
    text = response.content.strip().replace("```json", "").replace("```", "")
    gaps = json.loads(text)
    return {"gap_analysis": gaps}