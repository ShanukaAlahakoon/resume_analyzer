from typing import TypedDict, List

class ResumeState(TypedDict):
    resume_text: str
    job_description: str
    parsed_resume: dict
    gap_analysis: dict
    feedback: List[str]
    rewritten_section: str