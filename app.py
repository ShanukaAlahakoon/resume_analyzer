from typing import Dict,Any
import os
import fitz  # PyMuPDF
import streamlit as st
from PIL import Image
import pytesseract
from docx import Document
from dotenv import load_dotenv
from graph.resume_graph import build_resume_graph

load_dotenv()

st.set_page_config(
    page_title="Resume Analyzer",
    page_icon="🎯",
    layout="wide",
)


@st.cache_resource
def get_graph():
    """Build the LangGraph pipeline only once per Streamlit session."""
    return build_resume_graph()


def extract_text_from_pdf(uploaded_file) -> str:
    """Extract text from an uploaded PDF file."""
    file_bytes = uploaded_file.getvalue()
    with fitz.open(stream=file_bytes, filetype="pdf") as doc:
        return "\n".join(page.get_text() for page in doc)


def extract_text_from_image(uploaded_image) -> str:
    """Extract text from an uploaded image file using OCR."""
    img = Image.open(uploaded_image)
    return pytesseract.image_to_string(img)


def extract_text_from_docx(uploaded_file) -> str:
    """Extract text from an uploaded DOCX file."""
    doc = Document(uploaded_file)
    return "\n".join([para.text for para in doc.paragraphs])


def extract_text_from_uploaded_file(uploaded_file) -> str:
    """Handle file types: PDF, TXT, MD, JPG, PNG, DOCX."""
    if uploaded_file is None:
        return ""

    file_name = uploaded_file.name.lower()

    if file_name.endswith(".pdf"):
        return extract_text_from_pdf(uploaded_file)

    if file_name.endswith((".txt", ".md")):
        return uploaded_file.getvalue().decode("utf-8", errors="ignore")

    if file_name.endswith((".jpg", ".jpeg", ".png")):
        return extract_text_from_image(uploaded_file)

    if file_name.endswith(".docx"):
        return extract_text_from_docx(uploaded_file)

    raise ValueError("Unsupported file type. Please upload PDF, TXT, MD, JPG, PNG, or DOCX files.")


def run_resume_analysis(resume_text: str, job_description: str) -> Dict[str, Any]:
    """Run the existing LangGraph resume-review pipeline."""
    graph = get_graph()
    return graph.invoke(
        {
            "resume_text": resume_text,
            "job_description": job_description,
            "parsed_resume": {},
            "gap_analysis": {},
            "feedback": [],
            "rewritten_section": "",
        }
    )


def render_list(title: str, items, empty_text: str = "No data found"):
    st.subheader(title)
    if items:
        for item in items:
            st.markdown(f"- {item}")
    else:
        st.caption(empty_text)


def main():
    st.title("🎯 Multi-Agent Resume Analyzer")
    st.caption("Built with Streamlit + LangGraph + Gemini")

    if not os.getenv("GOOGLE_API_KEY"):
        st.error("GOOGLE_API_KEY is missing. Add it to your .env file before running the app.")
        st.stop()

    with st.sidebar:
        st.header("How it works")
        st.markdown(
            """
            1. Parser Agent extracts resume details  
            2. Gap Analyzer compares with the job description  
            3. Feedback Agent gives improvement tips  
            4. Rewriter Agent rewrites the weak section
            """
        )
        st.info("You can paste text or upload PDF/TXT/MD/DOCX/JPG/PNG files.")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📄 Resume")
        resume_file = st.file_uploader(
            "Upload resume file",
            type=["pdf", "txt", "md", "docx", "jpg", "jpeg", "png"],
            key="resume_file",
        )
        resume_text_input = st.text_area(
            "Or paste resume text",
            height=260,
            placeholder="Paste resume text here...",
        )

    with col2:
        st.subheader("💼 Job Description")
        jd_file = st.file_uploader(
            "Upload job description file (PDF, DOCX, JPG, PNG)",
            type=["pdf", "txt", "md", "docx", "jpg", "jpeg", "png"],
            key="jd_file",
        )
        jd_text_input = st.text_area(
            "Or paste job description text",
            height=260,
            placeholder="Paste job description here...",
        )

    analyze_clicked = st.button("🚀 Analyze Resume", type="primary", use_container_width=True)

    if analyze_clicked:
        try:
            resume_text = extract_text_from_uploaded_file(resume_file) if resume_file else resume_text_input
            job_description = extract_text_from_uploaded_file(jd_file) if jd_file else jd_text_input

            if not resume_text.strip():
                st.warning("Please provide resume text or upload a resume file.")
                st.stop()

            if not job_description.strip():
                st.warning("Please provide job description text or upload a job description file.")
                st.stop()

            with st.spinner("Running multi-agent pipeline..."):
                result = run_resume_analysis(resume_text, job_description)

            parsed = result.get("parsed_resume", {})
            gaps = result.get("gap_analysis", {})
            feedback = result.get("feedback", [])
            rewritten = result.get("rewritten_section", "")

            st.success("Analysis completed!")

            score = gaps.get("match_score", 0)
            st.metric("Overall Match Score", f"{score}%")
            st.progress(min(max(score, 0), 100) / 100)

            if gaps.get("score_reasoning"):
                st.info(gaps["score_reasoning"])

            tab1, tab2, tab3, tab4 = st.tabs(
                ["Agent 1: Parsed Resume", "Agent 2: Gap Analysis", "Agent 3: Feedback", "Agent 4: Rewrite"]
            )

            with tab1:
                st.subheader("Candidate Details")
                st.write(f"**Name:** {parsed.get('name', 'Not found')}")
                st.write(f"**Education:** {parsed.get('education', 'Not found')}")
                st.write(f"**Summary:** {parsed.get('summary', 'Not found')}")
                render_list("Skills", parsed.get("skills", []))
                st.subheader("Experience")
                experience = parsed.get("experience", [])
                if experience:
                    for exp in experience:
                        st.markdown(
                            f"- **{exp.get('role', 'Role not found')}** at "
                            f"{exp.get('company', 'Company not found')} "
                            f"({exp.get('duration', 'Duration not found')})"
                        )
                else:
                    st.caption("No experience found")

            with tab2:
                left, right = st.columns(2)
                with left:
                    render_list("✅ Matched Skills", gaps.get("matched_skills", []))
                    render_list("⚠️ Weak Sections", gaps.get("weak_sections", []))
                with right:
                    render_list("❌ Missing Skills", gaps.get("missing_skills", []))
                    render_list("🔑 Missing Keywords", gaps.get("missing_keywords", []))

                with st.expander("View full JSON result"):
                    st.json(gaps)

            with tab3:
                render_list("Improvement Tips", feedback)

            with tab4:
                st.subheader("Rewritten Section")
                st.text_area("Generated rewrite", rewritten, height=300)
                st.download_button(
                    "Download rewritten section",
                    data=rewritten,
                    file_name="rewritten_resume_section.txt",
                    mime="text/plain",
                )

        except Exception as exc:
            st.error(f"Something went wrong: {exc}")


if __name__ == "__main__":
    main()