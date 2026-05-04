from langgraph.graph import StateGraph, END
from state.schema import ResumeState
from agents.parser import parser_agent
from agents.gap_analyzer import gap_analyzer_agent
from agents.feedback import feedback_agent
from agents.rewriter import rewriter_agent

def build_resume_graph():
    graph = StateGraph(ResumeState)

    graph.add_node("parser", parser_agent)
    graph.add_node("gap_analyzer", gap_analyzer_agent)
    graph.add_node("feedback", feedback_agent)
    graph.add_node("rewriter", rewriter_agent)

    graph.set_entry_point("parser")
    graph.add_edge("parser", "gap_analyzer")
    graph.add_edge("gap_analyzer", "feedback")
    graph.add_edge("feedback", "rewriter")
    graph.add_edge("rewriter", END)

    return graph.compile()