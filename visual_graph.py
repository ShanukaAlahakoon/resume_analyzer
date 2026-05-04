from dotenv import load_dotenv
load_dotenv()

from graph.resume_graph import build_resume_graph

graph = build_resume_graph()

# ── Option 1: Print ASCII graph in terminal ──
print(graph.get_graph().draw_ascii())

# ── Option 2: Save as PNG image ──
png_bytes = graph.get_graph().draw_mermaid_png()
with open("agent_graph.png", "wb") as f:
    f.write(png_bytes)

print("\n✅ Graph saved as agent_graph.png")