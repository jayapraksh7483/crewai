from pathlib import Path
import os
from crewai import Agent, Task, Crew, LLM
from crewai.knowledge.source.pdf_knowledge_source import PDFKnowledgeSource
from crewai.knowledge.knowledge_config import KnowledgeConfig
from crewai_core.paths import db_storage_path
from crewai.events import KnowledgeRetrievalStartedEvent, KnowledgeRetrievalCompletedEvent, BaseEventListener

os.environ["CREWAI_STORAGE_DIR"] = str(Path(__file__).resolve().parent / "knowledge_storage")

knowledge_path = os.path.join(db_storage_path(), "knowledge")
print(f"📦 Knowledge storage: {knowledge_path}")

# ✅ Fix 1: use 'source' instead of 'event.agent'
class KnowledgeMonitor(BaseEventListener):
    def setup_listeners(self, crewai_event_bus):
        @crewai_event_bus.on(KnowledgeRetrievalStartedEvent)
        def on_started(source, event):
            print(f"🔍 Retrieving knowledge...")

        @crewai_event_bus.on(KnowledgeRetrievalCompletedEvent)
        def on_completed(source, event):
            print(f"✅ Query: '{event.query}' → {len(event.retrieved_knowledge)} chunks retrieved")

knowledge_monitor = KnowledgeMonitor()

BASE_DIR = Path(__file__).resolve().parent
pdf_files = [f.name for f in (BASE_DIR / "knowledge").glob("*.pdf")]
if not pdf_files:
    raise Exception("❌ No PDF files found in ./knowledge folder")
print(f"📄 PDFs Found: {pdf_files}")

pdf_source = PDFKnowledgeSource(file_paths=pdf_files, collection_name="pdf_knowledge")

llm = LLM(model="groq/llama-3.3-70b-versatile", api_key=os.getenv("GROQ_API_KEY"))

embedder_config = {"provider": "sentence-transformer", "config": {"model_name": "all-MiniLM-L6-v2"}}

knowledge_config = KnowledgeConfig(results_limit=10, score_threshold=0.5)

agent = Agent(
    role="PDF Knowledge Assistant",
    goal="Answer ONLY from the PDF documents. Refuse anything not in the docs.",
    backstory=(
        "You are a strict document reader. You have NO general knowledge. "
        "You ONLY read and answer from the provided PDF documents. "
        "If the answer is not explicitly stated in the PDFs, you MUST say: "
        "'I don't have that information in the provided documents.' "
        "Never guess, infer, or use outside knowledge under any circumstance."
    ),
    llm=llm,
    verbose=False,
    knowledge_sources=[pdf_source],
    knowledge_config=knowledge_config,
    embedder=embedder_config
)

print("\n📚 READY — Ask questions from PDFs\nType 'exit' to stop\n")

while True:
    question = input("❓ Your Question: ")
    if question.lower() in ["exit", "quit"]:
        print("👋 Exiting...")
        break

    # ✅ Fix 3: stronger task prompt to prevent outside knowledge
    task = Task(
        description=(
            "You MUST answer using ONLY the content retrieved from the PDF documents.\n"
            "DO NOT use any prior knowledge, assumptions, or external information.\n"
            "If the answer cannot be found in the PDFs, respond EXACTLY with:\n"
            "'I don't have that information in the provided documents.'\n\n"
            f"Question: {question}"
        ),
        expected_output="Answer found strictly within the PDF documents, or a clear statement that the info is not available.",
        agent=agent
    )

    crew = Crew(agents=[agent], tasks=[task], verbose=False, embedder=embedder_config)

    result = crew.kickoff()

    # ✅ Fix 2: wrap reset in try/except — collection may not exist after first reset
    try:
        crew.reset_memories(command_type='agent_knowledge')
    except Exception:
        pass
    try:
        crew.reset_memories(command_type='knowledge')
    except Exception:
        pass

    if hasattr(agent, 'knowledge') and agent.knowledge:
        print(f"🗂  Collection: {agent.knowledge.storage.collection_name} | Sources: {len(agent.knowledge.sources)}")

    print("\n💡 Answer:")
    print(result)
    print("\n" + "-" * 60 + "\n")