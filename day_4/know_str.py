from crewai import Agent, Task, Crew, Process, LLM
from crewai.knowledge.source.string_knowledge_source import StringKnowledgeSource
from dotenv import load_dotenv
import os

load_dotenv()

embedder_config = {
    "provider": "sentence-transformer",
    "config": {"model_name": "all-MiniLM-L6-v2"}  # ← correct!
}

content = """
User's name is John.
He is 30 years old.
He lives in San Francisco.
"""

# ── pass embedder_config directly on the source ──
string_source = StringKnowledgeSource(
    content=content,
    embedder_config=embedder_config   # ← KEY FIX
)

llm = LLM(
    model="groq/llama-3.1-8b-instant",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0
)

agent = Agent(
    role="About User",
    goal="Answer questions about the user",
    backstory="You know everything about the user.",
    verbose=True,
    llm=llm
)

task = Task(
    description="Answer this question: {question}",
    expected_output="Correct answer",
    agent=agent
)

crew = Crew(
    agents=[agent],
    tasks=[task],
    process=Process.sequential,
    knowledge_sources=[string_source],
    embedder=embedder_config,
    verbose=True
)

result = crew.kickoff(
    inputs={"question": "Where does John live and how old is he?"}
)

print("\nFINAL ANSWER:\n")
print(result)