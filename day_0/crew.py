from crewai import Agent, Task, Crew, Process, LLM
from dotenv import load_dotenv
import os

# ─────────────────────────────────────────────
# LOAD ENV VARIABLES
# ─────────────────────────────────────────────
load_dotenv()

# ─────────────────────────────────────────────
# LLM
# ─────────────────────────────────────────────
llm = LLM(
    model="groq/llama-3.1-8b-instant",
    api_key=os.getenv("GROQ_API_KEY")
)

# ─────────────────────────────────────────────
# AGENTS
# ─────────────────────────────────────────────

researcher = Agent(
    role="Senior Research Analyst",
    goal="Find accurate information about AI Agents",
    backstory="Expert researcher in AI and automation.",
    llm=llm,
    verbose=True
)

writer = Agent(
    role="Content Writer",
    goal="Write beginner friendly AI content",
    backstory="Professional technical content writer.",
    llm=llm,
    verbose=True
)

reviewer = Agent(
    role="Content Reviewer",
    goal="Review content quality and correctness",
    backstory="Expert editor and reviewer.",
    llm=llm,
    verbose=True
)

# ─────────────────────────────────────────────
# TASKS
# ─────────────────────────────────────────────

research_task = Task(
    description=(
        "Research about Artificial Intelligence Agents. "
        "Explain what they are, how they work, and "
        "their real-world use cases."
    ),
    expected_output="Detailed research notes about AI Agents",
    agent=researcher
)

writing_task = Task(
    description=(
        "Using the research notes, write a clean and "
        "beginner-friendly article about AI Agents."
    ),
    expected_output="Well-written article about AI Agents",
    agent=writer
)

review_task = Task(
    description=(
        "Review the article for correctness, grammar, "
        "and readability. Improve if needed."
    ),
    expected_output="Final reviewed article",
    agent=reviewer
)

# ─────────────────────────────────────────────
# CREW
# ─────────────────────────────────────────────

crew = Crew(
    agents=[researcher, writer, reviewer],
    tasks=[research_task, writing_task, review_task],
    process=Process.sequential,
    verbose=True
)

# ─────────────────────────────────────────────
# RUN CREW
# ─────────────────────────────────────────────

result = crew.kickoff()

print("\n" + "=" * 50)
print("FINAL OUTPUT")
print("=" * 50)
print(result)