from crewai import Agent
 
writer_agent = Agent(
    role=" Writer",
    goal="Write clear explanations",
    backstory="Expert in simplifying  topics",
    verbose=True
)

 