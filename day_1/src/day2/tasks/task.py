from crewai import Task
from day2.agents.agent import   writer_agent 

 
explain_task = Task(
    description="Explain the written about: {topic} in simple terms",
    expected_output="Simple, beginner-friendly explanation",
    agent=writer_agent,
     
)

 