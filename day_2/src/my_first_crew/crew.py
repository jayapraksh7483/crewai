from crewai import Agent, Task, Crew, Process, LLM
from crewai.project import CrewBase, agent, task, crew
from dotenv import load_dotenv
import os

load_dotenv()


@CrewBase
class BasicCrew:

    # -------------------
    # LLM
    # -------------------
    llm = LLM(
        model=os.getenv("MODEL"),
        api_key=os.getenv("GROQ_API_KEY"),
    )

    # -------------------
    # AGENT
    # -------------------
    @agent
    def chef_agent(self):
        return Agent(
            role="Healthy Chef",
            goal="Create healthy and tasty meal ideas",
            backstory="Expert chef specialized in low calorie foods",
            verbose=True,
            llm=self.llm
        )

    # -------------------
    # TASK
    # -------------------
    @task
    def cook_task(self):
        return Task(
            description="Suggest a healthy breakfast under 300 calories",
            expected_output="A breakfast recipe with ingredients and calories",
            agent=self.chef_agent()
        )

    # -------------------
    # CREW
    # -------------------
    @crew
    def crew(self):
        return Crew(
            agents=[self.chef_agent()],
            tasks=[self.cook_task()],
            process=Process.sequential,
            verbose=True
        )