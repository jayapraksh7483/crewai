from crewai import Crew, Process

from day2.agents.agent import   writer_agent 
from day2.tasks.task import  explain_task


class MyCrew:

    def build(self) -> Crew:
        return Crew(
            agents=[ writer_agent],
            tasks=[ explain_task],
            process=Process.sequential,
            verbose=True
        )