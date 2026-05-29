import asyncio, os
from pydantic import BaseModel
from dotenv import load_dotenv
from crewai import Agent, Crew, Task, LLM
from crewai.flow.flow import Flow, start, listen, router
from crewai.flow.persistence import SQLiteFlowPersistence, persist
from crewai.flow.human_feedback import human_feedback, HumanFeedbackResult

load_dotenv()

llm = LLM(model="groq/llama-3.1-8b-instant", api_key=os.getenv("GROQ_API_KEY"))

# ── STATE ──────────────────────────────────────────
class ApplicationState(BaseModel):
    id: str = ""
    candidate_name: str = ""
    resume: str = ""
    job_role: str = ""
    screening_result: str = ""
    interview_questions: str = ""
    final_decision: str = ""
    score: int = 0

# ── FLOW ───────────────────────────────────────────
@persist(SQLiteFlowPersistence(db_path="hiring.db"))
class HiringFlow(Flow[ApplicationState]):

    # ── 1. START ───────────────────────────────────
    @start()
    def receive_application(self):
        print(f"\n📄 Application Received: {self.state.candidate_name}")
        print(f"Role: {self.state.job_role}")

    # ── 2. SCREENING CREW ──────────────────────────
    @listen(receive_application)
    def screen_resume(self):

        # agents
        parser = Agent(
            role="Resume Parser",
            goal="Extract key skills, experience, education from resume",
            backstory="Expert at reading and structuring resumes.",
            llm=llm
        )

        scorer = Agent(
            role="Resume Scorer",
            goal="Score candidate fit for the job role out of 100",
            backstory="Senior recruiter who scores candidate-job match.",
            llm=llm
        )

        # tasks
        parse_task = Task(
            description=f"Parse this resume and extract key info:\n{self.state.resume}",
            expected_output="Structured summary: skills, experience, education",
            agent=parser
        )

        score_task = Task(
            description=f"Score this candidate for role: {self.state.job_role}\n"
                        f"Use parsed resume from previous task. Score out of 100.",
            expected_output="Score (integer) and 2-line justification",
            agent=scorer,
            context=[parse_task]
        )

        # crew
        screening_crew = Crew(
            agents=[parser, scorer],
            tasks=[parse_task, score_task],
            verbose=True
        )

        result = screening_crew.kickoff()

        self.state.screening_result = str(result)

        # extract score (simple parse)
        for word in str(result).split():
            if word.isdigit() and 0 < int(word) <= 100:
                self.state.score = int(word)
                break

        print(f"\n📊 Screening Done | Score: {self.state.score}/100")

    # ── 3. ROUTE BY SCORE ──────────────────────────
    @router(screen_resume)
    def route_by_score(self):
        if self.state.score >= 75:
            return "strong_candidate"
        elif self.state.score >= 50:
            return "maybe_candidate"
        return "reject"

    # ── 4A. STRONG → INTERVIEW PREP CREW ──────────
    @listen("strong_candidate")
    def prepare_interview(self):

        interviewer = Agent(
            role="Technical Interviewer",
            goal="Prepare role-specific interview questions",
            backstory="10 years of conducting technical interviews at top firms.",
            llm=llm
        )

        hr = Agent(
            role="HR Interviewer",
            goal="Prepare behavioral and cultural fit questions",
            backstory="HR specialist focused on team culture and values.",
            llm=llm
        )

        tech_task = Task(
            description=f"Write 5 technical interview questions for {self.state.job_role}. "
                        f"Candidate profile:\n{self.state.screening_result}",
            expected_output="5 numbered technical questions",
            agent=interviewer
        )

        hr_task = Task(
            description=f"Write 3 behavioral interview questions for this candidate.",
            expected_output="3 numbered behavioral questions",
            agent=hr
        )

        interview_crew = Crew(
            agents=[interviewer, hr],
            tasks=[tech_task, hr_task],
            verbose=True
        )

        result = interview_crew.kickoff()
        self.state.interview_questions = str(result)

        print(f"\n🎯 Interview Questions Ready")

    # ── 5. HUMAN REVIEW BEFORE FINAL CALL ─────────
    @listen(prepare_interview)
    @human_feedback(
        message="Review candidate screening & interview questions. Proceed?",
        emit=["hire", "reject"],
        llm="groq/llama-3.1-8b-instant",
        default_outcome="reject",
    )
    def hr_final_review(self):
        return (
            f"Candidate: {self.state.candidate_name}\n"
            f"Score: {self.state.score}/100\n"
            f"Screening: {self.state.screening_result}\n"
            f"Interview Qs: {self.state.interview_questions}"
        )

    # ── 6A. HIRE ───────────────────────────────────
    @listen("hire")
    def send_offer(self, result: HumanFeedbackResult):
        self.state.final_decision = "Hired"
        print(f"\n✅ Offer Sent to {self.state.candidate_name}")
        print(f"HR Notes: {result.feedback}")

    # ── 6B. REJECT (from HR or low score) ─────────
    @listen("reject")
    def send_rejection(self, result: HumanFeedbackResult = None):
        self.state.final_decision = "Rejected"
        print(f"\n❌ Rejection Sent to {self.state.candidate_name}")

    # ── 4B. MAYBE → WAITLIST CREW ─────────────────
    @listen("maybe_candidate")
    def waitlist_review(self):

        analyst = Agent(
            role="Talent Analyst",
            goal="Decide if borderline candidates should be waitlisted",
            backstory="Specialist in identifying hidden potential in candidates.",
            llm=llm
        )

        task = Task(
            description=f"Review this borderline candidate for {self.state.job_role}:\n"
                        f"{self.state.screening_result}\n"
                        f"Recommend: waitlist or reject, with reason.",
            expected_output="Decision (waitlist/reject) and 2-line reason",
            agent=analyst
        )

        crew = Crew(agents=[analyst], tasks=[task], verbose=True)
        result = crew.kickoff()

        self.state.final_decision = "Waitlisted" if "waitlist" in str(result).lower() else "Rejected"
        print(f"\n⏳ Borderline Decision: {self.state.final_decision}")

    # ── 7. FINISH ──────────────────────────────────
    @listen(send_offer)
    @listen(send_rejection)
    @listen(waitlist_review)
    def finish(self):
        print(f"\n🏁 Hiring Flow Complete")
        print(f"Candidate : {self.state.candidate_name}")
        print(f"Score     : {self.state.score}/100")
        print(f"Decision  : {self.state.final_decision}")

# ── RUN ────────────────────────────────────────────
async def main():
    flow = HiringFlow()
    await flow.kickoff_async(inputs={
        "candidate_name": "Priya Sharma",
        "job_role": "Senior Python Developer",
        "resume": """
            5 years Python, FastAPI, PostgreSQL.
            Built microservices at Swiggy.
            B.Tech CSE, IIT Hyderabad.
            Led team of 4 engineers.
        """
    })

if __name__ == "__main__":
    asyncio.run(main())