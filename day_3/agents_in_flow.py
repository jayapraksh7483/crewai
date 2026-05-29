import asyncio
import os
from pydantic import BaseModel
from dotenv import load_dotenv

from crewai import Agent, LLM
from crewai.flow.flow import Flow, start, listen, router
from crewai.flow.persistence import SQLiteFlowPersistence, persist
from crewai.flow.human_feedback import human_feedback, HumanFeedbackResult

load_dotenv()

# ─────────────────────────────
# LLM
# ─────────────────────────────
llm = LLM(
    model="groq/llama-3.1-8b-instant",
    api_key=os.getenv("GROQ_API_KEY")
)

# ─────────────────────────────
# STATE (shared memory of workflow)
# ─────────────────────────────
class TicketState(BaseModel):
    id: str = ""
    ticket: str = ""

    category: str = ""
    priority: str = ""

    draft_reply: str = ""
    final_reply: str = ""


# ─────────────────────────────
# FLOW (execution graph)
# ─────────────────────────────
@persist(SQLiteFlowPersistence(db_path="tickets.db"))
class SupportTicketFlow(Flow[TicketState]):

    # ─────────────────────────
    # STEP 1: ENTRY POINT
    # ─────────────────────────
    @start()
    def receive_ticket(self):
        """
        Entry point of the workflow.
        Only receives and logs ticket.
        """
        print("\n📩 New Ticket Received")
        print(self.state.ticket)


    # ─────────────────────────
    # STEP 2: CLASSIFICATION
    # ─────────────────────────
    @listen(receive_ticket)
    async def classify_ticket(self):
        """
        AI classifies:
        - category (billing/technical/general)
        - priority (high/medium/low)
        """

        agent = Agent(
            role="Classifier",
            goal="Classify support tickets correctly",
            backstory="Expert triage assistant",
            llm=llm
        )

        result = await agent.kickoff_async(
            f"""
            Analyze this support ticket:

            Ticket:
            {self.state.ticket}

            Return format:
            category = billing / technical / general
            priority = high / medium / low
            """
        )

        text = str(result)

        # ── simple parsing (kept same logic as your code)
        self.state.category = (
            "billing" if "billing" in text else
            "technical" if "technical" in text else
            "general"
        )

        self.state.priority = (
            "high" if "high" in text else
            "medium" if "medium" in text else
            "low"
        )

        print(f"\n🏷 Category: {self.state.category}")
        print(f"⚡ Priority: {self.state.priority}")


    # ─────────────────────────
    # STEP 3: ROUTING DECISION
    # ─────────────────────────
    @router(classify_ticket)
    def route_ticket(self):
        """
        Decides which path the flow should take.
        """

        if self.state.priority == "high":
            return "escalate"
        else:
            return "auto_reply"


    # ─────────────────────────
    # HIGH PRIORITY PATH
    # ─────────────────────────
    @listen("escalate")
    async def draft_for_escalation(self):
        """
        Create draft reply for manager review.
        """

        agent = Agent(
            role="Senior Support Agent",
            goal="Write professional empathetic replies",
            backstory="10+ years enterprise support experience",
            llm=llm
        )

        result = await agent.kickoff_async(
            f"""
            Write a professional customer support reply:

            Category: {self.state.category}
            Ticket: {self.state.ticket}
            """
        )

        self.state.draft_reply = str(result)

        print("\n📝 Draft generated for manager review")


    # ─────────────────────────
    # HUMAN FEEDBACK NODE
    # ─────────────────────────
    @listen(draft_for_escalation)
    @human_feedback(
        message="Review this support reply:",
        emit=["approved", "revise"],
        llm="groq/llama-3.1-8b-instant",
        default_outcome="revise",
    )
    def manager_review(self):
        """
        Sends draft to human (manager) for approval.
        """
        return self.state.draft_reply


    # ─────────────────────────
    # APPROVED PATH
    # ─────────────────────────
    @listen("approved")
    def send_approved_reply(self, result: HumanFeedbackResult):
        """
        Manager approved → send final reply as-is
        """

        self.state.final_reply = self.state.draft_reply

        print("\n✅ APPROVED REPLY SENT")
        print(self.state.final_reply)


    # ─────────────────────────
    # REVISE PATH
    # ─────────────────────────
    @listen("revise")
    def send_revised_reply(self, result: HumanFeedbackResult):
        """
        Manager requested changes → attach feedback
        """

        self.state.final_reply = (
            f"[Revised based on feedback: {result.feedback}]\n"
            f"{self.state.draft_reply}"
        )

        print("\n✏️ REVISED REPLY SENT")
        print(self.state.final_reply)


    # ─────────────────────────
    # LOW/MEDIUM PRIORITY PATH
    # ─────────────────────────
    @listen("auto_reply")
    async def auto_reply(self):
        """
        Direct AI response without human involvement
        """

        agent = Agent(
            role="Support Bot",
            goal="Handle routine support tickets",
            backstory="Automated customer support assistant",
            llm=llm
        )

        result = await agent.kickoff_async(
            f"""
            Reply to this support ticket:

            {self.state.ticket}
            """
        )

        self.state.final_reply = str(result)

        print("\n🤖 AUTO REPLY SENT")
        print(self.state.final_reply)


# ─────────────────────────────
# RUNNER
# ─────────────────────────────
async def main():
    flow = SupportTicketFlow()

    await flow.kickoff_async(
        inputs={
            "ticket": " My internet has been down for 3 days! Please fix this ASAP!"
        }
    )


if __name__ == "__main__":
    asyncio.run(main())