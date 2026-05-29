from crewai.flow.flow import (
    Flow,
    start,
    listen,
    router,
    and_,
    or_
)
import uuid
from crewai.flow.persistence import SQLiteFlowPersistence

from crewai.flow.human_feedback import (
    human_feedback,
    HumanFeedbackResult
)

from crewai.flow.persistence import persist

from pydantic import BaseModel


# ─────────────────────────────
# STATE
# ─────────────────────────────
class LoanState(BaseModel):

    # persistence id
    id: str = ""

    applicant_name: str = ""

    income_score: int = 0
    credit_score: int = 0
    fraud_score: int = 0

    risk_score: int = 0

    status: str = ""


# ─────────────────────────────
# FLOW WITH PERSISTENCE
# ─────────────────────────────
@persist()
class LoanApprovalFlow(Flow[LoanState]):

    # ─────────────────────────
    # 1. START
    # ─────────────────────────
    @start()
    def receive_application(self):

        self.state.applicant_name = "Ravi Kumar"

        print("\n📄 Loan Application Received")
        print("Applicant:", self.state.applicant_name)

        print("\n🆔 Flow State ID:", self.state.id)

        return self.state.applicant_name

    # ─────────────────────────
    # 2A. INCOME CHECK
    # ─────────────────────────
    @listen(receive_application)
    def verify_income(self, applicant):

        self.state.income_score = 85

        print("\n💰 Income Verification Done")
        print("Income Score:", self.state.income_score)

        return self.state.income_score

    # ─────────────────────────
    # 2B. CREDIT CHECK
    # ─────────────────────────
    @listen(receive_application)
    def check_credit_score(self, applicant):

        self.state.credit_score = 750

        print("\n🏦 Credit Check Done")
        print("Credit Score:", self.state.credit_score)

        return self.state.credit_score

    # ─────────────────────────
    # 3. WAIT FOR BOTH
    # ─────────────────────────
    @listen(and_(verify_income, check_credit_score))
    def fraud_analysis(self):

        self.state.fraud_score = 20

        print("\n🕵️ Fraud Analysis Done")
        print("Fraud Score:", self.state.fraud_score)

        return self.state.fraud_score

    # ─────────────────────────
    # 4. CALCULATE RISK
    # ─────────────────────────
    @listen(fraud_analysis)
    def calculate_risk(self):

        self.state.risk_score = (
            100 - self.state.fraud_score
        )

        print("\n📊 Risk Score Calculated")
        print("Risk Score:", self.state.risk_score)

        return self.state.risk_score

    # ─────────────────────────
    # 5. ROUTER
    # ─────────────────────────
    @router(calculate_risk)
    def risk_router(self):

        if self.state.fraud_score < 30:
            return "manager_review"

        return "auto_reject"

    # ─────────────────────────
    # 6A. HUMAN-IN-LOOP
    # ─────────────────────────
    @listen("manager_review")
    @human_feedback(
        message="""
Manager Review Required

Options:
1. approve
2. reject

Type decision:
""",

        emit=["approve", "reject"],

        llm="groq/llama-3.1-8b-instant",

        default_outcome="reject",
    )
    def manager_approval(self):

        print("\n👨‍💼 Waiting For Manager Approval...")

        return f"""
Applicant: {self.state.applicant_name}

Income Score: {self.state.income_score}

Credit Score: {self.state.credit_score}

Fraud Score: {self.state.fraud_score}

Risk Score: {self.state.risk_score}
"""

    # ─────────────────────────
    # 6B. AUTO REJECT
    # ─────────────────────────
    @listen("auto_reject")
    def auto_reject(self):

        self.state.status = "Rejected"

        print("\n❌ Loan Auto-Rejected")

        return self.state.status

    # ─────────────────────────
    # 7A. APPROVE
    # ─────────────────────────
    @listen("approve")
    def approve_loan(
        self,
        result: HumanFeedbackResult
    ):

        self.state.status = "Approved"

        print("\n✅ Loan Approved")

        print("\nManager Feedback:")
        print(result.feedback)

        return self.state.status

    # ─────────────────────────
    # 7B. REJECT
    # ─────────────────────────
    @listen("reject")
    def reject_loan(
        self,
        result: HumanFeedbackResult
    ):

        self.state.status = "Rejected"

        print("\n❌ Loan Rejected")

        print("\nManager Feedback:")
        print(result.feedback)

        return self.state.status

    # ─────────────────────────
    # 8. FINAL STEP
    # ─────────────────────────
    @listen(
        or_(
            approve_loan,
            reject_loan,
            auto_reject
        )
    )
    def finish(self):

        print("\n🏁 FLOW FINISHED")

        print("\nFinal State:")
        print(self.state.model_dump())


# ─────────────────────────────
# RUN 1 → NEW FLOW
# ─────────────────────────────
print("\n==============================")
print("RUN 1 → NEW FLOW")
print("==============================")

flow_1 = LoanApprovalFlow()

flow_1.kickoff()

saved_state_id = flow_1.state.id

print("\n💾 SAVED STATE ID:")
print(saved_state_id)


# ─────────────────────────────
# RUN 2 → RESUME SAME FLOW
# continues same state history
# ─────────────────────────────
print("\n==============================")
print("RUN 2 → RESUME SAME FLOW")
print("==============================")

flow_2 = LoanApprovalFlow()

flow_2.kickoff(
    inputs={
        "id": saved_state_id
    }
)

print("\n🔁 RESUMED STATE ID:")
print(flow_2.state.id)


# ─────────────────────────────
# RUN 3 → FORK FLOW
# creates NEW state history
# ─────────────────────────────
# ─────────────────────────────
# Load saved state from SQLite
persistence = SQLiteFlowPersistence()
saved_state_data = persistence.load_state(saved_state_id)

# Assign a brand new ID → this is what makes it a fork
saved_state_data["id"] = str(uuid.uuid4())

# Kickoff with the forked state
flow_3 = LoanApprovalFlow()
flow_3.kickoff(inputs=saved_state_data)

print("\n🍴 ORIGINAL STATE ID:")
print(saved_state_id)

print("\n🆕 FORKED STATE ID:")
print(flow_3.state.id)