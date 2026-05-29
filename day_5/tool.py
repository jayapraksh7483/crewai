import os
from crewai import Agent, Task, Crew, LLM
from crewai_tools import SerperDevTool, ScrapeWebsiteTool
from dotenv import load_dotenv

load_dotenv()

# =========================================================
# LLM
# =========================================================
llm = LLM(
    model="groq/llama-3.3-70b-versatile",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0.2
)

# =========================================================
# TOOLS
# =========================================================
search_tool = SerperDevTool()
scraper_tool = ScrapeWebsiteTool()

# =========================================================
# AGENT
# =========================================================
sports_agent = Agent(
    role="IPL Research Analyst",
    goal="Find and provide accurate IPL 2026 statistics and information",
    backstory=(
        "You are an expert IPL analyst who finds cricket data "
        "by searching the web and scraping reliable sources like "
        "Cricbuzz, ESPNCricinfo, and IPLT20. You always present "
        "data in clean structured formats."
    ),
    tools=[search_tool, scraper_tool],
    llm=llm,
    verbose=True
)

# =========================================================
# USER LOOP
# =========================================================
print("\n🏏 IPL AI ASSISTANT")
print("Ask anything about IPL 2026")
print("Type 'exit' to quit\n")

while True:

    user_query = input("❓ Your Query: ")

    if user_query.lower() in ["exit", "quit"]:
        print("\n👋 Exiting IPL Assistant...")
        break

    # =====================================================
    # TASK
    # =====================================================
    task = Task(
        description=f"""
        Search and scrape to answer the user query about IPL 2026.

        USER QUERY:
        {user_query}

        STEP-BY-STEP INSTRUCTIONS:

        Step 1 — SEARCH:
        Search Google for the query using terms like:
        "IPL 2026 {user_query} cricbuzz" OR
        "IPL 2026 {user_query} espncricinfo" OR
        "IPL 2026 {user_query} stats"

        Step 2 — SCRAPE:
        Pick the most relevant URL from search results.
        Prefer these sources in order:
        1. cricbuzz.com
        2. espncricinfo.com
        3. iplt20.com
        4. Any other reliable cricket source

        Scrape the selected URL for actual data.

        Step 3 — EXTRACT:
        Extract ONLY the information relevant to the user query.
        Ignore: menus, ads, buttons, navigation, cookie notices.
        Focus on: player names, stats, scores, rankings, results.

        Step 4 — FORMAT:
        Format the response based on query type:

        - Rankings query → Numbered list with stats
        - Stats query → Table format
        - Match result query → Score summary
        - Player query → Player profile format
        - Comparison query → Side-by-side comparison
        - Summary query → Bullet points

        RULES:
        - Use ONLY scraped data. Do NOT hallucinate.
        - If data not found after searching, say:
          "Requested information not found. Please try a more specific query."
        - Always mention the source URL at the end.
        """,

        expected_output="""
        Clean, structured, accurate IPL 2026 response with:
        - Relevant data only
        - Proper formatting
        - Source URL mentioned
        """,

        agent=sports_agent
    )

    # =====================================================
    # CREW
    # =====================================================
    crew = Crew(
        agents=[sports_agent],
        tasks=[task],
        verbose=True
    )

    # =====================================================
    # EXECUTE
    # =====================================================
    result = crew.kickoff()

    # =====================================================
    # OUTPUT
    # =====================================================
    print("\n" + "=" * 60)
    print("🏏 IPL RESPONSE")
    print("=" * 60)
    print(result)
    print("=" * 60 + "\n")