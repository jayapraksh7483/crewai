from crewai import Task

cook_task = Task(
    description="Suggest a healthy breakfast under 300 calories",
    expected_output="A breakfast recipe with ingredients and calories"
)