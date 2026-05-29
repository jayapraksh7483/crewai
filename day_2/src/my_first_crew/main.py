from my_first_crew.crew import BasicCrew

def run():
    inputs = {
        "topic": "tell me about ramcharan"
    }

    result = BasicCrew().crew().kickoff(inputs=inputs)

    print("\n\n===== FINAL OUTPUT =====\n")
    print(result)

if __name__ == "__main__":
    run()