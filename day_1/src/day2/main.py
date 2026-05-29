from day2.crew import MyCrew


def run():
    crew_system = MyCrew()
    crew = crew_system.build()

    result = crew.kickoff(inputs={
        "topic": "Peddi Movie"
    })

    print("\n========== FINAL OUTPUT ==========\n")
    print(result)


if __name__ == "__main__":
    run()