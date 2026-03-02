# ==============================
# Imports
# ==============================
from deepeval.test_case import (
    ArenaTestCase,
    Contestant,
    LLMTestCase,
    LLMTestCaseParams
)
from deepeval.metrics import ArenaGEval
from deepeval import compare

# ==============================
# Create Contestants (LLM App Versions)
# ==============================

contestant_1 = Contestant(
    name="Version 1",
    hyperparameters={"model": "gpt-3.5-turbo"},
    test_case=LLMTestCase(
        input="What is the capital of France?",
        actual_output="Paris"
    )
)

contestant_2 = Contestant(
    name="Version 2",
    hyperparameters={"model": "gpt-4o"},
    test_case=LLMTestCase(
        input="What is the capital of France?",
        actual_output="Paris is the capital of France."
    )
)

contestant_3 = Contestant(
    name="Version 3",
    hyperparameters={"model": "gpt-4.1"},
    test_case=LLMTestCase(
        input="What is the capital of France?",
        actual_output="Absolutely! 😊 The capital of France is Paris."
    )
)

# ==============================
# Create Arena Test Case
# ==============================

arena_test_case = ArenaTestCase(
    contestants=[
        contestant_1,
        contestant_2,
        contestant_3
    ]
)

# ==============================
# Define Arena Metric (LLM-as-a-Judge)
# ==============================

arena_metric = ArenaGEval(
    name="Friendliness Judge",
    criteria="""
    Choose the winner that gives the most friendly, polite,
    and pleasant response to the user.
    """,
    evaluation_params=[
        LLMTestCaseParams.INPUT,
        LLMTestCaseParams.ACTUAL_OUTPUT
    ],
    # Optional: specify judge model explicitly
    model="gpt-4.1"
)

# ==============================
# Run Arena Evaluation
# ==============================

if __name__ == "__main__":
    results = compare(
        test_cases=[arena_test_case],
        metric=arena_metric
    )

    print("\n🏆 Arena Results:")
    print(results)
