
from deepeval.tracing import observe, update_current_span
from deepeval.dataset import EvaluationDataset, Golden
from deepeval.metrics import TaskCompletionMetric, ArgumentCorrectnessMetric
from deepeval.test_case import LLMTestCase, ToolCall
from deepeval.models import GeminiModel



# Evaluation Model (Gemini)

eval_model = GeminiModel(model="gemini-2.5-flash")

task_completion_metric = TaskCompletionMetric(model=eval_model)


# Tool (Component-level)

@observe()
def calculator_tool(expression: str) -> str:
    result = "2 + 2 = 4"

   
    update_current_span(
        test_case=LLMTestCase(
            input="calculate 2 + 2",
            actual_output=result,
            tools_called=[
                ToolCall(
                    name="calculator_tool",
                    arguments={"expression": expression}
                )
            ]
        )
    )

    return result


# Agent (End-to-End)

@observe(metrics=[task_completion_metric])
def simple_ai_agent(user_input: str) -> str:
    tool_result = calculator_tool("2 + 2")

    return (
        f"User asked: {user_input}. "
        f"Tool result: {tool_result}."
    )



dataset = EvaluationDataset(
    goldens=[
        Golden(input="Can you calculate something?"),
        
    ]
)
# Run
if __name__ == "__main__":

    print("\n🚀 Running AI Agent Evaluations (Gemini 2.5 Flash)\n")

    for golden in dataset.evals_iterator():
        print(f"▶ Input: {golden.input}")
        output = simple_ai_agent(golden.input)
        print(f"✔ Output: {output}\n")

    print("✅ Done\n")
