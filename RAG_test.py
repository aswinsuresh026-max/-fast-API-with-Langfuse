# ==============================
# Load .env
# ==============================
from dotenv import load_dotenv
import os

load_dotenv()

assert os.getenv("GOOGLE_API_KEY"), "❌ GOOGLE_API_KEY not found in .env"

# ==============================
# Imports
# ==============================
from google import genai
from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric
)
from deepeval.models import GeminiModel

# ==============================
# Configure Gemini
# ==============================
# Generator (your RAG model)
client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

# Judge model (DeepEval LLM-as-judge)
judge_model = GeminiModel(model="gemini-2.5-flash")

# ==============================
# RAG Pipeline
# ==============================
def retriever(query: str) -> list[str]:
    
    return [
        "Coldplay tickets must be purchased from official vendors.",
        "VIP tickets include early entry and premium seating.",
        "Coldplay concerts are scheduled in New York this year."
    ]


def generator(query: str, contexts: list[str]) -> str:
    """
    Generator grounded strictly on retrieved context.
    """
    prompt = f"""
    Answer the question using ONLY the context below.

    Context:
    {' '.join(contexts)}

    Question:
    {query}
    """

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    return response.text


def rag_pipeline(query: str):
    contexts = retriever(query)
    answer = generator(query, contexts)
    return answer, contexts

# ==============================
# Create Test Case (FIXED)
# ==============================
query = "How can I buy VIP tickets for a Coldplay concert?"

actual_output, retrieved_context = rag_pipeline(query)

test_case = LLMTestCase(
    input=query,
    actual_output=actual_output,
    retrieval_context=retrieved_context,
    expected_output=(
        "VIP Coldplay tickets can be purchased from official vendors "
        "and include benefits such as early entry and premium seating."
    )
)

# ==============================
# Metrics
# ==============================
answer_relevancy = AnswerRelevancyMetric(
    threshold=0.6,
    model=judge_model
)

contextual_precision = ContextualPrecisionMetric(
    threshold=0.6,
    model=judge_model
)

# ==============================
# Run Evaluation
# ==============================
if __name__ == "__main__":
    print("\n🚀 Running RAG Evaluation (Gemini 2.5 Flash)\n")

    evaluate(
        test_cases=[test_case],
        metrics=[answer_relevancy, contextual_precision]
    )

    print("\n✅ Evaluation Complete\n")
