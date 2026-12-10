
import json
from pathlib import Path

from datetime import datetime, timezone


from graph.rag_graph import rag_graph

import re
import unicodedata
from evaluation.groundedness import evaluate_groundedness


def normalize_answer(text: str) -> str:
    """Normalize formatting for simple factual comparisons."""

    text = unicodedata.normalize("NFKC", text)
    text = text.lower()
    text = re.sub(r"[,\s]+", " ", text)
    text = re.sub(r"[^\w\s]", "", text)

    return " ".join(text.split())


def check_answer_correctness(
    generated_answer: str,
    expected_answer: str,
) -> bool:
    """Check whether the expected factual phrase appears."""

    generated = normalize_answer(generated_answer)
    expected = normalize_answer(expected_answer)

    return bool(expected) and expected in generated


def load_test_cases():
    """Load evaluation questions from JSON."""

    file_path = Path("evaluation/test_cases.json")

    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


def calculate_evaluation_metrics(results: list[dict]) -> dict:
    """Calculate separate RAG evaluation metrics."""

    answer_cases = [
        result for result in results
        if not result.get("should_fallback", False)
        
    ]

    fallback_cases = [
        result for result in results
        if result.get("should_fallback", False)
        
    ]

    def percentage(passed: int, total: int):
        return round(passed / total * 100, 2) if total else None

    answer_correct = sum(
        result.get("answer_correct") is True
        for result in answer_cases
    )

    source_correct = sum(
        result.get("source_matched") is True
        for result in answer_cases
    )

    grounded = sum(
        result.get("groundedness") is True
        for result in answer_cases
    )

    fallback_correct = sum(
        result.get("passed") is True
        for result in fallback_cases
    )

    return {
        "answer_correctness_percent": percentage(
            answer_correct, len(answer_cases)
        ),
        "source_matching_percent": percentage(
            source_correct, len(answer_cases)
        ),
        "groundedness_percent": percentage(
            grounded, len(answer_cases)
        ),
        "fallback_accuracy_percent": percentage(
            fallback_correct, len(fallback_cases)
        ),
    }


def save_evaluation_report(results: list[dict]) -> Path:
    """Save evaluation results to a timestamped JSON file."""

    reports_dir = Path("evaluation/reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    report_path = reports_dir / f"rag_evaluation_{timestamp}.json"

    passed = sum(
        1 for result in results if result["passed"]
    )

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "total_tests": len(results),
        "passed_tests": passed,
        "failed_tests": len(results) - passed,
        "pass_rate_percent": (
            round(passed / len(results) * 100, 2)
            if results else 0.0
        ),
        "metrics": calculate_evaluation_metrics(results),
        "test_results": results,
    }

    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return report_path


def evaluate_rag():
    """Evaluate RAG answers and source retrieval."""

    test_cases = load_test_cases()

    total_tests = len(test_cases)
    passed_tests = 0
    evaluation_results = []

    print("\n========== RAG EVALUATION ==========")

    for case in test_cases:
        print(f"\nTest ID: {case['id']}")
        print(f"Question: {case['question']}")

        initial_state = {
            "question": case["question"],
            "documents": [],
            "answer": "",
            "sources": [],
            "validation_status": "",
        }

        try:
            result = rag_graph.invoke(initial_state)

            answer = result.get("answer", "")
            sources = result.get("sources", [])


            documents = result.get("documents", [])

            if case["should_fallback"]:
                # A correct fallback has no supporting documents.
                groundedness_result = {
                    "grounded": None,
                    "reason": "Not applicable to fallback responses.",
                }
            else:
                groundedness_result = evaluate_groundedness(
                    answer=answer,
                    documents=documents,
                )


            expected_source = case["expected_source"]
            should_fallback = case["should_fallback"]

            # Check whether expected source was returned.
            source_found = any(
                expected_source in source
                for source in sources
            )

            answer_correct = check_answer_correctness(
                answer,
                case["expected_answer"],
            )

            # Basic fallback detection.
            fallback_detected = (
                "I couldn't find relevant documents"
                in answer
            )

            if should_fallback:
                passed = fallback_detected and not sources and not documents
            else:
                passed = (
                    source_found
                    and answer_correct
                    and bool(answer.strip())
                    and not fallback_detected
                    and groundedness_result["grounded"] is True
                )

            print(f"Generated answer: {answer}")
            print(f"Retrieved sources: {sources}")
            print(f"Expected source: {expected_source}")
            print(f"Expected answer matched: {answer_correct}")
            print(f"Groundedness: {groundedness_result['grounded']}")
            print(f"Groundedness reason: {groundedness_result['reason']}")
            print(f"Validation: {result.get('validation_status')}")

            if passed:
                passed_tests += 1
                print("Result: PASS")
            else:
                print("Result: FAIL")

            
            evaluation_results.append({
                "test_id": case["id"],
                "question": case["question"],
                "expected_answer": case["expected_answer"],
                "generated_answer": answer,
                "expected_source": expected_source,
                "source_matched": source_found,
                "retrieved_sources": sources,
                "answer_correct": answer_correct,
                "groundedness": groundedness_result["grounded"],
                "groundedness_reason": groundedness_result["reason"],
                "validation_status": result.get("validation_status"),
                "should_fallback": case["should_fallback"],
                "passed": passed,
            })


        except Exception as error:
            print(f"Result: ERROR - {error}")

            evaluation_results.append({
                "test_id": case["id"],
                "question": case["question"],
                "should_fallback": case["should_fallback"],
                "passed": False,
                "error": str(error),
            })

    accuracy = (
        passed_tests / total_tests * 100
        if total_tests
        else 0
    )

    print("\n========== EVALUATION SUMMARY ==========")
    print(f"Total tests: {total_tests}")
    print(f"Passed tests: {passed_tests}")
    print(f"Failed tests: {total_tests - passed_tests}")
    print(f"Basic evaluation pass rate: {accuracy:.2f}%")
    report_path = save_evaluation_report(evaluation_results)
    print(f"\nEvaluation report saved to: {report_path}")


if __name__ == "__main__":
    evaluate_rag()
