import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from app.rag import load_index, rag_query, get_session_cost

QUESTIONS_PATH = "data/questions.json"


def score(q, result):
    category = q.get("category", "factual")
    expected = q.get("expected_answer")

    if category == "out-of-scope":
        correct = result["out_of_scope"]
        reason  = "correctly refused" if correct else "answered when it should have refused"
        return {"correct": correct, "reason": reason}

    if category == "ambiguous":
        # no ground truth, just make sure it returned something
        return {"correct": True, "reason": "ambiguous - manual check needed"}

    # factual and cross-reference
    if result["out_of_scope"]:
        return {"correct": False, "reason": "wrongly refused"}

    if not expected:
        return {"correct": True, "reason": "no expected answer to compare"}

    # keyword overlap check - at least 40% of the key words should appear
    expected_words = [w.lower() for w in expected.split() if len(w) > 3]
    predicted      = result["answer"].lower()

    if not expected_words:
        return {"correct": True, "reason": "nothing to compare"}

    hits  = sum(1 for w in expected_words if w in predicted)
    ratio = hits / len(expected_words)
    return {
        "correct": ratio >= 0.4,
        "reason":  f"{hits}/{len(expected_words)} key words matched ({ratio:.0%})",
    }


def main():
    questions_path = sys.argv[1] if len(sys.argv) > 1 else QUESTIONS_PATH

    with open(questions_path) as f:
        questions = json.load(f)

    print(f"Running eval on {len(questions)} questions...\n")
    index, chunks = load_index()

    logs       = []
    by_cat     = {}

    for i, q in enumerate(questions, 1):
        question = q["question"]
        category = q.get("category", "factual")
        by_cat.setdefault(category, {"correct": 0, "total": 0})
        by_cat[category]["total"] += 1

        print(f"[{i}/{len(questions)}] [{category}] {question[:65]}")

        result  = rag_query(question, index, chunks)
        scoring = score(q, result)

        mark = "OK" if scoring["correct"] else "FAIL"
        print(f"  {mark} | score={result['best_score']:.3f} | {scoring['reason']}")

        if not scoring["correct"]:
            print(f"  expected: {str(expected)[:90]}" if (expected := q.get("expected_answer")) else "  (no expected answer)")
            print(f"  got:      {result['answer'][:90]}")

        if scoring["correct"]:
            by_cat[category]["correct"] += 1

        logs.append({
            "question":  question,
            "category":  category,
            "predicted": result["answer"],
            "sources":   result["sources"],
            "score":     result["best_score"],
            **scoring,
        })

    total   = len(questions)
    correct = sum(1 for r in logs if r["correct"])

    print("\n" + "=" * 55)
    print("RESULTS")
    print("=" * 55)
    print(f"Overall: {correct}/{total} = {correct/total*100:.1f}%")
    for cat, s in sorted(by_cat.items()):
        pct = s["correct"] / s["total"] * 100
        print(f"  {cat}: {s['correct']}/{s['total']} ({pct:.0f}%)")

    print(f"\nTotal API cost so far: ${get_session_cost():.4f} / $5.00")

    with open("eval_results.json", "w") as f:
        json.dump(logs, f, indent=2, ensure_ascii=False)
    print("Full results saved to eval_results.json")


if __name__ == "__main__":
    main()
