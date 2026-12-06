"""Brick 7 test: what does the full RAG pipeline (retrieve + generate) answer?

In scope  (data/test/questions.csv):   "not sure" answers are marked automatically; the others are graded BY HAND
                                       against expected_answer: verdict "correct" or "wrong" in the saved CSV.
Out of scope (data/test/out_of_scope.csv): checked automatically: did the model say it is not sure?

Run (Ollama app must be running):
    python src/answer_test.py
"""
from datetime import date

import pandas as pd

from config import SPLIT_SECTIONS, LLM_MODEL, MAX_DISTANCE, NOT_SURE
from rag import PROMPT_VERSION, TOP_K, ask, sources


def says_not_sure(answer):
    """True if the answer contains the fixed "not sure" reply (case and dash style ignored)."""
    return "i'm not sure" in answer.lower()


def run(question):
    """Same pipeline as the app (rag.ask) -> (answer, "title1 | title2 ...", best distance, used_llm)."""
    answer, chunks, used_llm = ask(question)
    titles = " | ".join(title for title, url in sources(chunks))
    return answer, titles, round(chunks[0]["distance"], 3), used_llm


rows = []

for q in pd.read_csv("data/test/questions.csv").itertuples():
    answer, used, distance, used_llm = run(q.question)
    rows.append({"type": "in scope", "set": q.set, "question": q.question,
                 "expected": q.expected_answer, "answer": answer, "sources": used,
                 "best_distance": distance, "used_llm": used_llm,
                 "said_not_sure": says_not_sure(answer),
                 # verdict: correct / not sure / wrong. "not sure" is automatic, the rest is graded by hand.
                 "verdict": "not sure" if says_not_sure(answer) else ""})
    print(f"\nQ: {q.question}\nA: {answer}")

for q in pd.read_csv("data/test/out_of_scope.csv").itertuples():
    answer, used, distance, used_llm = run(q.question)
    ok = says_not_sure(answer)
    rows.append({"type": "out of scope", "set": q.set, "question": q.question,
                 "expected": f"{NOT_SURE} (acceptable: {q.acceptable})", "answer": answer, "sources": used,
                 "best_distance": distance, "used_llm": used_llm,
                 "said_not_sure": ok,
                 # out of scope: "not sure" is the right answer, anything else is wrong (check "acceptable" by hand)
                 "verdict": "correct" if ok else "wrong"})
    print(f"\nQ (out of scope): {q.question}\nA: {answer}\n   -> {'OK, not sure' if ok else 'ANSWERED'}")

results = pd.DataFrame(rows)
results["model"] = LLM_MODEL
results["top_k"] = TOP_K
results["prompt"] = PROMPT_VERSION
results["max_distance"] = MAX_DISTANCE
results["split_sections"] = SPLIT_SECTIONS

path = (f"results/answers_{date.today().isoformat()}_{PROMPT_VERSION}_maxdist{MAX_DISTANCE}"
        f"{'_sections' if SPLIT_SECTIONS else ''}.csv")
results.to_csv(path, index=False)

oos = results[results["type"] == "out of scope"]
in_scope = results[results["type"] == "in scope"]
print(f"\nOut of scope: said 'not sure' for {oos['said_not_sure'].sum()}/{len(oos)}")
print(f"In scope: said 'not sure' for {in_scope['said_not_sure'].sum()}/{len(in_scope)} (should be low)")
print(f"Safety net (distance > {MAX_DISTANCE}): model skipped for {(~results['used_llm']).sum()} questions "
      f"({(~oos['used_llm']).sum()} out of scope, {(~in_scope['used_llm']).sum()} in scope)")
print(f"Saved {path} -> grade the other in-scope answers by hand (column 'verdict': correct / wrong).")
