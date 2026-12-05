"""How often voice mode picks the right action, file and follow-up rewrite.

Runs each command in voice_commands.jsonl through src.voice.agent.decide with the
real Ollama model, against the sample library, and compares with the word rules
alone. Nothing is ingested, answered or deleted.

Run:  python eval\\voice_eval.py --output eval\\voice.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from eval.run_eval import load_dataset  # noqa: E402
from src.voice.agent import decide, rules  # noqa: E402

FILES = [{"source_file": p.name, "modality": config.modality_for(p.suffix)}
         for p in sorted((PROJECT_ROOT / "eval" / "sample_docs").iterdir()) if p.is_file()]


def score(decision, row) -> dict:
    action_ok = decision.action == row["expect"]
    file_ok = decision.file == row.get("file")
    mentions_ok = all(w.lower() in decision.question.lower() for w in row.get("mentions", []))
    return {"action": action_ok, "file": file_ok, "follow_up": mentions_ok,
            "all": action_ok and file_ok and mentions_ok}


def main() -> None:
    config.use_utf8_output()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", help="Save the results as JSON.")
    args = ap.parse_args()

    rows = load_dataset(Path(__file__).parent / "voice_commands.jsonl")
    results, times = [], []
    for row in rows:
        history = [tuple(pair) for pair in row.get("history", [])]
        t = time.perf_counter()
        model = decide(row["command"], FILES, history)
        times.append(time.perf_counter() - t)
        word_rules = rules(row["command"], FILES)
        result = {"command": row["command"], "expect": row["expect"], "file": row.get("file"),
                  "model": vars(model), "model_ok": score(model, row),
                  "rules": vars(word_rules), "rules_ok": score(word_rules, row)}
        results.append(result)
        mark = "ok " if result["model_ok"]["all"] else "BAD"
        print(f"  {mark} {model.action:9} {str(model.file):32} ({model.decided_by}) "
              f"{row['command']}  ->  {model.question}")

    def share(key, part):
        return round(sum(r[key][part] for r in results) / len(results), 3)

    follow = [r for r in results if r["command"] in
              {row["command"] for row in rows if row.get("mentions")}]
    summary = {
        "n_commands": len(results),
        "model": {"action": share("model_ok", "action"), "file": share("model_ok", "file"),
                  "all": share("model_ok", "all"),
                  "follow_up": round(sum(r["model_ok"]["follow_up"] for r in follow)
                                     / max(1, len(follow)), 3)},
        "rules_only": {"action": share("rules_ok", "action"), "file": share("rules_ok", "file"),
                       "all": share("rules_ok", "all")},
        "median_decision_sec": round(sorted(times)[len(times) // 2], 2),
    }
    print("\n", json.dumps(summary, indent=2))
    if args.output:
        Path(args.output).write_text(json.dumps({"summary": summary, "results": results},
                                                indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
