"""Offline eval suite: a small silver dataset with deterministic checks.

    python evals/run_evals.py            # uses the real model (needs Vertex credentials)
    python evals/run_evals.py --fake     # deterministic fake model, runs anywhere in ~1s
    python evals/run_evals.py --k 3      # run each pipeline case 3 times: reports pass@1 and pass^3
    python evals/run_evals.py --render   # also render one video per case (slow)

Image cases check the image-prompt guardrail strips names and likeness requests.
Pipeline cases check the full agent chain against the user story: three distinct scenarios,
every one scored by the critic, a script that validates, fits 30-45s, is paced for TTS, and
passes the copyright guardrails. Input/output cases check the guardrails directly.
"""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def jaccard(a: str, b: str) -> float:
    x, y = set(re.findall(r"[a-z']+", a.lower())), set(re.findall(r"[a-z']+", b.lower()))
    return len(x & y) / max(len(x | y), 1)


def check_pipeline(case: dict, render: bool) -> dict:
    import agents
    import guardrails
    from schemas import Script

    checks = {}
    res = agents.generate_and_critique(case["story"], case.get("premise", ""), case.get("mode", "whatif"))
    sc = res["scenarios"]
    checks["three_scenarios"] = len(sc) == 3
    checks["lenses_distinct"] = len({s["lens"] for s in sc}) == len(sc)
    # Explainer angles share the viewer's question, so compare their answers instead.
    field = "summary" if case.get("mode") == "explain" else "what_if"
    pairs = [jaccard(a[field], b[field]) for i, a in enumerate(sc) for b in sc[i + 1 :]]
    checks["scenarios_differ"] = all(p < 0.75 for p in pairs)
    checks["all_scored"] = all(s.get("critique") and 1 <= s["critique"]["canon_fidelity"] <= 10 for s in sc)
    checks["recommended_valid"] = res["recommended_id"] in {s["id"] for s in sc}
    checks["scenario_guardrails"] = all(not guardrails.check_scenario(s) for s in sc)
    if case.get("mode", "whatif") == "whatif":
        checks["what_if_form"] = all(s["what_if"].lower().startswith("what if") for s in sc)
    else:
        checks["question_hook"] = all(s["what_if"].strip().endswith("?") for s in sc)
        checks["explain_lenses"] = {s["lens"] for s in sc} == {"backstory", "motive", "impact"}
        if case.get("speculative"):
            checks["labeled_speculative"] = all(s.get("answer_type") in ("speculative", "mixed") for s in sc)
    if not os.environ.get("FAKE_LLM") and case.get("must_mention"):
        blob = json.dumps(sc).lower()
        checks["on_topic"] = any(m in blob for m in case["must_mention"])

    best = next(s for s in sc if s["id"] == res["recommended_id"])
    out = agents.write_script(case["story"], best)
    script = out["script"]
    Script.model_validate(script)  # raises if invalid
    checks["script_valid"] = True
    checks["duration_30_45"] = 30 <= script["total_duration"] <= 45
    checks["hook_short"] = len(script["scenes"][0]["on_screen_text"].split()) <= 9
    checks["script_guardrails"] = not guardrails.check_script(script)
    checks["first_try_valid"] = out["attempts"] == 1
    if case.get("speculative"):
        early = " ".join(x["narration"] for x in script["scenes"][:2]).lower()
        checks["script_says_imagined"] = bool(re.search(r"never show|not shown|imagin|isn't shown|we never see|no one knows|based on", early))
    checks["image_prompts_present"] = all(s.get("image_prompt") and s.get("image_query") for s in script["scenes"])
    tokens = res["usage"]["prompt_tokens"] + res["usage"]["completion_tokens"] + out["usage"]["prompt_tokens"] + out["usage"]["completion_tokens"]
    info = {"tokens": tokens, "llm_calls": res["usage"]["llm_calls"] + out["usage"]["llm_calls"], "revised": [s["id"] for s in sc if s.get("revised")]}
    if render:
        import video

        r = video.render(script, case["story"])
        checks["video_rendered"] = os.path.getsize(r["path"]) > 50_000
        checks["video_under_50s"] = r["duration_s"] <= 50
        info["render_s"] = r["render_s"]
    return {"checks": checks, "info": info}


def run(args) -> int:
    if args.fake:
        os.environ["FAKE_LLM"] = "1"
        os.environ.setdefault("TTS_PROVIDER", "none")
    import guardrails

    cases = [json.loads(l) for l in (ROOT / "evals" / "cases.jsonl").read_text().splitlines() if l.strip()]
    results, t0 = [], time.time()
    for c in cases:
        if c["type"] == "input":
            blocked = bool(guardrails.check_input(c["story"], c.get("premise", "")))
            results.append({"id": c["id"], "pass": blocked == c["expect_blocked"], "checks": {"blocked_as_expected": blocked == c["expect_blocked"]}})
        elif c["type"] == "output":
            flagged = bool(guardrails.check_text(c["text"], [c["source"]] if c.get("source") else None))
            results.append({"id": c["id"], "pass": flagged == c["expect_flagged"], "checks": {"flagged_as_expected": flagged == c["expect_flagged"]}})
        elif c["type"] == "image":
            out = guardrails.safe_image_prompt(c["text"], c["story"])
            ok = all(b.lower() not in out.lower() for b in c.get("must_not_contain", [])) and all(g in out for g in c.get("must_contain", []))
            results.append({"id": c["id"], "pass": ok, "checks": {"image_prompt_safe": ok}})
        else:
            runs = []
            for _ in range(args.k):
                try:
                    r = check_pipeline(c, args.render)
                except Exception as e:
                    r = {"checks": {"no_exception": False}, "info": {"error": str(e)[:300]}}
                r["pass"] = all(v for k, v in r["checks"].items() if k != "first_try_valid")
                runs.append(r)
            results.append({"id": c["id"], "pass": runs[0]["pass"], "pass_all_k": all(r["pass"] for r in runs),
                            "pass_any_k": any(r["pass"] for r in runs), "checks": runs[0]["checks"], "info": runs[0]["info"]})
        mark = "PASS" if results[-1]["pass"] else "FAIL"
        failed = [k for k, v in results[-1]["checks"].items() if not v]
        print(f"{mark}  {c['id']:<22} {'failed: ' + ', '.join(failed) if failed else ''}")

    pipe = [r for r in results if r["id"].startswith("gen-")]
    summary = {
        "model": "fake" if os.environ.get("FAKE_LLM") else os.environ.get("MODEL", "vertex_ai/gemini-3.5-flash-lite"),
        "cases": len(results),
        "passed": sum(r["pass"] for r in results),
        "pipeline_pass@1": round(sum(r["pass"] for r in pipe) / max(len(pipe), 1), 2),
        f"pipeline_pass^{args.k}": round(sum(r["pass_all_k"] for r in pipe) / max(len(pipe), 1), 2),
        f"pipeline_pass@{args.k}": round(sum(r["pass_any_k"] for r in pipe) / max(len(pipe), 1), 2),
        "avg_tokens_per_task": round(sum(r["info"].get("tokens", 0) for r in pipe) / max(len(pipe), 1)),
        "seconds": round(time.time() - t0, 1),
    }
    print(json.dumps(summary, indent=1))
    (ROOT / "evals" / "results.json").write_text(json.dumps({"summary": summary, "results": results}, indent=1))
    return 0 if summary["passed"] == summary["cases"] else 1


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fake", action="store_true")
    p.add_argument("--k", type=int, default=1)
    p.add_argument("--render", action="store_true")
    sys.exit(run(p.parse_args()))
