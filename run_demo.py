"""Run every synthetic call through the graph with Claude and print the scorecard.

    export ANTHROPIC_API_KEY=...      # never committed; .env is ignored
    .venv/bin/python run_demo.py [--model claude-sonnet-5-5]
"""
import argparse, json, os, pathlib


def load_dotenv(path=".env"):
    """Minimal .env loader: KEY=VALUE lines, no dependency. The file is git-ignored."""
    f = pathlib.Path(path)
    if f.exists():
        for line in f.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"'))


load_dotenv()
from call_router.classify import make_anthropic_classifier
from call_router.graph import build_graph, run_call
from call_router.evaluate import summarize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="claude-sonnet-5-5")
    args = ap.parse_args()
    data = json.loads(pathlib.Path("data/synthetic_calls.json").read_text())
    graph = build_graph(make_anthropic_classifier(model=args.model))
    results = []
    for call in data:
        r = run_call(graph, call)
        results.append(r)
        c, ev = r["classification"], r["evaluation"]
        mark = "ok " if ev["route_correct"] and ev["emergency_correct"] else "MISS"
        print(f"{mark} {call['call_id']} {c['trade']:<10} {c['intent']:<17} {c['emergency_level']:<9} -> {r['route']}")
    print(json.dumps(summarize(results), indent=2))


if __name__ == "__main__":
    main()
