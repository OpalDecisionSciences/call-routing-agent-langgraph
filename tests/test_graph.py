import json, pathlib
from call_router.graph import build_graph, run_call
from call_router.evaluate import summarize
from tests.fake_classifier import fake_classify

DATA = json.loads((pathlib.Path(__file__).parent.parent / "data" / "synthetic_calls.json").read_text())


def test_graph_runs_every_synthetic_call_and_routes_correctly():
    graph = build_graph(fake_classify)
    results = [run_call(graph, c) for c in DATA]
    assert len(results) == len(DATA)
    for r in results:
        assert r["route"] in ("notify_owner", "booking_summary")
        assert r["evaluation"] is not None
    s = summarize(results)
    assert s["calls"] == 10
    assert s["route_accuracy"] == 1.0
    assert s["missed_emergencies"] == 0


def test_checkpoint_keeps_each_call_on_its_own_thread():
    graph = build_graph(fake_classify)
    run_call(graph, DATA[0]); run_call(graph, DATA[1])
    s0 = graph.get_state({"configurable": {"thread_id": "c01"}}).values
    s1 = graph.get_state({"configurable": {"thread_id": "c02"}}).values
    assert s0["route"] == "notify_owner" and s1["route"] == "booking_summary"


def test_missed_emergency_is_counted_as_the_expensive_error():
    def always_routine(transcript):
        c = fake_classify(transcript)
        return c.model_copy(update={"emergency_level": "none"})
    graph = build_graph(always_routine)
    results = [run_call(graph, c) for c in DATA]
    s = summarize(results)
    assert s["missed_emergencies"] == 4
    assert s["false_emergencies"] == 0
