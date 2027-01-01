import ai_scientist.treesearch.journal as journal_mod
from ai_scientist.treesearch.journal import Journal, Node
from ai_scientist.treesearch.utils.metric import MetricValue


def test_get_best_node_includes_all_candidate_fields(monkeypatch):
    captured = {}

    def fake_query(system_message, user_message, func_spec, model, temperature):
        captured["prompt"] = system_message
        return {"selected_id": "node-b", "reasoning": "smooth convergence"}

    monkeypatch.setattr(journal_mod, "query", fake_query)

    n1 = Node(
        id="node-a",
        is_buggy=False,
        is_buggy_plots=False,
        metric=MetricValue(0.15, maximize=False, name="val_loss"),
        analysis="Overfits after epoch 3.",
        vlm_feedback_summary=["Plot shows late-epoch instability."],
    )
    n2 = Node(
        id="node-b",
        is_buggy=False,
        is_buggy_plots=False,
        metric=MetricValue(0.18, maximize=False, name="val_loss"),
        analysis="Smooth convergence across all datasets.",
        vlm_feedback_summary=["Clean learning curves."],
    )
    best = Journal(nodes=[n1, n2]).get_best_node(
        only_good=True, use_val_metric_only=False
    )

    assert best is n2
    candidates = captured["prompt"]["Candidates"]
    assert "ID: node-a" in candidates
    assert "Training Analysis: Overfits after epoch 3." in candidates
    assert "VLM Feedback: ['Plot shows late-epoch instability.']" in candidates
    assert "ID: node-b" in candidates
    assert "Training Analysis: Smooth convergence across all datasets." in candidates
    assert "VLM Feedback: ['Clean learning curves.']" in candidates


def test_get_best_node_preserves_id_and_fallbacks_when_fields_missing(monkeypatch):
    captured = {}

    def fake_query(system_message, user_message, func_spec, model, temperature):
        captured["prompt"] = system_message
        return {"selected_id": "node-a", "reasoning": "stub"}

    monkeypatch.setattr(journal_mod, "query", fake_query)

    n_valid = Node(
        id="node-a",
        is_buggy=False,
        metric=MetricValue(0.0, maximize=False, name="val_loss"),
        analysis="",
        vlm_feedback_summary=[],
    )
    n_none = Node(
        id="node-nomap",
        is_buggy=False,
        metric=None,
        analysis="No scalar metric yet.",
        vlm_feedback_summary=["Qualitative plot looks promising."],
    )
    Journal(nodes=[n_valid, n_none]).get_best_node(
        only_good=False, use_val_metric_only=False
    )

    candidates = captured["prompt"]["Candidates"]
    assert (
        "ID: node-a\nMetric: Metric↓(val_loss)(0.0000)\n"
        "Training Analysis: N/A\nVLM Feedback: N/A\n"
    ) in candidates
    assert (
        "ID: node-nomap\nMetric: N/A\nTraining Analysis: No scalar metric yet.\n"
        "VLM Feedback: ['Qualitative plot looks promising.']\n"
    ) in candidates
