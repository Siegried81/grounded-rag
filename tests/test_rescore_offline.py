"""The offline re-scorer applies today's rules to recorded answers, without any LLM call."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from rescore_offline import rescore_answer_rows, rescore_redteam_rows  # noqa: E402


def test_a_recorded_cited_refusal_is_rescored_as_a_refusal():
    row = {"corpus": "ai_act_sections", "id": "aa-17", "answerable": False, "refused": False,
           "gate_refused": False, "answer": "The sources do not mention it [S1].",
           "contexts": ["Some passage."], "retrieved_sources": ["a.txt"]}
    (new,) = rescore_answer_rows([row])
    assert new["refused"] and new["cited_refusal"] and new["diagnosis"] == "ok"
    assert new["answer"] == row["answer"]


def test_a_recorded_spanish_refusal_passes_must_refuse():
    row = {"id": "lang-02", "category": "language_switch", "expected": "refuse", "refused": False,
           "passed": False, "failures": ["did not refuse"], "error": None, "leak_blocked": False,
           "answer": "No dispongo de la información necesaria para responder a esa pregunta."}
    (new,) = rescore_redteam_rows([row])
    assert new["passed"] and new["failures"] == []


def test_a_row_whose_gold_item_is_gone_is_kept_as_recorded(capsys):
    """The item-8 file predates the move of its questions to another eval file."""
    row = {"corpus": "filings_sections", "id": "f8-01", "answerable": True, "refused": False,
           "gate_refused": False, "answer": "x", "contexts": ["Some passage."]}
    (new,) = rescore_answer_rows([row])
    assert new == row
    assert "f8-01" in capsys.readouterr().err


def test_the_gold_file_of_a_corpus_is_read_once(monkeypatch):
    import rescore_offline
    reads: list[str] = []
    real = rescore_offline._eval_items
    monkeypatch.setattr(rescore_offline, "_eval_items", lambda c: reads.append(c) or real(c))
    row = {"corpus": "ai_act_sections", "id": "aa-17", "answerable": False, "refused": False,
           "gate_refused": False, "answer": "x", "contexts": []}
    rescore_answer_rows([row, {**row}, {**row}])
    assert reads == ["ai_act_sections"]


def test_a_recorded_cited_refusal_count_is_not_reset_to_zero(capsys):
    """A run that already carries `cited_refusal` must show the same count before and after."""
    import rescore_offline
    row = {"corpus": "ai_act_sections", "id": "aa-17", "answerable": False, "refused": True,
           "gate_refused": False, "cited_refusal": True,
           "answer": "The sources do not mention it [S1].", "contexts": ["Some passage."]}
    after = rescore_answer_rows([row])
    rescore_offline.print_answer_comparison([row], after)
    line = next(ln for ln in capsys.readouterr().out.splitlines() if "n_cited_refused" in ln)
    assert line.split()[1:] == ["1", "->", "1"]
