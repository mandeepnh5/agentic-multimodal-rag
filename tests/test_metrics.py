import pytest

from eval import metrics as M


def test_token_f1():
    assert M.token_f1("the cat sat", "a cat sat") == 1.0  # articles stripped
    assert M.token_f1("dog", "cat") == 0.0
    assert M.token_f1("", "") == 1.0


@pytest.mark.parametrize("answer,gold", [
    ("March 3, 2021", "June 9, 2019."),               # wrong date
    ("Thomas Eklund", "Alex Johnson."),               # wrong name
    ("It carries 500 kilograms.", "85 kilograms."),   # wrong number
    ("Bananas are yellow.", "The SR-7 robot."),       # unrelated
])
def test_wrong_answers_score_low(answer, gold):
    assert M.answer_correctness(answer, gold) < M.CORRECT_THRESHOLD


@pytest.mark.parametrize("answer,gold", [
    ("Dr. Priya Nair and Thomas Eklund",
     "Aurora Robotics was founded by Dr. Priya Nair and Thomas Eklund."),
    ("The SR-7 has a maximum payload of 85 kilograms.", "85 kilograms."),
    ("AuroraGuest2024", "AuroraGuest2024"),
])
def test_right_answers_score_high(answer, gold):
    assert M.answer_correctness(answer, gold) >= M.CORRECT_THRESHOLD


def test_context_precision_and_recall():
    gold = "The SR-7 payload is 85 kilograms."
    contexts = ["The SR-7 has a maximum payload of 85 kilograms.", "Lorem ipsum dolor sit amet."]
    assert M.context_precision(contexts, gold) == 0.5
    assert M.context_recall(contexts, gold) == 1.0
    assert M.context_recall(["Lorem ipsum dolor."], gold) == 0.0


def test_faithfulness_rejects_unsupported_sentences():
    ctx = ["The SR-7 carries 85 kilograms.", "Lorem ipsum dolor sit amet."]
    assert M.faithfulness(["The SR-7 carries 85 kilograms."], ctx) == 1.0
    assert M.faithfulness(["The SR-7 carries 500 kilograms."], ctx) == 0.0
    assert M.faithfulness(["The company was founded by aliens from Mars."], ctx) == 0.0


def test_ranking_metrics():
    cites = ["other.pdf (Page 1)", "aurora_handbook.txt", "x"]
    gold = ["aurora_handbook.txt"]
    assert M.hit_at_k(cites, gold) == 1.0
    assert M.mrr(cites, gold) == 0.5  # gold at rank 2
    assert M.ndcg_at_k(cites, gold) > 0
    assert M.hit_at_k(["none"], gold) == 0.0


def test_source_recall_and_precision():
    gold = ["aurora_handbook.txt"]
    assert M.source_recall(["aurora_handbook.txt (Page 1)"], gold) == 1.0
    assert M.source_recall(["other"], gold) == 0.0
    # Listing every file finds the right one but is imprecise.
    listed = ["aurora_handbook.txt", "sign.png", "talk.wav", "video.mp4"]
    assert M.source_recall(listed, gold) == 1.0
    assert M.source_precision(listed, gold) == 0.25
    assert M.source_precision([], gold) != M.source_precision([], gold)  # NaN


def test_check_format():
    assert M.check_format("- a\n- b", "LIST") is True
    assert M.check_format("no bullets here", "LIST") is False
    assert M.check_format("YES - it works", "YES_NO") is True
    assert M.check_format("anything", "UNKNOWN_TYPE") is None


def test_calibration_error():
    # perfectly calibrated: High->correct, Low->incorrect
    ece = M.calibration_error(["High", "Low"], [1.0, 0.0])
    assert ece == 0.0
    bad = M.calibration_error(["High"], [0.0])  # confident but wrong
    assert bad == 1.0


def test_mean_drops_nan():
    assert M.mean([1.0, float("nan"), 3.0]) == 2.0
    assert M.mean([]) != M.mean([])  # NaN
