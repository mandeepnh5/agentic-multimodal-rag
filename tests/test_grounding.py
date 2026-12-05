import pytest

from src.grounding import unsupported_numbers

EVIDENCE = ["The SR-7 carries 85 kilograms and costs $24,500. It opened on June 9, 2019."]


@pytest.mark.parametrize("answer", [
    "It carries 85 kilograms.",
    "It costs 24500 dollars.",           # comma removed
    "The payload is 85.0 kg.",           # same value
    "June 09, 2019",                     # leading zero
    "1. Lift 85 kg.\n2. Put it down.",   # list numbering
    "Steps: 1. Lift it. 2. Put it down.",
    "- Rotterdam\n- Austin (2 items)",   # item count
    "It carries 85 kg [1].",             # reference marker
    "No numbers at all.",
])
def test_supported_answers(answer):
    assert unsupported_numbers(answer, EVIDENCE) == []


@pytest.mark.parametrize("answer,wrong", [
    ("It carries 500 kilograms.", ["500"]),
    ("It costs $24,501.", ["24501"]),
    ("It opened in 2018 and carries 85 kg.", ["2018"]),
])
def test_changed_numbers_are_caught(answer, wrong):
    assert unsupported_numbers(answer, EVIDENCE) == wrong


def test_numbers_spelled_out_in_the_source_count():
    source = ["Staff get twenty-seven days. The meeting is on March third at ten."]
    assert unsupported_numbers("27 days; March 3 at 10", source) == []
    assert unsupported_numbers("28 days", source) == ["28"]


def test_numbers_from_the_question_and_times_count():
    assert unsupported_numbers("Yes, over 900 euros.", ["The director signs."], "Over 900?") == []
    assert unsupported_numbers("At 10", ["Starts at 10:30"]) == []
    assert unsupported_numbers("In 2019", ["Opened 9.6.2019"]) == []
    assert unsupported_numbers("About 4500 square metres", ["4.500 Quadratmeter"]) == []
    assert unsupported_numbers("It weighs 85 kg", ["It weighs 85.5 kg"]) == ["85"]


@pytest.mark.parametrize("source,answer", [
    ("员工每年有二十七天年假。", "27 days"),
    ("面积三千五百平方米", "3500"),
    ("一万二千人", "12000"),
    ("成立于二〇一九年", "2019"),
    ("十五分钟", "15"),
])
def test_chinese_numbers_in_sources_count(source, answer):
    assert unsupported_numbers(answer, [source]) == []


def test_wrong_number_against_chinese_source_is_caught():
    assert unsupported_numbers("28 days", ["员工每年有二十七天年假。"]) == ["28"]
