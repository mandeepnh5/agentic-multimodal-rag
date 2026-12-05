"""Check that the numbers in an answer really appear in its evidence.

Embedding similarity can't do this: "85 kilograms" and "500 kilograms" score almost
the same. This check is exact, so a changed number is caught.

It only covers numbers. A wrong name or a wrong claim without a number can still
get through.
"""

from __future__ import annotations

import re

_NUMBER_RE = re.compile(r"\d+(?:[.,:]\d+)*")
# Formatting the model adds, not facts: "1. Press stop", "2) ..." and "(5 items)".
_LIST_MARKER_RE = re.compile(r"(?m)^\s*(?:[-*]\s+)?(?:step\s+)?\d+[.)]\s+", re.I)
_INLINE_MARKER_RE = re.compile(r"(?<=[.:;]\s)\d+[.)]\s+(?=[A-Z])")
_REFERENCE_RE = re.compile(r"\[\d+\]")
_ITEM_COUNT_RE = re.compile(r"\(\s*\d+\s+(?:items?|total)\s*\)", re.I)

_UNITS = ("zero one two three four five six seven eight nine ten eleven twelve thirteen "
          "fourteen fifteen sixteen seventeen eighteen nineteen").split()
_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
_ORDINALS = ("zeroth first second third fourth fifth sixth seventh eighth ninth tenth "
             "eleventh twelfth").split()

_WORDS = {w: str(i) for i, w in enumerate(_UNITS)}
_WORDS |= {w: str(i) for i, w in enumerate(_ORDINALS)}
for _i, _ten in enumerate(_TENS, start=2):
    _WORDS[_ten] = str(_i * 10)
    for _j in range(1, 10):
        _WORDS[f"{_ten}-{_UNITS[_j]}"] = str(_i * 10 + _j)
_WORD_RE = re.compile(
    r"\b(" + "|".join(sorted(_WORDS, key=len, reverse=True)) + r")\b", re.I)


def _normalize(number: str) -> str:
    """'24,500' -> '24500', '85.0' -> '85', '09' -> '9'."""
    number = re.sub(r",(?=\d{3}(?:\D|$))", "", number)
    if re.fullmatch(r"\d+\.\d+", number):
        number = number.rstrip("0").rstrip(".")
    return number.lstrip("0") or "0"


def _numbers(text: str) -> set[str]:
    return {_normalize(raw) for raw in _NUMBER_RE.findall(text)}


def _time_and_date_parts(text: str) -> set[str]:
    """10 and 30 from "10:30"; 9, 6 and 2019 from "9.6.2019".

    Never splits "24,500" or "85.5": that would make "500" look supported.
    """
    parts: set[str] = set()
    for raw in _NUMBER_RE.findall(text):
        if ":" in raw or raw.count(".") > 1:
            parts |= {_normalize(part) for part in re.split("[.:]", raw)}
    return parts


_CN_DIGITS = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5,
              "六": 6, "七": 7, "八": 8, "九": 9}
_CN_UNITS = {"十": 10, "百": 100, "千": 1000}
_CN_RE = re.compile("[" + "".join(_CN_DIGITS) + "十百千万]+")


def _chinese_value(chars: str) -> int:
    """二十七 -> 27, 三千五百 -> 3500, 一万二千 -> 12000, 二〇一九 -> 2019."""
    if not set(chars) & {*_CN_UNITS, "万"}:
        return int("".join(str(_CN_DIGITS[c]) for c in chars))  # read digit by digit
    total = section = digit = 0
    for c in chars:
        if c in _CN_DIGITS:
            digit = _CN_DIGITS[c]
        elif c == "万":
            total += (section + digit) * 10000
            section = digit = 0
        else:
            section += (digit or 1) * _CN_UNITS[c]
            digit = 0
    return total + section + digit


def _chinese_numbers(text: str) -> set[str]:
    return {str(_chinese_value(m)) for m in _CN_RE.findall(text)}


def unsupported_numbers(answer: str, evidence_texts: list[str],
                        question: str = "") -> list[str]:
    """Numbers stated in `answer` that appear in neither the evidence nor the question."""
    cleaned = _REFERENCE_RE.sub(" ", _ITEM_COUNT_RE.sub(" ", answer))
    cleaned = _INLINE_MARKER_RE.sub(" ", _LIST_MARKER_RE.sub(" ", cleaned))

    known: set[str] = set()
    for text in [question, *evidence_texts]:
        known |= _numbers(text) | _time_and_date_parts(text)
        # "4.500" is 4500 in German and many other languages.
        known |= {_normalize(re.sub("[.,]", "", m))
                  for m in re.findall(r"\b\d{1,3}(?:[.,]\d{3})+\b", text)}
        # Sources may spell numbers out ("twenty-seven days", "March third").
        known |= {_WORDS[w.lower()] for w in _WORD_RE.findall(text)}
        known |= _chinese_numbers(text)
    return sorted(_numbers(cleaned) - known)
