import json

from harness import Scripted
from e08_find_then_prove.prove import find_then_prove, judge, run_in_sandbox

MEDIAN_TEST = "from buggy import median\n\ndef test_even_count():\n    assert median([1, 2, 3, 4]) == 2.5\n"
CLAMP_TEST = "from buggy import clamp\n\ndef test_upper_end():\n    assert clamp(12, 0, 10) == 10\n"
BROKEN_TEST = "from buggy import parse_range\n\ndef test_last(:\n    assert parse_range('3-7')[-1] == 7\n"
LAZY_TEST = "def test_nothing():\n    assert False, 'is_leap_year is wrong'\n"
CRASH_TEST = "from buggy import initials\n\ndef test_empty_word():\n    assert initials('') == ''\n    assert initials(None) == ''\n"

CLAIMS = [
    {"function": "median", "claim": "an even count returns the upper middle value, not the mean"},
    {"function": "clamp", "claim": "values above high are not limited"},
    {"function": "parse_range", "claim": "the last number is left out"},
    {"function": "is_leap_year", "claim": "the year 2000 is reported as not a leap year"},
]


def test_only_a_claim_with_a_failing_test_is_reported():
    scout = Scripted(json.dumps(CLAIMS))
    prover = Scripted(MEDIAN_TEST, CLAMP_TEST, BROKEN_TEST, LAZY_TEST)

    result = find_then_prove(scout, prover)

    assert [f["function"] for f in result["findings"]] == ["median"]
    assert {d["function"]: d["reason"] for d in result["dropped"]} == {
        "clamp": "the test passes, so the claim is not reproduced",
        "parse_range": "the test is not valid Python",
        "is_leap_year": "the test never calls the function",
    }


def test_a_real_bug_stays_unreported_until_someone_proves_it():
    """parse_range and is_leap_year are really broken, but a bad test is not proof."""
    scout = Scripted(json.dumps(CLAIMS[2:]))
    prover = Scripted(
        "from buggy import parse_range\n\ndef test_last():\n    assert parse_range('3-7') == [3, 4, 5, 6, 7]\n",
        "from buggy import is_leap_year\n\ndef test_2000():\n    assert is_leap_year(2000)\n",
    )

    result = find_then_prove(scout, prover)

    assert [f["function"] for f in result["findings"]] == ["parse_range", "is_leap_year"]


def test_a_fenced_reply_is_still_run():
    scout = Scripted("```json\n" + json.dumps(CLAIMS[:1]) + "\n```")
    prover = Scripted("```python\n" + MEDIAN_TEST + "```")

    assert len(find_then_prove(scout, prover)["findings"]) == 1


def test_an_error_raised_inside_the_code_counts_as_reproduced():
    proven, reason = judge("initials", CRASH_TEST, run_in_sandbox(CRASH_TEST))

    assert proven, reason


def test_the_sandbox_has_no_network_no_secrets_and_cannot_write_outside(tmp_path):
    target = tmp_path / "escaped.txt"
    probe = f"""
import os, urllib.request
from buggy import clamp

def test_probe():
    assert clamp(1, 0, 2) == 1
    facts = []
    try:
        urllib.request.urlopen("https://example.com", timeout=5)
        facts.append("network reachable")
    except Exception:
        pass
    try:
        open({str(target)!r}, "w").write("x")
        facts.append("wrote outside")
    except Exception:
        pass
    if "OPENAI_API_KEY" in os.environ:
        facts.append("saw the api key")
    assert facts == [], facts
"""
    run = run_in_sandbox(probe)

    assert run["exit_code"] == 0, run["output"]
    assert not target.exists()


def test_a_test_that_hangs_is_cut_off():
    hang = "from buggy import clamp\n\ndef test_hang():\n    clamp(1, 0, 2)\n    while True:\n        pass\n"

    assert run_in_sandbox(hang, timeout_s=3) == {"exit_code": None, "output": "timed out"}
