import numpy as np

from digest.corrupt import corrupt_name, corrupt_number, names, numbers, shifted

CLAIM = "LoRA improves ImageNet top-1 from 76.3% to 81.2% with 0.85 F1 on GPT-4 in 2024."


def test_numbers_skip_years_and_name_suffixes():
    assert [m.group(1) for m in numbers(CLAIM)] == ["76.3", "81.2", "0.85"]


def test_shifted_keeps_format_and_changes_value():
    assert shifted("81.2") == "64.2"
    assert shifted("0.85") == "0.51"
    assert shifted("4,5") == "27,5"
    assert shifted("12") == "35"
    assert shifted("1500") == "2700"


def test_corrupt_number_is_deterministic_and_changes_one_number():
    first = corrupt_number(CLAIM, np.random.default_rng(3))
    again = corrupt_number(CLAIM, np.random.default_rng(3))
    assert first == again and first != CLAIM
    assert sum(a != b for a, b in zip(first.split(), CLAIM.split(), strict=True)) == 1
    assert corrupt_number("no digits here", np.random.default_rng(0)) is None


def test_corrupt_name_uses_names_absent_from_source():
    assert names(CLAIM) == ["F1", "GPT-4", "ImageNet", "LoRA"]
    changed = corrupt_name(
        CLAIM, ["BERT", "CIFAR-10"], "paper text mentions bert", np.random.default_rng(0)
    )
    assert "CIFAR-10" in changed and "BERT" not in changed
    assert corrupt_name("plain words only", ["BERT"], "", np.random.default_rng(0)) is None
