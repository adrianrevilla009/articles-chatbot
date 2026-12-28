import pytest

from shared.pii import MASK, find_pii, mask_pii, scrub_pii


@pytest.mark.parametrize("text, kind", [
    ("Write to jane.doe@example.com today", "email"),
    ("Card 4111 1111 1111 1111 was charged", "card"),
    ("Account DE89 3704 0044 0532 0130 00", "iban"),
    ("Call +34 612 345 678 now", "phone"),
    ("From 192.168.10.25 last night", "ip"),
    ("My DNI is 12345678Z", "national_id"),
])
def test_each_kind_is_found(text, kind):
    assert kind in {k for _, _, k in find_pii(text)}


@pytest.mark.parametrize("text", [
    "Revenue rose 12% to 4,200,000,000 dollars in 2026",
    "The X9 has 192 GB of memory and costs 31,500 dollars",
    "Chief executive Maria Olsen said the plan starts on 2026-11-03",  # names are kept on purpose
    "Version 4111111111111112 of the file",                             # fails the card checksum
])
def test_news_content_is_left_alone(text):
    assert find_pii(text) == ()


def test_mask_keeps_length_and_scrub_names_the_kind():
    text = "Mail jo@example.org or a@example.com."
    masked, kinds = mask_pii(text)
    assert len(masked) == len(text) and kinds == ["email"] and "@" not in masked
    assert masked.startswith("Mail " + MASK) and masked.endswith(".")
    assert scrub_pii(text)[0] == "Mail [EMAIL] or [EMAIL]."
