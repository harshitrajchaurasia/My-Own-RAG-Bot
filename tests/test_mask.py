"""Offline check of the PII Shield masking in ingest: python -m pytest tests (no keys, no network)."""
import re

import pytest

from app import rag


class Resp:
    def __init__(self, text): self.text = text
    def raise_for_status(self): pass
    def json(self): return {"redacted_text": self.text}


def fake_shield(url, json, timeout):
    """What PII Shield does to these words: masks contact details, and (wrongly) a product name as [NAME]."""
    t = json["text"]
    for word, tok in (("jane@acme.com", "[EMAIL]"), ("415 555 0199", "[PHONE]"), ("123-45-6789", "[SSN]"),
                      ("Jane Cooper", "[NAME]"), ("Anthropic Claude", "[NAME]")):
        t = t.replace(word, tok)
    return Resp(t.strip())


def test_contact_details_masked_names_kept(monkeypatch):
    monkeypatch.setattr(rag, "PII_SHIELD_URL", "http://shield")
    text = "Contract with Jane Cooper (jane@acme.com, 415 555 0199), SSN 123-45-6789.\nRuns on Anthropic Claude.\n"
    out, n = rag.mask_pii(text, post=fake_shield)
    assert out == "Contract with Jane Cooper ([EMAIL], [PHONE]), SSN [SSN].\nRuns on Anthropic Claude.\n" and n == 3


def test_long_text_is_sent_in_pieces_and_joins_back(monkeypatch):
    monkeypatch.setattr(rag, "PII_SHIELD_URL", "http://shield")
    sizes = []
    text = ("Call jane@acme.com about line %d.\n" * 4000) % tuple(range(4000))
    out, n = rag.mask_pii(text, post=lambda url, json, timeout: sizes.append(len(json["text"])) or fake_shield(url, json, timeout))
    assert max(sizes) <= rag._MASK_PIECE and len(sizes) > 1
    assert out == text.replace("jane@acme.com", "[EMAIL]") and n == 4000


def test_fails_closed(monkeypatch):
    monkeypatch.setattr(rag, "PII_SHIELD_URL", "http://shield")
    def down(*a, **k): raise ConnectionError("refused")
    with pytest.raises(ValueError, match="wasn't added"):
        rag.mask_pii("jane@acme.com", post=down)


def test_off_without_url(monkeypatch):
    monkeypatch.setattr(rag, "PII_SHIELD_URL", "")
    assert rag.mask_pii("jane@acme.com") == ("jane@acme.com", 0)
