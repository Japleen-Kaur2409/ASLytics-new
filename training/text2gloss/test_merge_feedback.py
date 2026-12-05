from merge_feedback import merge, unknown_tokens

SIGNS = {"BATHROOM", "WHERE", "ME", "NAME", "THIS/IT"}


def entry(**kw):
    return {"english": "Where is the bathroom?", "gloss": "WHERE BATHROOM", "source": "model", "rating": "up", "signer": True, **kw}


def test_unknown_tokens_allows_fingerspelling():
    assert unknown_tokens("ME NAME fs-KERRI", SIGNS) == []
    assert unknown_tokens("ME TOILET fs-", SIGNS) == ["TOILET", "fs-"]


def test_correction_beats_thumbs_up_in_either_order():
    down = entry(rating="down", correction="BATHROOM WHERE")
    for order in ([entry(), down], [down, entry()]):
        pairs, counts, _ = merge(order, SIGNS)
        assert pairs == [{"english": "Where is the bathroom?", "gloss": "BATHROOM WHERE"}]
        assert counts["correction"] == 1 and counts["confirmed"] == 1


def test_entries_that_teach_nothing_are_only_counted():
    pairs, counts, rejected = merge(
        [entry(rating="down"), entry(source="lookup"), entry(rating="down", correction="TOILET WHERE"), {"rating": "up"}, entry(signer=False)],
        SIGNS,
    )
    assert pairs == []
    assert counts["down without correction"] == 1 and counts["up on word-by-word"] == 1
    assert counts["rejected: unknown signs"] == 1 and counts["malformed"] == 1
    assert rejected[0]["unknown"] == ["TOILET"]
    assert counts["skipped: tester does not sign ASL"] == 1


def test_non_signers_can_be_included_on_request():
    old = {k: v for k, v in entry().items() if k != "signer"}  # exported before the setting existed
    assert merge([old, entry(signer=False)], SIGNS)[0] == []
    assert len(merge([old], SIGNS, include_non_signers=True)[0]) == 1
