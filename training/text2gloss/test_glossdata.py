from glossdata import Canonical, as_auto_caption, bucket, repair_gloss, repair_spelling, source_words, split
from metrics import chrf, order_score, score, token_f1


def test_split_depends_only_on_the_sentence():
    assert bucket("Hello, my name is Sam.") == bucket("hello my name is sam")
    pairs = [{"english": f"sentence number {i}", "gloss": "X"} for i in range(2000)]
    sets = split(pairs)
    assert sum(len(v) for v in sets.values()) == 2000
    assert 90 < len(sets["test"]) < 200 and 30 < len(sets["dev"]) < 100
    assert not {p["english"] for p in sets["test"]} & {p["english"] for p in sets["train"]}


def test_canonical_maps_variants_and_spells_signs_without_a_clip():
    canonical = Canonical(["HOW1", "HOW2", "APPLE", "APPLE2", "THIS/IT", "ME"])
    assert canonical.gloss("ME HOW2 APPLE2 fs-kerri") == "ME HOW1 APPLE fs-KERRI"
    assert canonical.gloss("ME STOMACH X") == "ME fs-STOMACH"


def test_spelling_repair_matches_the_extension():
    words = source_words("Today LLMs power most new chatbots, code assistants and AI agents.")
    assert repair_spelling("CATHBOWS", words) == "CHATBOTS"
    assert repair_spelling("INDEFENSE", source_words("That process is called inference.")) == "INFERENCE"
    assert repair_spelling("TOKEN", source_words("from tokenization and GPU batching")) == "TOKENIZATION"
    assert repair_spelling("KERRI", source_words("Hi, I'm Kerri.")) == "KERRI"
    assert repair_spelling("TV", source_words("Turn on the television.")) == "TV"
    assert repair_spelling("VEGETABLE", source_words("A model doesn't know how.")) is None
    assert repair_gloss("fs-VEGETABLE KNOW fs-MODLE", "A model doesn't know how.") == "KNOW fs-MODEL"


def test_auto_caption_copy():
    assert as_auto_caption("Hi, I'm Kerri — at Zebra!") == "hi i'm kerri at zebra"


def test_metrics():
    assert token_f1("A B C", "A B C") == 1 and token_f1("A B", "C D") == 0
    assert order_score("A B C", "A B C") == 1
    assert order_score("C B A", "A B C") < token_f1("C B A", "A B C")
    assert chrf("ME LIKE APPLE1", "ME LIKE APPLE") > 0.8 > chrf("YOU WANT PIPE", "ME LIKE APPLE")
    result = score(["ME fs-SAM X"], ["ME fs-SAM"], ["I am Sam"], {"ME"})
    assert result["exact_match"] == 0 and result["spelling_from_sentence"] == 1 and result["signs_playable"] == 0.5
