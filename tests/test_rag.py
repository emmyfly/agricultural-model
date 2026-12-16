import rag


def sources(query):
    return [d["text"].split(":")[0] for d in rag.index.search(query)]


def test_classifier_label_finds_disease_entry():
    assert sources("Tomato___Late_blight")[0].startswith("TOMATO LATE BLIGHT")
    assert sources("Corn_(maize)___Common_rust_")[0].startswith("MAIZE COMMON RUST")


def test_relevant_question():
    assert sources("how do I control fall armyworm on maize")[0] == "FALL ARMYWORM"


def test_unrelated_question_returns_nothing():
    assert rag.get_context("what is the price of a car in the city") == ""


def test_stopword_only_query():
    assert rag.get_context("what is the") == ""


def test_stem_plural_matches_singular():
    assert rag.stem("prices") == rag.stem("price")
    assert rag.stem("tomatoes") == rag.stem("tomato")
