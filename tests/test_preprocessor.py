from preprocessor import preprocess


def test_pidgin_phrases_translated():
    assert preprocess("wetin make my ugu dey yellow") == "what make my ugu (fluted pumpkin) is yellow"
    assert preprocess("my rogo don rot") == "my rogo (cassava) has rotted"


def test_multiword_local_name():
    assert "ata rodo (scotch bonnet pepper)" in preprocess("I want ata rodo seeds")


def test_common_english_words_untouched():
    assert preprocess("will this fit my plot") == "will this fit my plot"
    assert preprocess("I have plenty water") == "I have plenty water"


def test_punctuation_and_case():
    assert preprocess("Agbado, abeg!") == "Agbado (maize), please!"


def test_empty():
    assert preprocess("") == ""
