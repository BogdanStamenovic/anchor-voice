from anchor_voice.text import spoken_words, strip_nonverbals, turns, wer


def test_turns_dialogue():
    assert turns("[S1] Hello there. [S2] Hi! (laughs)") == [("S1", "Hello there."), ("S2", "Hi! (laughs)")]


def test_turns_plain():
    assert turns("Just one voice.") == [("S1", "Just one voice.")]


def test_spoken_words_strips_tags_and_whitelisted_nonverbals():
    assert spoken_words("[S1] Wow. (clears throat) That's bad. [S2] (sighs) Yes.") == "Wow. That's bad. Yes."
    assert strip_nonverbals("(applause) stays") == "(applause) stays"


def test_wer():
    assert wer("the cat sat", "the cat sat") == 0.0
    assert abs(wer("the cat sat", "the dog sat") - 1 / 3) < 1e-9
    assert wer("Čačak opened", "Chachak opened") == 0.0
