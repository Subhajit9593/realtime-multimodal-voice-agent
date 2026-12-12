from voice_agent.metrics.accuracy import score_multiple_choice as score


def pred(answer: str, options: list[str]) -> int | None:
    return score(answer, options, 0).predicted


def test_negation_is_not_ignored():
    opts = [
        "They are not transparent.",
        "They are semi-transparent or mixed.",
        "They are transparent.",
    ]
    assert pred("They are not transparent", opts) == 0
    assert pred("They are transparent.", opts) == 2


def test_contractions_and_yes_no():
    opts = ["Yes, the person can close the door.", "The person didn't attempt it.",
            "No, the person cannot close the door."]  # fmt: skip
    assert pred("No, the person cannot close the door", opts) == 2
    assert pred("Yes.", opts) == 0
    assert pred("The person did not attempt it.", opts) == 1


def test_reading_all_options_back_is_unclear():
    opts = ["circle, square", "cube, star", "heart, oval"]
    assert pred("circle, square, cube, star, or heart, oval", opts) is None


def test_option_nested_in_a_longer_option_does_not_count():
    opts = ["hexagon", "hexagon, hexagon, circle", "heart"]
    assert pred("The person drew hexagon, hexagon, circle.", opts) == 1


def test_negated_mention_does_not_choose_the_option():
    opts = ["static or shaking", "moving", "I don't know"]
    assert pred("The camera is not moving, it is static.", opts) == 0
    assert pred("I do not know.", opts) == 2


def test_falls_back_to_word_overlap():
    opts = ["the water seems cold", "the water seems hot", "no water was poured"]
    assert pred("The water is hot.", opts) == 1
    assert pred("It looks cold.", opts) == 0
    assert pred("Three.", ["2", "4", "3"]) == 2
