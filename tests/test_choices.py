from voice_agent.llm.choices import parse_choices


def test_serial_comma_list():
    c = parse_choices("Where is the person? Is it Outdoors, Indoors in the kitchen, or a car?")
    assert c is not None
    assert c.stem == "Where is the person?"
    assert c.options == ("Outdoors", "Indoors in the kitchen", "a car")


def test_options_containing_or_stay_whole():
    c = parse_choices("Is the camera moving? Is it static or shaking, moving, or I don't know?")
    assert c is not None and c.options == ("static or shaking", "moving", "I don't know")


def test_two_options_and_missing_serial_comma():
    assert parse_choices("Is it red or blue?").options == ("red", "blue")
    assert parse_choices("Is it watch, blue purse or red pen?").options == (
        "watch",
        "blue purse",
        "red pen",
    )


def test_one_option_per_sentence_as_whisper_writes_it():
    c = parse_choices("Where is he? Is it indoors in the kitchen? Outdoors? Or in a car?")
    assert c is not None and c.options == ("indoors in the kitchen", "Outdoors", "in a car")


def test_yes_and_but_clauses_belong_to_their_option():
    c = parse_choices(
        "Was it plugged in? Is it yes, the person plugged it in during the video, no, it was "
        "never plugged in at all, or yes, it was already plugged in at the start?"
    )
    assert c is not None and c.options == (
        "yes, the person plugged it in during the video",
        "no, it was never plugged in at all",
        "yes, it was already plugged in at the start",
    )
    c = parse_choices("Is it they tried, but failed, or they did not try?")
    assert c is not None and c.options == ("they tried, but failed", "they did not try")


def test_no_list_means_a_free_answer():
    assert parse_choices("What colour is the cup?") is None
    assert parse_choices("Is the door open or closed?") is None  # no cue: not parsed
    assert parse_choices("Is it a, b, c, d, e, or f?") is None  # more than 5: not a clear list
    assert parse_choices("What was the order? Is it posed or...") is None  # cut off
    assert parse_choices("What was the order? Is it") is None


def test_prompt_and_answer():
    c = parse_choices("What is he holding? Is it a cup, a pen, or a phone?")
    assert c.prompt("ignored") == (
        "What is he holding?\nA. a cup\nB. a pen\nC. a phone\n"
        "Answer with the option's letter from the given choices directly."
    )
    assert c.letters() == ["A", "B", "C"]
    assert c.answer("B") == "a pen"
    assert c.answer("C. a phone") == "a phone"
    assert c.answer("D") is None and c.answer("") is None


def test_natural_phrasing_without_a_clear_list_is_answered_freely():
    # review M6: these used to be forced choices between pieces of the sentence
    assert parse_choices("Is it raining, John?") is None  # no "or": not a list
    assert parse_choices("Is it safe, do you think?") is None
    assert parse_choices("Is it possible to see whether he opens or closes the door?") is None
    c = parse_choices("Do you think it is a cup, a pen, or a phone?")
    assert c is not None and c.options == ("a cup", "a pen", "a phone")
    assert parse_choices("Is it they have handles or they don't have handles?").options == (
        "they have handles",
        "they don't have handles",
    )
