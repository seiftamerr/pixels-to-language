from collections import Counter

from src.data import captions as C


def test_split_description_handles_blank_lines_and_none():
    assert C.split_description("a bird\n\n  another bird \n") == ["a bird", "another bird"]
    assert C.split_description(None) == []
    assert C.split_description(["x", " ", "y"]) == ["x", "y"]


def test_normalize_caption():
    assert C.normalize_caption("This Bird, is BROWN!!  with a  Crest.") == "this bird is brown with a crest"
    assert C.normalize_caption("café bird") == "cafe bird"
    assert C.normalize_caption("black & white") == "black and white"


def test_clean_captions_filters_short_dedups_and_fixes_typos():
    raw = ["This bird is red.", "this bird is red", "bird", "this bird has a wiht beak"]
    out = C.clean_captions(raw, typo_map={"wiht": "with"})
    assert out == ["this bird is red", "this bird has a with beak"]


def test_find_probable_typos_is_conservative():
    counter = Counter({"with": 500, "wiht": 1, "wing": 300, "wings": 400, "beak": 200, "xyzzy": 1})
    tm = C.find_probable_typos(counter, common_min_freq=50)
    assert tm.get("wiht") == "with"
    assert "xyzzy" not in tm          # nothing close -> untouched
    assert "wing" not in tm and "wings" not in tm  # frequent real words are never "corrected"


def test_noisy_detection():
    problems = C.find_noisy_captions(["ok bird with a beak and wings", "x", "café bird with 3 wings"])
    assert len(problems["empty_or_too_short"]) == 1
    assert len(problems["non_ascii"]) == 1
    assert len(problems["contains_digits"]) == 1


def test_typo_filter_keeps_real_words_and_inflections():
    from src.data.captions import filter_typo_map, is_inflection

    m = {"bald": "band", "talon": "talons", "whte": "white", "borwn": "brown", "mixes": "mixed"}
    assert is_inflection("talon", "talons") and not is_inflection("whte", "white")
    out = filter_typo_map(m, dictionary={"bald", "talon", "band", "white", "brown"})
    assert out == {"whte": "white", "borwn": "brown", "mixes": "mixed"}
