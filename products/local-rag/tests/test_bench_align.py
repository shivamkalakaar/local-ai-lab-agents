"""Offline tests for locating gold evidence text in a document as a character span."""
from bench.align import Haystack, Rules, skeleton

DOC = ("Item 7. Management's Discussion and Analysis\n"
       "Net revenue  rose to $1,234.5 million in fiscal 2023, driven by higher volumes in the Americas.\n"
       "| Segment | 2023 | 2022 |\n| Americas | 812 | 760 |\n"
       "Operating expenses were flat. Net revenue rose to $1,234.5 million in fiscal 2023 again in the summary.\n")


def span(hay, m):
    return hay.text[m.start:m.end]


def test_skeleton_maps_every_character_back():
    sk, pos = skeleton("Café ﬁnal, 1,234!")
    assert sk == "caféfinal1234"
    assert [pos[i] for i in range(len(sk))] == [0, 1, 2, 3, 5, 5, 6, 7, 8, 11, 13, 14, 15]
    assert skeleton("ABC", fold=False)[0] == "ABC"


def test_exact_match_ignores_spacing_case_and_separators():
    hay = Haystack(DOC)
    m = hay.locate("net revenue rose to 1234.5 MILLION in fiscal 2023")
    assert m.method == "exact" and m.similarity == 1.0 and m.occurrences == 2
    assert span(hay, m).startswith("Net revenue  rose to") and span(hay, m).endswith("fiscal 2023")
    assert m.start == DOC.index("Net revenue  rose")


def test_nearest_occurrence_wins_and_range_limits_the_search():
    hay = Haystack(DOC)
    second = DOC.index("Net revenue rose")
    assert hay.locate("Net revenue rose to $1,234.5 million", near=len(DOC)).start == second
    assert hay.locate("Net revenue rose to $1,234.5 million", lo=second).start == second
    assert hay.locate("Operating expenses were flat", hi=second - 40) is None


def test_edge_punctuation_is_kept_when_the_text_has_it():
    hay = Haystack(DOC)
    m = hay.locate("$1,234.5 million in fiscal 2023,")
    assert span(hay, m) == "$1,234.5 million in fiscal 2023,"
    m = hay.locate("(Americas)")
    assert span(hay, m) == "Americas"


def test_table_row_matches_across_cell_borders():
    hay = Haystack(DOC)
    m = hay.locate("Americas 812 760")
    assert span(hay, m) == "Americas | 812 | 760"


def test_fuzzy_match_accepts_small_edits_and_reports_similarity():
    hay = Haystack(DOC)
    needle = "Net revenue rose to $1,234.5 million in fiscal 2023, driven by higher volume in the Americas."
    m = hay.locate(needle, near=0)
    assert m.method == "fuzzy" and 0.9 <= m.similarity < 1.0
    assert m.start == DOC.index("Net revenue  rose") and span(hay, m).endswith("in the Americas.")


def test_fuzzy_match_refuses_low_similarity_and_short_needles():
    hay = Haystack(DOC)
    assert hay.locate("Net revenue fell to $9,999.9 million in fiscal 2021, driven by lower prices in Europe.") is None
    assert hay.locate("Americas 813") is None  # under Rules.min_fuzzy, so exact only
    assert hay.locate("Net revenue rose to $1,234.5 million in fiscal 2023, driven by higher volume in the Americas.",
                      Rules(fuzzy=False)) is None
    assert hay.locate("") is None and Haystack("").locate("anything") is None
