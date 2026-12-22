"""Name matching (RULES.md, rules 1 and 29): hybrid names, the choice among several TRY names and the row order."""

import numpy as np
import pandas as pd

from halofs.data.ehaloph_loader import binomial, parse_synonyms, synonym_index
from halofs.data.taxonomy import merge_sources, normalize_name


def test_hybrid_names_keep_their_epithet():
    assert normalize_name("Salix x rubens Schrank") == "Salix x rubens"
    assert normalize_name("Salix \u00d7 rubens") == "Salix x rubens"
    assert normalize_name("Salix \u00d7rubens") == "Salix x rubens"
    assert normalize_name("Suaeda maritima subsp. salsa (L.) Pall.") == "Suaeda maritima"
    assert normalize_name("Atriplex  halimus L.") == "Atriplex halimus"
    assert binomial("salix", "X Rubens") == "Salix x rubens"
    assert binomial("Salix", "\u00d7 rubens") == "Salix x rubens"
    assert binomial("Atriplex", " halimus ") == "Atriplex halimus"
    assert parse_synonyms("Salix x rubens Schrank |Atriplex hastata L.") == ["Salix x rubens", "Atriplex hastata"]


def _sources():
    labels = pd.DataFrame({"species": ["Aa aa", "Cc cc", "Ee ee"], "L": [100.0, 300.0, 600.0],
                           "synonyms": [["Bb bb"], ["Dd zz", "Dd bb"], []]})
    traits = pd.DataFrame({"species": ["Bb bb", "Aa aa L.", "Dd zz", "Dd bb", "Ee ee"],
                           "height": [1.0, 2.0, 3.0, 4.0, 5.0]})
    return traits, labels


def test_accepted_name_first_then_alphabetical_synonym():
    traits, labels = _sources()
    m = merge_sources(traits, labels, synonym_index(labels)).set_index("eh_species")
    assert m.loc["Aa aa", "key"] == "Aa aa" and m.loc["Aa aa", "match"] == "name"
    assert m.loc["Cc cc", "key"] == "Dd bb" and m.loc["Cc cc", "height"] == 4.0
    assert len(m) == 3


def test_row_order_is_numpy_quicksort_of_the_match_type():
    # More than 16 rows, where numpy's quicksort is no longer stable: the published row order is that
    # sort's order, whatever routine pandas would use for the text column.
    rng = np.random.default_rng(0)
    names = [f"Gen{i:02d} sp" for i in range(60)]
    syn = [i for i in range(60) if rng.random() < 0.5]
    labels = pd.DataFrame({"species": [f"Acc{i:02d} sp" if i in syn else n for i, n in enumerate(names)],
                           "L": np.arange(60.0), "synonyms": [[n] if i in syn else [] for i, n in enumerate(names)]})
    traits = pd.DataFrame({"species": names, "height": np.arange(60.0)})
    m = merge_sources(traits, labels, synonym_index(labels))
    t = pd.DataFrame({"key": names, "match": ["synonym" if i in syn else "name" for i in range(60)]})
    expected = t["key"].to_numpy()[np.argsort(t["match"].to_numpy(dtype=object), kind="quicksort")]
    assert list(m["key"]) == list(expected)
    assert list(m["key"]) != list(t.sort_values("match", kind="stable")["key"])
