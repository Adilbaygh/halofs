import numpy as np
import pytest

from halofs.data.ehaloph_loader import parse_salinity, parse_synonyms, split_multi, to_mm


def test_split_and_parse():
    toks = split_multi('25 dS/m |400 mM |35.5 PSU')
    assert toks == ["25 dS/m", "400 mM", "35.5 PSU"]
    assert parse_salinity("5.1 ds/m") == (5.1, "dS/m")
    assert parse_salinity("12,5 %") == (12.5, "%")
    assert parse_salinity("abc") is None


def test_unit_conversion():
    assert to_mm(4, "dS/m") == pytest.approx(40)
    assert to_mm(58440, "mg/L") == pytest.approx(1000)
    assert to_mm(1, "%") == pytest.approx(171.1, abs=0.1)


def test_synonyms():
    assert parse_synonyms("Puccinellia peisonis  |Puccinellia festuciformis var. intermedia") == \
        ["Puccinellia peisonis", "Puccinellia festuciformis"]
    assert parse_synonyms("Dilivaria volubilis.") == ["Dilivaria volubilis"]
