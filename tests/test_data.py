import pandas as pd

from fema.data import clean_registrations, join_sources


def _reg(**cols):
    base = {
        "damagedStateAbbreviation": ["NC"],
        "fips": ["37199"],
        "grossIncome": ["$30,001-$60,000"],
        "appliedDate": ["2024-10-31T00:00:00.000Z"],
        "declarationDate": ["2024-09-28T00:00:00.000Z"],
    }
    base.update(cols)
    n = max(len(v) for v in base.values())
    return pd.DataFrame({k: (v * n if len(v) == 1 else v) for k, v in base.items()})


def _decl():
    return pd.DataFrame({
        "fipsStateCode": ["37", "37", "37"],
        "fipsCountyCode": ["199", "199", "000"],
        "incidentBeginDate": ["2024-09-25T00:00:00.000Z"] * 3,
        "lastIAFilingDate": ["2025-04-07T00:00:00.000Z"] * 3,
        "designatedArea": ["Yancey (County)", "Yancey (County)", "Eastern Band of Cherokee Indians"],
    })


def test_clean_drops_non_nc():
    out = clean_registrations(_reg(damagedStateAbbreviation=["NC", "NC", "SC"], fips=["37199", "37183", "45089"]))
    assert len(out) == 2
    assert (out["damagedStateAbbreviation"] == "NC").all()


def test_clean_income_zero_category():
    out = clean_registrations(_reg(grossIncome=["0"]))
    assert out.loc[0, "grossIncome"] == "No income reported"


def test_clean_pads_fips_and_parses_dates():
    out = clean_registrations(_reg(fips=["7199"]))
    assert out.loc[0, "fips"] == "07199"
    assert pd.api.types.is_datetime64_any_dtype(out["appliedDate"])


def test_join_preserves_row_count():
    reg = clean_registrations(_reg(fips=["37199", "37183"]))
    out = join_sources(reg, _decl())
    assert len(out) == len(reg)
    assert out["declared_county"].tolist() == [True, False]
    assert out.loc[0, "designatedArea"] == "Yancey (County)"
    assert pd.api.types.is_datetime64_any_dtype(out["incidentBeginDate"])


def test_join_matches_tribal_applicants_by_area_name():
    # Tribal applicants carry their physical county FIPS, which may or may not be declared,
    # but they applied under the tribal declaration (county code 000). They are matched by
    # the area name first, whatever their home county.
    reg = clean_registrations(_reg(fips=["37199", "37001", "37183", "37199"],
                                   county=["Yancey (County)", "Eastern Band of Cherokee Indians",
                                           "Wake (County)", "Eastern Band of Cherokee Indians"]))
    out = join_sources(reg, _decl())
    assert len(out) == 4
    assert out["declared_county"].tolist() == [True, True, False, True]
    assert out["designatedArea"].tolist()[1::2] == ["Eastern Band of Cherokee Indians"] * 2
    assert out["incidentBeginDate"].notna().tolist() == [True, True, False, True]


def test_clean_drops_exact_duplicate_registrations():
    # Same registration submitted twice: identical except the record id and refresh time.
    reg = _reg(id=["a", "b", "c"], lastRefresh=["t1", "t2", "t1"], fips=["37199", "37199", "37183"])
    out = clean_registrations(reg)
    assert out["id"].tolist() == ["a", "c"]
