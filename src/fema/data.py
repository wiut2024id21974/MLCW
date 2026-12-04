"""loading + cleaning + joining the two OpenFEMA files"""
from __future__ import annotations
from pathlib import Path
import pandas as pd

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
REGISTRATIONS_FILE = "IndividualsAndHouseholdsProgramValidRegistrations.csv"
DECLARATIONS_FILE = "disaster_declarations_4827.csv"

# read these as text, otherwise leading zeros disappear (01234 -> 1234)
_STR_COLUMNS = {"fips": str, "censusGeoid": str, "damagedZipCode": str,
                "grossIncome": str, "householdComposition": str}
_REG_DATES = ["appliedDate", "declarationDate"]
_DECL_COLUMNS = ["incidentBeginDate", "lastIAFilingDate", "designatedArea"]
_RECORD_ONLY = {"id", "lastRefresh"}  # these differ between copies of the same application


def load_raw(raw_dir: Path = RAW_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """reads both csv files as downloaded"""
    reg = pd.read_csv(Path(raw_dir) / REGISTRATIONS_FILE, dtype=_STR_COLUMNS, low_memory=False)
    decl = pd.read_csv(Path(raw_dir) / DECLARATIONS_FILE, dtype=str)
    return reg, decl


def clean_registrations(df: pd.DataFrame) -> pd.DataFrame:
    """fixes the stuff found in the EDA.

    4 rows are from South Carolina (outside the disaster) so they are dropped. Duplicates =
    same in every field except id/lastRefresh, keep the first one. fips padded to 5 chars
    so the join works, income "0" gets its own category, dates parsed.
    """
    out = df[df["damagedStateAbbreviation"] == "NC"].copy()
    out = out.drop_duplicates(subset=[c for c in out.columns if c not in _RECORD_ONLY])
    out["fips"] = out["fips"].astype(str).str.zfill(5)
    out["grossIncome"] = out["grossIncome"].replace({"0": "No income reported"})  # can mean no income OR not said
    for col in _REG_DATES:
        if col in out:
            out[col] = pd.to_datetime(out[col], utc=True)
    return out.reset_index(drop=True)


def join_sources(reg: pd.DataFrame, decl: pd.DataFrame) -> pd.DataFrame:
    """left join of the declaration info onto every application, key = 5 digit county fips.

    left join so nothing gets lost - applications from undeclared counties stay in with
    declared_county = False
    """
    d = decl.copy()
    d["fips"] = d["fipsStateCode"].str.zfill(2) + d["fipsCountyCode"].str.zfill(3)  # state(2) + county(3)
    for col in ["incidentBeginDate", "lastIAFilingDate"]:
        d[col] = pd.to_datetime(d[col], utc=True)
    tribal = d["fipsCountyCode"].str.zfill(3) == "000"
    by_fips = d[~tribal].drop_duplicates("fips")[["fips", *_DECL_COLUMNS]]

    # many_to_one -> crashes if a county has 2 declaration rows (would duplicate applications)
    out = reg.merge(by_fips, on="fips", how="left", indicator=True, validate="many_to_one")
    out["declared_county"] = out.pop("_merge") == "both"

    # tribal area has county code 000 so fips can't match it.
    # these applicants put the tribal area name in `county` but their home county in `fips`,
    # so match them by name instead (this overwrites the fips match)
    if "county" in out and tribal.any():
        by_area = d[tribal].drop_duplicates("designatedArea").set_index("designatedArea")
        hit = out["county"].isin(by_area.index)
        for col in _DECL_COLUMNS:
            src = by_area.index.to_series() if col == "designatedArea" else by_area[col]
            out.loc[hit, col] = out.loc[hit, "county"].map(src)
        out.loc[hit, "declared_county"] = True
    return out


def build_dataset(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """load -> clean -> join, one row per application"""
    reg, decl = load_raw(raw_dir)
    return join_sources(clean_registrations(reg), decl)
