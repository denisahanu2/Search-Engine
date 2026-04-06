import pandas as pd
import ast
import pycountry

REGION_MAPPING = {
        'europe': ['se', 'no', 'dk', 'fi', 'is', 'de', 'at', 'ch', 'fr', 'be', 'nl', 'lu', 'ie', 'gb', 'it', 'es', 'pt', 'gr', 'hr', 'ro', 'pl', 'ua', 'lt', 'cz', 'sk', 'hu', 'bg', 'lv', 'ee', 'md', 'si'],
        'scandinavia': ['se', 'no', 'dk'],
        'baltics': ['ee', 'lv', 'lt'],
        'northern europe': ['se', 'no', 'dk', 'fi', 'is', 'ie', 'gb', 'ee', 'lv', 'lt'],
        'dach': ['de', 'at', 'ch'],
        'central europe': ['pl', 'cz', 'sk', 'hu', 'at'],
        'benelux': ['be', 'nl', 'lu'],
        'western europe': ['fr', 'be', 'nl', 'lu', 'mc', 'de', 'at', 'ch'],
        'southern europe': ['it', 'es', 'pt', 'gr', 'hr', 'mt', 'ad', 'sm', 'va'],
        'eastern europe': ['ro', 'pl', 'ua', 'lt', 'cz', 'sk', 'hu', 'bg', 'lv', 'ee', 'md', 'by'],
        'balkans': ['al', 'ba', 'bg', 'gr', 'hr', 'me', 'mk', 'rs', 'si', 'ro'],

        'america': ['us', 'ca', 'br', 'ar', 'cl'],
        'north america': ['us', 'ca'],
        'south america': ['br', 'ar', 'cl'],

        'asia': ['cn', 'jp', 'kr', 'tw', 'hk', 'sg', 'vn', 'id', 'in'],
        'east asia': ['cn', 'jp', 'kr', 'tw', 'hk'],
        'south-east asia': ['sg', 'vn', 'id'],
        'south asia': ['in'],

        'oceania': ['au', 'nz'],

        'middle-east': ['tr', 'kw'],

        'africa': ['eg']
    }

LOCATION_ALIASES = {
    "us": "united states",
    "usa": "united states",
    "u.s.": "united states",
    "uk": "united kingdom",
    "u.k.": "united kingdom"
}

def safe_literal_eval(value):
    if isinstance(value, (dict, list)):
        return value
    if not isinstance(value, str):
        return None
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return None

def join_list_field(value) -> str:
    return " ".join(value) if isinstance(value, list) else ""

def get_country_name(code: str) -> str | None:
    if pd.isna(code) or not isinstance(code, str):
        return None

    code = code.strip().lower()
    country = pycountry.countries.get(alpha_2=code)
    return country.name if country else None

def get_regions_from_country_code(code: str) -> list[str] | None:
    if pd.isna(code) or not isinstance(code, str):
        return None

    code = code.strip().lower()
    matched_regions = [region for region, countries in REGION_MAPPING.items() if code in countries]
    return matched_regions if matched_regions else None

def get_country_code_from_name(country_name: str) -> str | None:
    if not country_name or not isinstance(country_name, str):
        return None

    country_name = normalize_location_name(country_name)
    if not country_name:
        return None

    for country in pycountry.countries:
        if country.name.lower() == country_name:
            return country.alpha_2.lower()

    return None

def normalize_location_name(location: str) -> str | None:
    if not location or not isinstance(location, str):
        return None
    location = location.strip().lower()
    return LOCATION_ALIASES.get(location, location)

def build_known_locations_set() -> set[str]:
    known_locations = set(REGION_MAPPING.keys())

    for codes in REGION_MAPPING.values():
        for code in codes:
            country = get_country_name(code)
            if country:
                known_locations.add(country.lower())

    known_locations.update(LOCATION_ALIASES.keys())
    known_locations.update(LOCATION_ALIASES.values())

    return known_locations

def address_normalization(df: pd.DataFrame) -> pd.DataFrame:
    df['address'] = df['address'].apply(safe_literal_eval)

    df['country_code'] = df['address'].apply(
        lambda x: x.get('country_code') if isinstance(x, dict) and x.get("country_code") else None
    )

    df['country_name'] = df['country_code'].apply(get_country_name)

    df['region_name'] = df['address'].apply(
        lambda x: x.get('region_name') if isinstance(x, dict) else None
    )

    df['town'] = df['address'].apply(
        lambda x: x.get('town') if isinstance(x, dict) else None
    )

    df['regions_from_country'] = df['country_code'].apply(get_regions_from_country_code)

    return df.drop(columns = ["address"], errors = "ignore")

def primary_naics_normalization(df: pd.DataFrame) -> pd.DataFrame:
    df['primary_naics'] = df['primary_naics'].apply(safe_literal_eval)

    df['primary_naics_code'] = df['primary_naics'].apply(
        lambda x: x.get('code') if isinstance(x, dict) else None
    )

    df['primary_naics_label'] = df['primary_naics'].apply(
        lambda x: x.get('label') if isinstance(x, dict) else None
    )

    df['primary_naics_share'] = df['primary_naics'].apply(
        lambda x: x.get('share') if isinstance(x, dict) else None
    )

    return df.drop(columns = ['primary_naics'], errors = "ignore")

def secondary_naics_normalization(df: pd.DataFrame) -> pd.DataFrame:
    df['secondary_naics'] = df['secondary_naics'].apply(
        lambda x: safe_literal_eval(x) if isinstance(x, str) else x if isinstance(x, dict) else None
    )

    df['secondary_naics_code'] = df['secondary_naics'].apply(
        lambda x: x.get("code") if isinstance(x, dict) else []
    )

    df['secondary_naics_label'] = df['secondary_naics'].apply(
        lambda x: x.get("label") if isinstance(x, dict) else []
    )

    df['secondary_naics_share'] = df['secondary_naics'].apply(
        lambda x: x.get("share") if isinstance(x, dict) else []
    )

    return df.drop(columns = ['secondary_naics'], errors = "ignore")

def lists_normalization(df):
    df['business_model_text'] = df['business_model'].apply(join_list_field)
    df['target_markets_text'] = df['target_markets'].apply(join_list_field)
    df['core_offerings_text'] = df['core_offerings'].apply(join_list_field)
    return df