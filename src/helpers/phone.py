import re

_ALLOWED = re.compile(r"^[\d\s().+-]+$")  # digits plus the separators people type; no letters


def normalize_phone(raw: str | None, country_code: str = "52") -> str | None:
    """Turn a typed phone number into E.164 (`+528112345678`), or None when it does not look complete.

    Keeps only the digits. Accepts 10 digits (the default country code is added) or the country code
    followed by 10 digits. remy_api matches the phone as an exact string, so one canonical form keeps
    the same person from becoming two customers.
    """
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text or not _ALLOWED.match(text):
        return None

    digits = re.sub(r"\D", "", text)
    if len(digits) == 10:
        return f"+{country_code}{digits}"
    if len(digits) == len(country_code) + 10 and digits.startswith(country_code):
        return f"+{digits}"
    return None
