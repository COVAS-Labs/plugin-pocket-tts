"""Language-aware text normalization for Pocket TTS ONNX inference.

Pocket TTS maps SentencePiece subword tokens directly to audio latents without
a G2P/phoneme frontend. Smaller English models (18M/7M/2M) struggle with
alphanumeric callsigns, decimals, negatives, and large numbers, while several
non-English bundles lack native digit pieces in their SentencePiece vocabularies
entirely. This module converts codes and numbers into natural spoken text before
tokenization while leaving normal prose, acronyms, and hyphenated words intact.
"""

from __future__ import annotations

import re
from typing import Optional

try:
    from num2words import num2words as _num2words
except ImportError:
    _num2words = None


_LANGUAGE_PREFIX_MAP = (
    ("german", "de"),
    ("de", "de"),
    ("spanish", "es"),
    ("es", "es"),
    ("french", "fr"),
    ("fr", "fr"),
    ("italian", "it"),
    ("it", "it"),
    ("portuguese", "pt"),
    ("pt", "pt"),
    ("dutch", "nl"),
    ("nl", "nl"),
    ("english", "en"),
    ("en", "en"),
)

_DIGIT_WORDS: dict[str, tuple[str, ...]] = {
    "en": ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"),
    "de": ("null", "eins", "zwei", "drei", "vier", "fünf", "sechs", "sieben", "acht", "neun"),
    "es": ("cero", "uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve"),
    "fr": ("zéro", "un", "deux", "trois", "quatre", "cinq", "six", "sept", "huit", "neuf"),
    "it": ("zero", "uno", "due", "tre", "quattro", "cinque", "sei", "sette", "otto", "nove"),
    "pt": ("zero", "um", "dois", "três", "quatro", "cinco", "seis", "sete", "oito", "nove"),
    "nl": ("nul", "een", "twee", "drie", "vier", "vijf", "zes", "zeven", "acht", "negen"),
}

_POINT_WORDS = {
    "en": "point",
    "de": "Komma",
    "es": "coma",
    "fr": "virgule",
    "it": "virgola",
    "pt": "vírgula",
    "nl": "komma",
}

_MINUS_WORDS = {
    "en": "minus",
    "de": "minus",
    "es": "menos",
    "fr": "moins",
    "it": "meno",
    "pt": "menos",
    "nl": "min",
}

_PLUS_WORDS = {
    "en": "plus",
    "de": "plus",
    "es": "más",
    "fr": "plus",
    "it": "più",
    "pt": "mais",
    "nl": "plus",
}

_PERCENT_WORDS = {
    "en": "percent",
    "de": "Prozent",
    "es": "por ciento",
    "fr": "pour cent",
    "it": "per cento",
    "pt": "por cento",
    "nl": "procent",
}

_VERSION_WORDS = {
    "en": "version",
    "de": "Version",
    "es": "versión",
    "fr": "version",
    "it": "versione",
    "pt": "versão",
    "nl": "versie",
}

_DEGREE_WORDS = {
    "en": ("degrees", "degrees Celsius", "degrees Fahrenheit"),
    "de": ("Grad", "Grad Celsius", "Grad Fahrenheit"),
    "es": ("grados", "grados Celsius", "grados Fahrenheit"),
    "fr": ("degrés", "degrés Celsius", "degrés Fahrenheit"),
    "it": ("gradi", "gradi Celsius", "gradi Fahrenheit"),
    "pt": ("graus", "graus Celsius", "graus Fahrenheit"),
    "nl": ("graden", "graden Celsius", "graden Fahrenheit"),
}

_CURRENCY_NAMES: dict[str, dict[str, tuple[str, str]]] = {
    "en": {"$": ("dollar", "dollars"), "€": ("euro", "euros"), "£": ("pound", "pounds")},
    "de": {"$": ("Dollar", "Dollar"), "€": ("Euro", "Euro"), "£": ("Pfund", "Pfund")},
    "es": {"$": ("dólar", "dólares"), "€": ("euro", "euros"), "£": ("libra", "libras")},
    "fr": {"$": ("dollar", "dollars"), "€": ("euro", "euros"), "£": ("livre", "livres")},
    "it": {"$": ("dollaro", "dollari"), "€": ("euro", "euro"), "£": ("sterlina", "sterline")},
    "pt": {"$": ("dólar", "dólares"), "€": ("euro", "euros"), "£": ("libra", "libras")},
    "nl": {"$": ("dollar", "dollar"), "€": ("euro", "euro"), "£": ("pond", "pond")},
}

_DECIMAL_COMMA_LANGS = {"de", "es", "fr", "it", "pt", "nl"}

_ROMAN_TO_INT = {
    "I": 1,
    "II": 2,
    "III": 3,
    "IV": 4,
    "V": 5,
    "VI": 6,
    "VII": 7,
    "VIII": 8,
    "IX": 9,
    "X": 10,
}

# Known uppercase unit/suffix tokens that should stay attached to a multi-digit
# cardinal number (separated by a space) rather than being spelled digit-by-digit.
_UPPER_UNIT_SUFFIXES = {
    "LY",
    "LS",
    "AU",
    "KM",
    "MM",
    "CM",
    "MW",
    "KW",
    "GW",
    "TW",
    "HZ",
    "KHZ",
    "MHZ",
    "GHZ",
    "GB",
    "MB",
    "KB",
    "TB",
    "PB",
    "FPS",
    "MPH",
    "KPH",
    "RPM",
    "PSI",
    "BAR",
    "AM",
    "PM",
    "UTC",
    "GMT",
    "CR",
    "HP",
    "XP",
    "KG",
    "MG",
    "ML",
    "DL",
    "CL",
    "PC",
    "W",
    "V",
    "M",
    "C",
    "F",
    "K",
}

# Lowercase/mixed measurement suffixes attached directly to numbers (e.g. 50km, 12kHz)
_ATTACHED_UNIT_EXPANSIONS: dict[str, dict[str, str]] = {
    "en": {
        "km": "kilometers",
        "cm": "centimeters",
        "mm": "millimeters",
        "m": "meters",
        "ms": "milliseconds",
        "min": "minutes",
        "s": "seconds",
        "h": "hours",
        "hz": "hertz",
        "khz": "kilohertz",
        "mhz": "megahertz",
        "ghz": "gigahertz",
        "ly": "light years",
        "ls": "light seconds",
        "kg": "kilograms",
        "mg": "milligrams",
        "g": "grams",
        "ml": "milliliters",
        "kw": "kilowatts",
        "mw": "megawatts",
        "gw": "gigawatts",
        "kb": "kilobytes",
        "mb": "megabytes",
        "gb": "gigabytes",
        "tb": "terabytes",
        "fps": "F P S",
        "mph": "miles per hour",
        "kph": "kilometers per hour",
        "rpm": "R P M",
    },
    "de": {
        "km": "Kilometer",
        "cm": "Zentimeter",
        "mm": "Millimeter",
        "m": "Meter",
        "ms": "Millisekunden",
        "min": "Minuten",
        "s": "Sekunden",
        "h": "Stunden",
        "hz": "Hertz",
        "khz": "Kilohertz",
        "mhz": "Megahertz",
        "ghz": "Gigahertz",
        "ly": "Lichtjahre",
        "ls": "Lichtsekunden",
        "kg": "Kilogramm",
        "mg": "Milligramm",
        "g": "Gramm",
        "ml": "Milliliter",
        "kw": "Kilowatt",
        "mw": "Megawatt",
        "gw": "Gigawatt",
        "kb": "Kilobyte",
        "mb": "Megabyte",
        "gb": "Gigabyte",
        "tb": "Terabyte",
        "fps": "F P S",
        "kph": "Stundenkilometer",
    },
}

_MARK_ROMAN_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:MK|Mk|Mark)(?:-|\s+)(X|IX|VIII|VII|VI|V|IV|III|II|I)(?![A-Za-z0-9])"
)
_HYPHENATED_CODE_RE = re.compile(r"(?<![A-Za-z0-9])([A-Z0-9]+(?:-[A-Z0-9]+)+)(?![A-Za-z0-9])")
_MIXED_CODE_RE = re.compile(r"(?<![A-Za-z0-9])(?<!\d\.)([A-Z0-9]+)(?![A-Za-z0-9]|\.\d)")
_VERSION_PREFIX_RE = re.compile(r"(?<![A-Za-z0-9])[vV](\d+(?:\.\d+)*)(?![A-Za-z0-9]|\.\d)")
_MULTI_DOT_NUM_RE = re.compile(r"(?<![A-Za-z0-9])(?<!\d\.)(\d+\.\d+(?:\.\d+)+)(?![A-Za-z0-9]|\.\d)")
_EN_ORDINAL_RE = re.compile(r"(?<![A-Za-z0-9])(?<!\d\.)(\d+)(st|nd|rd|th)(?![A-Za-z0-9])", re.IGNORECASE)
_TIME_RE = re.compile(r"(?<![A-Za-z0-9:])(?<!\d\.)(\d{1,2}):(\d{2})(?![A-Za-z0-9:]|\.\d)")
_LEADING_ZERO_INT_RE = re.compile(r"(?<![A-Za-z0-9.,:])(0\d+)(?![A-Za-z0-9:]|[.,]\d)")
_ATTACHED_UNIT_RE = re.compile(
    r"(?<![A-Za-z0-9$€£])([+-]?\d+(?:[.,]\d+)?)(km|cm|mm|ms|min|kHz|MHz|GHz|Hz|LY|Ls|kg|mg|ml|kW|MW|GW|KB|MB|GB|TB|fps|mph|kph|rpm|[msgh])(?![A-Za-z0-9])"
)
_NUMBER_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9])"
    r"(?P<sign>[+-])?"
    r"(?P<currency>[$€£])?"
    r"(?P<num>\d+(?:[.,]\d+)*)"
    r"(?P<suffix>\s?%|\s?[$€£]|\s?°[CF]?)?"
    r"(?![A-Za-z0-9])"
)

_EN_ONES = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
)
_EN_TENS = (
    "",
    "",
    "twenty",
    "thirty",
    "forty",
    "fifty",
    "sixty",
    "seventy",
    "eighty",
    "ninety",
)
_EN_SCALES = (
    (10**12, "trillion"),
    (10**9, "billion"),
    (10**6, "million"),
    (10**3, "thousand"),
)


def resolve_language_code(language: Optional[str]) -> str:
    """Map a Pocket TTS bundle name or language identifier to an ISO-639-1 code."""
    raw = (language or "").strip().lower()
    for prefix, code in _LANGUAGE_PREFIX_MAP:
        if raw == prefix or raw.startswith(prefix + "_") or raw.startswith(prefix + "-"):
            return code
    return "en"


def _en_int_to_words(n: int) -> str:
    """Pure-Python English cardinal fallback when num2words is not installed."""
    if n < 0:
        return f"minus {_en_int_to_words(-n)}"
    if n < 20:
        return _EN_ONES[n]
    if n < 100:
        tens, rem = divmod(n, 10)
        return _EN_TENS[tens] if rem == 0 else f"{_EN_TENS[tens]}-{_EN_ONES[rem]}"
    if n < 1000:
        hundreds, rem = divmod(n, 100)
        base = f"{_EN_ONES[hundreds]} hundred"
        return base if rem == 0 else f"{base} {_en_int_to_words(rem)}"
    for scale_val, scale_name in _EN_SCALES:
        if n >= scale_val:
            major, rem = divmod(n, scale_val)
            base = f"{_en_int_to_words(major)} {scale_name}"
            return base if rem == 0 else f"{base} {_en_int_to_words(rem)}"
    return " ".join(_DIGIT_WORDS["en"][int(ch)] for ch in str(n))


def _spell_digits(digits: str, lang: str) -> str:
    table = _DIGIT_WORDS.get(lang, _DIGIT_WORDS["en"])
    return " ".join(table[int(ch)] for ch in digits)


def _int_to_words(value: int, lang: str) -> str:
    if _num2words is not None:
        try:
            spoken = str(_num2words(value, lang=lang))
            return re.sub(r"\s+", " ", spoken).strip()
        except Exception:
            pass
    if lang == "en":
        return _en_int_to_words(value)
    if value < 0:
        return f"{_MINUS_WORDS.get(lang, 'minus')} {_spell_digits(str(-value), lang)}"
    return _spell_digits(str(value), lang)


def _ordinal_to_words_en(value: int) -> str:
    if _num2words is not None:
        try:
            return re.sub(r"\s+", " ", str(_num2words(value, to="ordinal", lang="en"))).strip()
        except Exception:
            pass
    cardinal = _en_int_to_words(value)
    irregular = {
        "one": "first",
        "two": "second",
        "three": "third",
        "five": "fifth",
        "eight": "eighth",
        "nine": "ninth",
        "twelve": "twelfth",
    }
    for sep in ("-", " "):
        if sep in cardinal:
            prefix, last = cardinal.rsplit(sep, 1)
            if last in irregular:
                return f"{prefix}{sep}{irregular[last]}"
            if last.endswith("y"):
                return f"{prefix}{sep}{last[:-1]}ieth"
            return f"{prefix}{sep}{last}th"
    if cardinal in irregular:
        return irregular[cardinal]
    if cardinal.endswith("y"):
        return f"{cardinal[:-1]}ieth"
    return f"{cardinal}th"


def _is_valid_en_ordinal(n: int, suffix: str) -> bool:
    mod100 = n % 100
    mod10 = n % 10
    expected = "th"
    if mod100 not in (11, 12, 13):
        if mod10 == 1:
            expected = "st"
        elif mod10 == 2:
            expected = "nd"
        elif mod10 == 3:
            expected = "rd"
    return suffix.lower() == expected


def _spell_alphanumeric_code(token: str, lang: str) -> str:
    """Spell an alphanumeric code as spaced uppercase letters and spoken digits."""
    digit_words = _DIGIT_WORDS.get(lang, _DIGIT_WORDS["en"])
    parts: list[str] = []
    for ch in token:
        if ch == "-":
            continue
        if ch.isdigit():
            parts.append(digit_words[int(ch)])
        else:
            parts.append(ch)
    return " ".join(parts)


def _split_numeric_parts(raw: str, lang: str) -> tuple[Optional[str], Optional[str]]:
    """Split a numeric string into (integer_digits, fractional_digits_or_None)."""
    has_dot = "." in raw
    has_comma = "," in raw

    if has_dot and has_comma:
        if raw.rfind(".") > raw.rfind(","):
            int_part, frac_part = raw.rsplit(".", 1)
            int_part = int_part.replace(",", "")
            if int_part.isdigit() and frac_part.isdigit():
                return int_part, frac_part
            return None, None
        int_part, frac_part = raw.rsplit(",", 1)
        int_part = int_part.replace(".", "")
        if int_part.isdigit() and frac_part.isdigit():
            return int_part, frac_part
        return None, None

    if has_comma:
        if lang in _DECIMAL_COMMA_LANGS:
            if raw.count(",") == 1:
                int_part, frac_part = raw.split(",", 1)
                if int_part.isdigit() and frac_part.isdigit():
                    return int_part, frac_part
            # Multiple commas -> treat as thousands separators if valid
            groups = raw.split(",")
            if len(groups[0]) <= 3 and all(len(g) == 3 and g.isdigit() for g in groups[1:]):
                return "".join(groups), None
            return None, None
        # English: commas are thousands separators (e.g. 1,250,000)
        groups = raw.split(",")
        if len(groups[0]) <= 3 and all(len(g) == 3 and g.isdigit() for g in groups[1:]):
            return "".join(groups), None
        return None, None

    if has_dot:
        if raw.count(".") == 1:
            int_part, frac_part = raw.split(".", 1)
            if not (int_part.isdigit() and frac_part.isdigit()):
                return None, None
            # In decimal-comma languages, 1.000 / 12.500 (exact 3 trailing digits
            # and non-zero leading digits <= 3) is typically a thousands separator,
            # while 3.14 / 87.5 / 0.500 is a decimal.
            if (
                lang in _DECIMAL_COMMA_LANGS
                and len(frac_part) == 3
                and 1 <= len(int_part) <= 3
                and not int_part.startswith("0")
            ):
                return int_part + frac_part, None
            return int_part, frac_part
        # Multiple dots in decimal-comma languages -> thousands separators (1.250.000)
        if lang in _DECIMAL_COMMA_LANGS:
            groups = raw.split(".")
            if len(groups[0]) <= 3 and all(len(g) == 3 and g.isdigit() for g in groups[1:]):
                return "".join(groups), None
        return None, None

    if raw.isdigit():
        return raw, None
    return None, None


def _number_to_spoken(raw: str, lang: str) -> Optional[str]:
    int_str, frac_str = _split_numeric_parts(raw, lang)
    if int_str is None:
        return None
    if len(int_str) > 15:
        return _spell_digits(int_str, lang)
    if len(int_str) > 1 and int_str.startswith("0") and frac_str is None:
        return _spell_digits(int_str, lang)

    int_spoken = _int_to_words(int(int_str), lang)
    if frac_str is None:
        return int_spoken

    point_word = _POINT_WORDS.get(lang, "point")
    frac_spoken = _spell_digits(frac_str, lang)
    return f"{int_spoken} {point_word} {frac_spoken}"


def _format_time(hour_str: str, minute_str: str, lang: str) -> str:
    hour = int(hour_str)
    minute = int(minute_str)
    if hour > 23 or minute > 59:
        return f"{hour_str}:{minute_str}"

    if lang == "de":
        hour_word = "ein" if hour == 1 else _int_to_words(hour, lang)
        if minute == 0:
            return f"{hour_word} Uhr"
        return f"{hour_word} Uhr {_int_to_words(minute, lang)}"

    if lang == "en":
        if hour_str.startswith("0") and len(hour_str) == 2:
            if minute == 0:
                return f"zero {_int_to_words(hour, lang)} hundred"
            if minute < 10:
                return f"zero {_int_to_words(hour, lang)} zero {_int_to_words(minute, lang)}"
            return f"zero {_int_to_words(hour, lang)} {_int_to_words(minute, lang)}"
        if minute == 0:
            if hour >= 13:
                return f"{_int_to_words(hour, lang)} hundred"
            return f"{_int_to_words(hour, lang)} o'clock"
        if minute < 10:
            return f"{_int_to_words(hour, lang)} oh {_int_to_words(minute, lang)}"
        return f"{_int_to_words(hour, lang)} {_int_to_words(minute, lang)}"

    hour_word = _int_to_words(hour, lang)
    if minute == 0:
        return hour_word
    if minute < 10:
        return f"{hour_word} {_DIGIT_WORDS.get(lang, _DIGIT_WORDS['en'])[0]} {_int_to_words(minute, lang)}"
    return f"{hour_word} {_int_to_words(minute, lang)}"


def normalize_text_for_tts(text: str, language: Optional[str] = None) -> str:
    """Normalize alphanumeric codes and numbers into spoken text for Pocket TTS.

    This function is idempotent: running it on already-normalized text returns
    the same string unchanged.
    """
    if not text or not any(ch.isdigit() or ch == "-" or ch == "M" for ch in text):
        return text

    lang = resolve_language_code(language)
    result = text

    # 1. Mark + Roman numerals (e.g. "Cobra MK-III" -> "Cobra Mark three")
    def _replace_mark_roman(match: re.Match[str]) -> str:
        roman = match.group(1)
        return f"Mark {_int_to_words(_ROMAN_TO_INT[roman], lang)}"

    result = _MARK_ROMAN_RE.sub(_replace_mark_roman, result)

    # 2. Hyphenated alphanumeric codes (e.g. "LU-08M" -> "L U zero eight M")
    def _replace_hyphenated_code(match: re.Match[str]) -> str:
        token = match.group(1)
        if any(c.isalpha() for c in token) and any(c.isdigit() for c in token):
            return _spell_alphanumeric_code(token, lang)
        return token

    result = _HYPHENATED_CODE_RE.sub(_replace_hyphenated_code, result)

    # 3. Version numbers (e.g. "v0.0.20" -> "version zero point zero point twenty")
    point_word = _POINT_WORDS.get(lang, "point")
    version_word = _VERSION_WORDS.get(lang, "version")

    def _replace_version(match: re.Match[str]) -> str:
        parts = match.group(1).split(".")
        spoken_parts = [
            _spell_digits(p, lang) if len(p) > 1 and p.startswith("0") else _int_to_words(int(p), lang)
            for p in parts
        ]
        return f"{version_word} " + f" {point_word} ".join(spoken_parts)

    def _replace_multi_dot(match: re.Match[str]) -> str:
        raw = match.group(1)
        # Preserve thousands-grouped integers like 1.250.000 in decimal-comma languages
        if lang in _DECIMAL_COMMA_LANGS:
            groups = raw.split(".")
            if len(groups[0]) <= 3 and all(len(g) == 3 for g in groups[1:]):
                return raw
        parts = raw.split(".")
        spoken_parts = [
            _spell_digits(p, lang) if len(p) > 1 and p.startswith("0") else _int_to_words(int(p), lang)
            for p in parts
        ]
        return f" {point_word} ".join(spoken_parts)

    result = _VERSION_PREFIX_RE.sub(_replace_version, result)
    result = _MULTI_DOT_NUM_RE.sub(_replace_multi_dot, result)

    # 4. Unhyphenated uppercase+digit codes (e.g. "LU08M", "08M", "R2D2", "4A", "4K")
    #    while protecting multi-digit numbers with unit suffixes (e.g. "100GB", "200MW")
    def _replace_mixed_code(match: re.Match[str]) -> str:
        token = match.group(1)
        if not (any(c.isalpha() for c in token) and any(c.isdigit() for c in token)):
            return token
        unit_match = re.fullmatch(r"(\d+)([A-Z]+)", token)
        if unit_match:
            digits_part, suffix_part = unit_match.groups()
            if (
                len(digits_part) >= 2
                and not digits_part.startswith("0")
                and suffix_part in _UPPER_UNIT_SUFFIXES
            ):
                unit_map = _ATTACHED_UNIT_EXPANSIONS.get(lang, _ATTACHED_UNIT_EXPANSIONS["en"])
                expanded = unit_map.get(suffix_part.lower())
                if expanded:
                    return f"{digits_part} {expanded}"
                return f"{digits_part} {' '.join(suffix_part)}"
        return _spell_alphanumeric_code(token, lang)

    result = _MIXED_CODE_RE.sub(_replace_mixed_code, result)

    # 5. Numbers with attached measurement units (e.g. "50km", "3.5LY", "12kHz")
    unit_map = _ATTACHED_UNIT_EXPANSIONS.get(lang, _ATTACHED_UNIT_EXPANSIONS["en"])

    def _replace_attached_unit(match: re.Match[str]) -> str:
        num_part, unit_part = match.group(1), match.group(2)
        expanded = unit_map.get(unit_part.lower())
        if expanded:
            return f"{num_part} {expanded}"
        return f"{num_part} {unit_part}"

    result = _ATTACHED_UNIT_RE.sub(_replace_attached_unit, result)

    # 6. English ordinals (e.g. "1st", "2nd", "3rd", "4th")
    if lang == "en":
        def _replace_ordinal(match: re.Match[str]) -> str:
            num_str, suffix = match.group(1), match.group(2)
            val = int(num_str)
            if _is_valid_en_ordinal(val, suffix):
                return _ordinal_to_words_en(val)
            return match.group(0)

        result = _EN_ORDINAL_RE.sub(_replace_ordinal, result)

    # 7. Clock times (e.g. "08:30", "14:00")
    result = _TIME_RE.sub(lambda m: _format_time(m.group(1), m.group(2), lang), result)

    # 8. Standalone leading-zero numbers (e.g. "Pad 04" -> "Pad zero four", "007" -> "zero zero seven")
    result = _LEADING_ZERO_INT_RE.sub(lambda m: _spell_digits(m.group(1), lang), result)

    # 9. General numbers (with optional sign, currency symbol, %, or degree suffix)
    def _replace_number(match: re.Match[str]) -> str:
        full = match.group(0)
        sign = match.group("sign") or ""
        currency = match.group("currency") or ""
        num_str = match.group("num")
        suffix = (match.group("suffix") or "").strip()

        # Keep trailing currency symbols attached to the number (e.g. "50€", "87,50 €")
        trailing_currency = ""
        if suffix in ("$", "€", "£") and not currency:
            trailing_currency = suffix
            suffix = ""

        # A '-' directly after a word/digit/closing paren without whitespace is a hyphen/range, not a minus sign.
        if sign:
            start = match.start("sign")
            if start > 0 and result[start - 1] not in " \t\n([{\"'“‘/":
                # Keep the '-' as-is and only normalize the number after it
                prefix = sign
                sign = ""
            else:
                prefix = ""
        else:
            prefix = ""

        # Trailing comma/period might have been excluded by regex, check if valid number
        spoken = _number_to_spoken(num_str, lang)
        if spoken is None:
            return full

        pieces: list[str] = []
        if sign == "-":
            pieces.append(_MINUS_WORDS.get(lang, "minus"))
        elif sign == "+":
            pieces.append(_PLUS_WORDS.get(lang, "plus"))

        pieces.append(spoken)

        active_currency = currency or trailing_currency
        if active_currency:
            currency_table = _CURRENCY_NAMES.get(lang, _CURRENCY_NAMES["en"])
            singular, plural = currency_table[active_currency]
            is_one = num_str in ("1", "1.0", "1,0", "1.00", "1,00")
            pieces.append(singular if is_one else plural)

        if suffix == "%":
            pieces.append(_PERCENT_WORDS.get(lang, "percent"))
        elif suffix.startswith("°"):
            deg_plain, deg_c, deg_f = _DEGREE_WORDS.get(lang, _DEGREE_WORDS["en"])
            if suffix.endswith("C"):
                pieces.append(deg_c)
            elif suffix.endswith("F"):
                pieces.append(deg_f)
            else:
                pieces.append(deg_plain)

        return prefix + " ".join(pieces)

    result = _NUMBER_TOKEN_RE.sub(_replace_number, result)
    return result
