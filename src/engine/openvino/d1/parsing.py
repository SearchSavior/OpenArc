"""Values read from a span as written: numbers and dates, with no arithmetic, conversion or invented component.

A number's decimal mark is settled by evidence, first that which speaks: the span's own currency, the state's other
numbers, the state's currencies, a declared locale. A date's day/month order by a declared format or locale, else
the state's other unambiguous dates. Unsettled evidence gives None, never a guess. These rules follow Liquid AI's
d1 model code (LFM Open License v1.0), so a read parses as the checkpoints were evaluated.
"""

from __future__ import annotations

import datetime as dt
import math
import re
import unicodedata
from decimal import Decimal
from functools import cache

# Month names a date is written with (accents folded; Polish and Russian in the genitive a date uses).
_MONTH_NAMES = (
    "january janvier januar enero gennaio janeiro januari stycznia styczen января",
    "february fevrier februar febrero febbraio fevereiro februari lutego luty февраля",
    "march mars marz marzo marco maart marca марта",
    "april avril abril aprile kwietnia kwiecien апреля",
    "may mai mayo maggio maio mei maj maja мая",
    "june juin juni junio giugno junho czerwca czerwiec июня",
    "july juillet juli julio luglio julho lipca lipiec июля",
    "august aout agosto augustus augusti sierpnia sierpien августа",
    "september septembre septiembre settembre setembro wrzesnia wrzesien сентября",
    "october octobre oktober octubre ottobre outubro pazdziernika pazdziernik октября",
    "november novembre noviembre novembro listopada listopad ноября",
    "december decembre dezember diciembre dicembre dezembro grudnia grudzien декабря",
)


def _months() -> dict[str, int]:
    months = {name: month for month, names in enumerate(_MONTH_NAMES, 1) for name in names.split()}
    prefixes: dict[str, set[int]] = {}
    for name, month in months.items():
        prefixes.setdefault(name[:3], set()).add(month)
    months.update({p: next(iter(ms)) for p, ms in prefixes.items() if len(ms) == 1})  # unambiguous abbreviations
    months.update(janv=1, fevr=2, juil=7, sept=9)
    return months


MONTHS = _months()
WEEKDAYS = frozenset("""monday tuesday wednesday thursday friday saturday sunday mon tue tues wed thu thur thurs fri sat
sun lundi mardi mercredi jeudi vendredi samedi dimanche montag dienstag mittwoch donnerstag freitag samstag sonntag lunes
martes miercoles jueves viernes sabado domingo lunedi martedi mercoledi giovedi venerdi sabato domenica segunda terca
quarta quinta sexta""".split())
CJK_DATE = re.compile(r"(\d{4})\s*[年년]\s*(\d{1,2})\s*[月월]\s*(\d{1,2})\s*[日일]")
NUMERIC_DATE = re.compile(r"(?<!\d)(\d{1,4})([/.-])(\d{1,2})\2(\d{2,4})(?!\d)")
_MONTH_ALT = "|".join(sorted(MONTHS, key=len, reverse=True))
WORD_DATE = re.compile(rf"\b(?:\d{{1,2}}\w*[ .]+(?:de\s+)?(?:{_MONTH_ALT})[ ,.]+(?:de\s+)?\d{{4}}"
                       rf"|(?:{_MONTH_ALT})[ .]+\d{{1,2}}\w*[ ,.]+\d{{4}})\b")

# Currencies by the decimal mark their amounts are written with: "" for whole units, None for both in use.
CURRENCIES = {
    ".": ("$", "£", "₹", "USD", "GBP", "CAD", "AUD", "NZD", "INR", "Rs.", "Rs", "MXN", "CNY", "RMB", "元", "HKD", "SGD"),
    ",": ("R$", "BRL", "₽", "RUB", "zł", "PLN", "kr", "SEK", "NOK", "DKK", "₺", "TRY"),
    "": ("¥", "￥", "円", "₩", "₫", "Rp.", "Rp", "IDR", "JPY", "KRW", "VND", "CLP"),
    None: ("€", "EUR", "CHF"),
}
_CURRENCY_NAME = {c.casefold(): c for cs in CURRENCIES.values() for c in cs}
_CURRENCY_MARK = {c.casefold(): mark for mark, cs in CURRENCIES.items() for c in cs}
CURRENCY = "(?i:" + "|".join(
    rf"\b{re.escape(c)}(?![a-z])" if c[0].isascii() and c[0].isalpha() else re.escape(c)
    for c in sorted(_CURRENCY_NAME.values(), key=len, reverse=True)) + ")"
# Scale words, apart or attached; unambiguous (German "Billion", 10^12, is left out).
SCALES = {
    **dict.fromkeys(("thousand", "mil", "tausend", "тыс", "千"), 10**3), **dict.fromkeys(("万", "萬"), 10**4),
    **dict.fromkeys(("lakh", "lakhs"), 10**5), **dict.fromkeys(("crore", "crores"), 10**7),
    **dict.fromkeys(("million", "millions", "mio", "mln", "millón", "millones", "milhão", "milhões", "milione",
                     "milioni", "млн"), 10**6), **dict.fromkeys(("亿", "億"), 10**8),
    **dict.fromkeys(("billion", "billions", "milliard", "milliards", "milliarde", "milliarden", "mrd", "miliardo",
                     "miliardi", "млрд"), 10**9),
    "trillion": 10**12,
}
_SCALE = re.compile(r"\s*(" + "|".join(sorted(map(re.escape, SCALES), key=len, reverse=True)) + r")\.?$", re.I)
_SUFFIX = re.compile(r"(?<=\d)(k|m|bn|b)$", re.I)  # attached k, M, B: a magnitude only beside money or a count
_COUNTED = re.compile(r"\b(?:money|price|invoice|revenue|cost|count|quantity|population|people|items|units|users|"
                      r"downloads)\b", re.I)
_GROUPED = re.compile(r"(?<![\d.,])\d{1,3}(?:([,.   '’])\d{3})+(?!\1)([.,])\d+(?![\d.,])")  # 1 234,50
_SHORT = re.compile(r"(?<![\d.,])\d+([.,])\d{1,2}(?![\d.,])")  # 12,50: a decimal, never a group
_REPEATED = re.compile(r"(?<![\d.,])\d{1,3}(?:([.,])\d{3}){2,}(?![\d.,])")  # 1.234.567: a group, never a decimal
_LOCALE = re.compile(r'\b(?:locale|language|lang)["\']?\s*[=:]\s*["\']?(en|fr|de|es|it|pt|nl|pl|ru|sv|ja|zh|ko)'
                     r"(?:[-_][a-z]{2})?\b")
_DAY = r"(?:dd?|jj?|tt?|gg?|day|jour|tag|dia|giorno)"
_MONTH = r"(?:mm?|month|mois|monat|mes|mese)"
_YEAR = r"(?:yy(?:yy)?|aa(?:aa)?|jj(?:jj)?|year|annee|jahr|ano|anno)"
DATE_FORMATS = ((rf"\b{_DAY}\s*[/.-]\s*{_MONTH}\s*[/.-]\s*{_YEAR}\b", "dmy"),
                (rf"\b{_MONTH}\s*[/.-]\s*{_DAY}\s*[/.-]\s*{_YEAR}\b", "mdy"))
_DATE_LOCALE = re.compile(r'\b(?:locale|language|lang|langue|sprache|idioma|lingua)["\']?\s*[=:]\s*["\']?'
                          r"(en(?:[-_](?:us|gb|au|ca))?|fr(?:[-_]fr)?|de(?:[-_]de)?|es(?:[-_]es)?|it(?:[-_]it)?)\b")


def settled(values: set):
    """The one value evidence agrees on, else None."""
    return next(iter(values)) if len(values) == 1 else None


# --------------------------------------------------------------------------- #
# numbers
# --------------------------------------------------------------------------- #


def written_unit(text: str) -> str | None:
    """A unit written in the span itself: a trailing percent, or its one currency marker."""
    if text.rstrip().endswith("%"):
        return "%"
    markers = re.findall(CURRENCY, text)
    return _CURRENCY_NAME[markers[0].casefold()] if len(markers) == 1 else None


def _currency_marks(text: str) -> set[str]:
    return {_CURRENCY_MARK[c.casefold()] for c in re.findall(CURRENCY, text)} - {None}


def decimal_mark(written: str, context: str) -> str | None:
    """The decimal mark ("" for whole units), from the first evidence that speaks; a markup declaration's numbers
    (`<?xml version="1.0"?>`) are not the document's."""
    context = re.sub(r"<\?[^>]*\?>", "", context)
    numbers = {m[2] for m in _GROUPED.finditer(context)} | {m[1] for m in _SHORT.finditer(context)}
    numbers |= {"," if m[1] == "." else "." for m in _REPEATED.finditer(context)}
    locales = {"." if lang in ("en", "ja", "zh", "ko") else "," for lang in _LOCALE.findall(context.casefold())}
    for evidence in (_currency_marks(written), numbers, _currency_marks(context), locales):
        if evidence:
            return settled(evidence)
    return None


def parse_number(text: str, context: str = "", unit: str | None = None) -> int | float | None:
    """The written magnitude (percent points included): currency and percent set apart, a scale word applied, no
    conversion. None when the writing does not settle one value."""
    if unit and re.fullmatch(CURRENCY, unit.strip()):
        context += f"\n{unit}"
    written = text
    text = text.strip().replace("−", "-").replace(" ", " ").replace(" ", " ").removesuffix("%").rstrip()
    negative = text.startswith("(") and text.endswith(")")
    if negative:
        text = text[1:-1].strip()
    sign = currency = None
    for _ in range(2):  # one currency and one sign, in either order
        if currency is None and (m := re.fullmatch(rf"({CURRENCY})\s*(.*)|(.*?)\s*({CURRENCY})", text)):
            currency, text = m[1] or m[4], (m[2] if m[1] else m[3]).strip()
        if sign is None and text[:1] in ("-", "+"):
            sign, text = text[0], text[1:].strip()
    if negative and sign:
        return None
    scale = 1
    if word := _SCALE.search(text):
        scale = SCALES[word[1].lower()] if word[1] != "Billion" else 0
        text = text[:word.start()]
    elif suffix := _SUFFIX.search(text):
        if not (re.search(CURRENCY, written + "\n" + context) or _COUNTED.search(context)):
            return None
        scale = {"k": 10**3, "m": 10**6, "b": 10**9, "bn": 10**9}[suffix[1].lower()]
        text = text[:suffix.start()]
    digits = _digits(text, written, context)
    if digits is None or not scale:
        return None
    value = Decimal(("-" if negative else sign or "") + digits) * scale
    if value == value.to_integral_value():
        return int(value)
    result = float(value)
    return result if math.isfinite(result) else None


def _digits(text: str, written: str, context: str) -> str | None:
    """The number as plain digits and a point: the decimal mark from the evidence, the other a complete grouping
    (threes, or India's lakh grouping beside a rupee)."""
    if not re.fullmatch(r"\d[\d., '’]*", text):
        return None
    if re.search(r"[ '’]", text):  # a space or an apostrophe only groups
        grouping = re.fullmatch(r"(\d{1,3}(?:[ '’]\d{3})+)([.,]\d+)?", text)
        if grouping is None:
            return None
        return _digits(re.sub(r"[ '’]", "", grouping[1]) + (grouping[2] or ""), written, context)
    if (re.fullmatch(r"\d{1,2}(?:,\d{2})+,\d{3}(?:\.\d+)?", text)
            and re.search(r"₹|\bINR\b|\bRs\b|lakh|crore", written + "\n" + context, re.I)):
        return text.replace(",", "")
    if "." in text and "," in text:
        point, group = (".", ",") if text.rfind(".") > text.rfind(",") else (",", ".")
        if not re.fullmatch(rf"\d{{1,3}}(?:{re.escape(group)}\d{{3}})+{re.escape(point)}\d+", text):
            return None
        return text.replace(group, "").replace(point, ".")
    if "." not in text and "," not in text:
        return text
    mark = "." if "." in text else ","
    parts = text.split(mark)
    if not all(parts):
        return None
    point = decimal_mark(written, context)
    if len(parts) > 2 or point is not None and point != mark:  # the mark groups: complete threes
        return "".join(parts) if 1 <= len(parts[0]) <= 3 and all(len(p) == 3 for p in parts[1:]) else None
    if point is None and len(parts[1]) == 3 and len(parts[0]) <= 3:  # 1,250: a group or a decimal, unsettled
        return None
    return ".".join(parts)


# --------------------------------------------------------------------------- #
# dates
# --------------------------------------------------------------------------- #


def fold(text: str) -> str:
    """Casefolded, accents removed."""
    return "".join(c for c in unicodedata.normalize("NFKD", text.casefold()) if not unicodedata.combining(c))


def date_order(context: str, folded: str | None = None) -> str | None:
    """"dmy" or "mdy": a declared format, else a declared locale, else the state's unambiguous numeric dates."""
    folded = fold(context) if folded is None else folded
    declared = {order for pattern, order in DATE_FORMATS if re.search(pattern, folded)}
    if declared:
        return settled(declared)
    locales = _DATE_LOCALE.findall(folded)
    if locales:
        return settled({"mdy" if locale.replace("_", "-") in ("en", "en-us") else "dmy" for locale in locales})
    orders = set()
    for match in NUMERIC_DATE.finditer(context):
        a, b, year = int(match[1]), int(match[3]), int(match[4])
        if len(match[4]) != 4 or not (1 <= a <= 31 and 1 <= b <= 31):
            continue
        for day, month, order in ((a, b, "dmy"), (b, a, "mdy")):
            try:
                dt.date(year, month, day)
            except ValueError:
                continue
            if (a > 12) != (b > 12):
                orders.add(order)
    return settled(orders)


def parse_date(text: str, context: str = "") -> tuple[str | None, bool]:
    """The ISO date (and a written time), and whether day and month stayed ambiguous."""
    folded = cache(lambda: fold(context))
    return _parse_date(text, context, folded, cache(lambda: date_order(context, folded())))


def _candidates(year: int, a: int, b: int, order: str | None) -> list[tuple[int, int, int]]:
    dmy, mdy = (year, b, a), (year, a, b)
    return [dmy, mdy] if order is None else [dmy if order == "dmy" else mdy]


def _parse_date(text: str, context: str, folded, order) -> tuple[str | None, bool]:
    text = text.strip()
    if not text:
        return None, False
    timed = re.fullmatch(r"(.+?)[T\s]+(\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:\d{2})?)", text)
    if timed:  # an explicitly written time and zone are kept; none is invented
        date, ambiguous = _parse_date(timed[1], context, folded, order)
        if date is None:
            return None, ambiguous
        clock = timed[2] if timed[2][1] != ":" else "0" + timed[2]
        try:
            return dt.datetime.fromisoformat(f"{date}T{clock}").isoformat(), False
        except ValueError:
            return None, False
    if numeric := NUMERIC_DATE.fullmatch(text):
        return _numeric_date(numeric, context, folded, order)
    if cjk := CJK_DATE.fullmatch(text):
        try:
            return dt.date(*map(int, cjk.groups())).isoformat(), False
        except ValueError:
            return None, False
    return _word_date(text), False


def _numeric_date(numeric: re.Match, context: str, folded, order) -> tuple[str | None, bool]:
    a, b, c = int(numeric[1]), int(numeric[3]), int(numeric[4])
    if len(numeric[1]) == 4:
        candidates = [(a, b, c)]
    elif len(numeric[4]) == 4:
        candidates = _candidates(c, a, b, order())
    elif len(numeric[4]) != 2:
        return None, False
    else:  # a two-digit year: another unambiguous complete date of the state must establish the century
        complete = [m[0] for m in NUMERIC_DATE.finditer(context) if len(m[1]) == 4 or len(m[4]) == 4]
        complete += [m[0] for m in WORD_DATE.finditer(folded())]
        centuries = set()
        for candidate in complete:
            value, ambiguous = _parse_date(candidate, context, folded, order)
            if value is not None and not ambiguous:
                centuries.add(int(value[:4]) // 100 * 100)
        if len(centuries) != 1:
            return None, False
        candidates = _candidates(centuries.pop() + c, a, b, order())
    values = set()
    for year, month, day in candidates:
        try:
            values.add(dt.date(year, month, day).isoformat())
        except ValueError:
            pass
    if len(values) > 1:
        return None, True
    return next(iter(values), None), False


def _word_date(text: str) -> str | None:
    """20 octobre 2026, Oct 20th, 2026, Tue 20 Oct 2026, segunda-feira, 20 de outubro de 2026."""
    words = fold(text)
    words = re.sub(r"(?<=\d)(?:st|nd|rd|th|er)\b", "", words)
    words = re.sub(r"(?<=\d)\.?(?:o|a|°)\b", "", words)
    words = re.sub(r"\b(?:de|of|the|le|el|il|den)\b", " ", words)
    words = re.sub(r"[,.]", " ", words).split()
    if words and words[0].removesuffix("-feira") in WEEKDAYS:
        words = words[1:]
    if len(words) != 3:
        return None
    if words[0] in MONTHS:
        month, day, year = MONTHS[words[0]], words[1], words[2]
    elif words[1] in MONTHS:
        day, month, year = words[0], MONTHS[words[1]], words[2]
    else:
        return None
    if not day.isdigit() or not year.isdigit() or len(year) != 4:
        return None
    try:
        return dt.date(int(year), month, int(day)).isoformat()
    except ValueError:
        return None
