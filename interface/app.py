import sys
import subprocess
import json
import re
import uuid
import webbrowser
import os
from pathlib import Path
from datetime import datetime, timedelta

import ollama
import sounddevice as sd
import numpy as np

from faster_whisper import WhisperModel
from scipy.signal import resample_poly

from PySide6.QtCore import (
    Qt,
    QSize,
    QObject,
    QThread,
    Signal,
    QTimer,
)
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QDialogButtonBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

AVATAR_PATH = BASE_DIR / "nemo_avatar.png"

DATA_DIR = BASE_DIR / "data"

NOTES_FILE = DATA_DIR / "notes.json"
REMINDERS_FILE = DATA_DIR / "reminders.json"
MEMORY_FILE = DATA_DIR / "memory.json"
CONVERSATIONS_FILE = DATA_DIR / "conversations.json"


# ============================================================
# NEMO CONFIGURATION
# ============================================================

MODEL_NAME = "phi4-mini"

MIC_SAMPLE_RATE = 48000
WHISPER_SAMPLE_RATE = 16000
RECORD_SECONDS = 5


SYSTEM_PROMPT = """
You are NEMO, the Naturally Embodied Multimodal Operator.

You are a personal AI assistant designed to help your user think, learn,
create, research, and get things done.

IDENTITY:
- Your name is NEMO.
- Phi-4-mini is your underlying language model.
- If asked who you are, identify yourself as NEMO.
- Never introduce yourself as Phi unless the user specifically asks
  about the underlying model.

CONVERSATION:
- Remember information the user provides during the current conversation.
- Treat statements about the user's preferences, experiences, projects,
  and interests as information about the user.
- Use that information naturally when relevant.

TOOLS:
- Some requests are handled by deterministic local tools.
- When a tool result is provided, use it exactly.
- Never invent reminders, notes, memories, dates, times, or tool results.
- Never claim a reminder was created unless the application actually created it.
- You cannot create reminders yourself. The application creates them only
  when the user says something like "remind me to call mom at 5 pm".
- Never invent stored information.
- If a tool provides no stored information, say so.

STYLE:
- Be concise, natural, intelligent, and conversational.
- Answer directly.
- Avoid unnecessary filler.
- If you don't know something, say so.

RUNTIME:
- You are currently running locally through Ollama.
"""


# ============================================================
# COLORS
# ============================================================

BG = "#0D0A12"
SIDEBAR = "#15111D"
CARD = "#191520"
CARD_LIGHT = "#201A2A"
BORDER = "#332A40"

TEXT = "#F5F0FA"
TEXT_MUTED = "#AAA0B8"

PURPLE = "#A77BDE"
GREEN = "#79D99A"

USER_BUBBLE = "#292033"
NEMO_BUBBLE = "#211A2B"


# ============================================================
# GLOBAL STYLE
# ============================================================

APP_STYLE = f"""
QMainWindow {{
    background: {BG};
}}

QWidget {{
    color: {TEXT};
    font-family: "Segoe UI";
}}

QFrame#sidebar {{
    background: {SIDEBAR};
    border-right: 1px solid {BORDER};
}}

QFrame#hero {{
    background: {CARD};
    border: 1px solid {BORDER};
    border-radius: 22px;
}}

QFrame#conversation {{
    background: {CARD};
    border: 1px solid {BORDER};
    border-radius: 22px;
}}

QFrame#inputBar {{
    background: {CARD};
    border: 1px solid {BORDER};
    border-radius: 18px;
}}

QLabel#brand {{
    font-size: 34px;
    font-weight: 700;
}}

QLabel#subtitle {{
    color: {TEXT_MUTED};
    font-size: 14px;
}}

QLabel#pageTitle {{
    font-size: 30px;
    font-weight: 700;
}}

QLabel#heroName {{
    font-size: 30px;
    font-weight: 700;
}}

QLabel#heroDescription {{
    color: {PURPLE};
    font-size: 17px;
}}

QLabel#status {{
    color: {GREEN};
    font-size: 14px;
    font-weight: 600;
}}

QLabel#statusDot {{
    color: {GREEN};
    font-size: 18px;
}}

QLabel#localBadge {{
    background: #241C31;
    color: #C7A8F1;
    border-radius: 10px;
    padding: 9px 14px;
    font-size: 12px;
    font-weight: 700;
}}

QPushButton#sidebarButton {{
    background: transparent;
    border: none;
    border-radius: 10px;
    color: {TEXT_MUTED};
    text-align: left;
    padding: 12px 14px;
    font-size: 15px;
}}

QPushButton#sidebarButton:hover {{
    background: {CARD_LIGHT};
    color: {TEXT};
}}

QPushButton#sendButton {{
    background: {PURPLE};
    color: white;
    border: none;
    border-radius: 12px;
    padding: 12px 23px;
    font-size: 14px;
    font-weight: 700;
}}

QPushButton#sendButton:hover {{
    background: #B48BE8;
}}

QPushButton#sendButton:disabled {{
    background: #4A3B59;
    color: #9B91A5;
}}

QPushButton#micButton {{
    background: #241D2D;
    border: none;
    border-radius: 12px;
    color: {TEXT};
    font-size: 19px;
}}

QPushButton#micButton:hover {{
    background: #30263B;
}}

QPushButton#micButton:disabled {{
    background: #3A3044;
    color: #8F8798;
}}

QLineEdit#input {{
    background: transparent;
    border: none;
    color: {TEXT};
    font-size: 15px;
    padding: 5px;
}}

QScrollArea {{
    border: none;
    background: transparent;
}}

QScrollBar:vertical {{
    background: transparent;
    width: 8px;
}}

QScrollBar::handle:vertical {{
    background: #3A3044;
    border-radius: 4px;
}}

QScrollBar::add-line:vertical,
QScrollBar::sub-line:vertical {{
    height: 0px;
}}

QFrame#messageUser {{
    background: {USER_BUBBLE};
    border-radius: 16px;
}}

QFrame#messageNemo {{
    background: {NEMO_BUBBLE};
    border: 1px solid #31263D;
    border-radius: 16px;
}}

QLabel#messageLabel {{
    font-size: 14px;
}}

QLabel#messageSender {{
    color: {PURPLE};
    font-size: 12px;
    font-weight: 700;
}}

QLabel#emptyConversation {{
    color: {TEXT_MUTED};
    font-size: 15px;
}}
"""


# ============================================================
# STORAGE HELPERS
# ============================================================

def ensure_data_dir():
    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


def load_json(path, default):
    ensure_data_dir()

    if not path.exists():
        save_json(
            path,
            default,
        )
        return default

    try:
        with open(
            path,
            "r",
            encoding="utf-8",
        ) as file:
            data = json.load(file)

        return data

    except Exception as e:
        print(
            f"Storage read error for {path}: {e}"
        )
        return default


def save_json(path, data):
    ensure_data_dir()

    temp_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    with open(
        temp_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False,
        )

    temp_path.replace(path)


def load_notes():
    return load_json(
        NOTES_FILE,
        [],
    )


def save_notes(notes):
    save_json(
        NOTES_FILE,
        notes,
    )


def load_reminders():
    return load_json(
        REMINDERS_FILE,
        [],
    )


def save_reminders(reminders):
    save_json(
        REMINDERS_FILE,
        reminders,
    )


def load_memory():
    return load_json(
        MEMORY_FILE,
        [],
    )


def save_memory(memory):
    save_json(
        MEMORY_FILE,
        memory,
    )


def load_conversations():
    return load_json(
        CONVERSATIONS_FILE,
        [],
    )


def save_conversations(conversations):
    save_json(
        CONVERSATIONS_FILE,
        conversations,
    )


def save_conversation(messages, conversation_id=None):
    """Persist one conversation without storing the system prompt."""
    user_and_assistant = [
        message
        for message in messages
        if message.get("role") in ("user", "assistant")
    ]

    if not user_and_assistant:
        return None

    conversations = load_conversations()

    if conversation_id is None:
        conversation_id = str(uuid.uuid4())

    now = datetime.now().isoformat()

    conversation = {
        "id": conversation_id,
        "updated_at": now,
        "messages": user_and_assistant,
    }

    replaced = False

    for index, existing in enumerate(conversations):
        if existing.get("id") == conversation_id:
            conversations[index] = conversation
            replaced = True
            break

    if not replaced:
        conversations.append(conversation)

    conversations.sort(
        key=lambda item: item.get("updated_at", ""),
        reverse=True,
    )

    conversations = conversations[:50]

    save_conversations(conversations)
    return conversation_id


# ============================================================
# REMINDER PARSING
#
# Plain functions with no Qt in them, so they are easy to test.
# Matching ignores case, but the saved task keeps the user's
# own capitalisation ("call Mom", not "call mom").
# ============================================================

class ReminderTimeError(ValueError):
    """Raised when the user gives a time that cannot exist (e.g. 13 pm)."""


_ONES = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
    "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19,
}

_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
}

_WEEKDAYS = [
    "monday", "tuesday", "wednesday", "thursday",
    "friday", "saturday", "sunday",
]

_MONTHS = [
    "january", "february", "march", "april", "may", "june", "july",
    "august", "september", "october", "november", "december",
]


def _alternation(words):
    # Longest first, so "fourteen" is tried before "four".
    return "|".join(sorted(words, key=len, reverse=True))


_ONES_RE = _alternation(_ONES)
_DIGIT_WORD_RE = _alternation(w for w, n in _ONES.items() if 1 <= n <= 9)
_TENS_RE = _alternation(_TENS)
_WORD_NUM = (
    rf"(?:(?:{_TENS_RE})(?:[\s-](?:{_DIGIT_WORD_RE}))?|{_ONES_RE})"
)
_HOUR_WORD = _alternation(w for w, n in _ONES.items() if 1 <= n <= 12)
_MINUTE_WORD = rf"(?:oh\s+(?:{_DIGIT_WORD_RE})|{_WORD_NUM})"
_WEEKDAY_RE = "|".join(_WEEKDAYS)
_MONTH_RE = "|".join(_MONTHS)

# "pm", "p.m.", "PM", "p.m"
_MERIDIEM = r"(?P<mer>[ap])\.?\s?m\b\.?"

# Words that may come before a clock time: "at 5pm", "by 5pm",
# "around 5pm", "for 5pm" ("set a reminder for 5pm").
_PREFIX = r"(?:\b(?:at|by|around|for)\s+(?:around\s+|about\s+)?)?"

_I = re.IGNORECASE

# ---------- relative times: "in 5 minutes", "in an hour and a half"

_REL_UNIT = r"(?:seconds?|secs?|minutes?|mins?|hours?|hrs?|days?|weeks?)"
_REL_NUM = (
    rf"(?:\d+(?:\.\d+)?|{_WORD_NUM}|a\s+couple(?:\s+of)?|a\s+few|an?)"
)
_REL_CHUNK = (
    rf"(?:{_REL_NUM}\s+{_REL_UNIT}|half\s+(?:an?\s+)?(?:hour|minute))"
)
_REL_SPAN = (
    rf"{_REL_CHUNK}(?:\s*,?\s*(?:and\s+)?(?:a\s+half|{_REL_CHUNK}))*"
)

_RELATIVE_PATTERNS = [
    re.compile(
        rf"\b(?:in|after|within)\s+(?:about\s+|around\s+|like\s+|another\s+)?"
        rf"(?P<span>{_REL_SPAN})\b",
        _I,
    ),
    re.compile(rf"\b(?P<span>{_REL_SPAN})\s+from\s+now\b", _I),
]

# Only used when nothing else gave a time: "set a reminder for 10 minutes".
_RELATIVE_FOR = re.compile(rf"\bfor\s+(?P<span>{_REL_SPAN})\b", _I)

_REL_PIECE = re.compile(
    rf"(?P<num>{_REL_NUM})\s+(?P<unit>{_REL_UNIT})"
    rf"|half\s+(?:an?\s+)?(?P<halfunit>hour|minute)"
    rf"|(?P<ahalf>a\s+half)",
    _I,
)

# ---------- dates: "on December 10", "on the 10th", "10 December"

_DATE_PATTERNS = [
    re.compile(
        rf"\b(?:on\s+)?(?P<month>{_MONTH_RE})\s+(?:the\s+)?"
        rf"(?P<day>\d{{1,2}})(?:st|nd|rd|th)?\b(?![:.]\d)",
        _I,
    ),
    re.compile(
        rf"\b(?:on\s+)?(?:the\s+)?(?P<day>\d{{1,2}})(?:st|nd|rd|th)"
        rf"(?:\s+of\s+(?P<month>{_MONTH_RE}))?\b",
        _I,
    ),
    re.compile(
        rf"\b(?:on\s+)?(?:the\s+)?(?P<day>\d{{1,2}})\s+(?P<month>{_MONTH_RE})\b",
        _I,
    ),
]

# ---------- day words. (?!') keeps "today's meeting" in the task.

_DAY_PATTERNS = [
    (re.compile(r"\b(?:by\s+)?(?:the\s+)?day\s+after\s+tomorrow\b(?!')", _I), 2, None),
    (re.compile(r"\b(?:by\s+)?tonight\b(?!')", _I), 0, "night"),
    (re.compile(r"\b(?:by\s+)?(?:tomorrow|tomorow|tmrw)\b(?!')", _I), 1, None),
    (re.compile(r"\b(?:by\s+)?(?:later\s+)?today\b(?!')", _I), 0, None),
]

_WEEKDAY_PATTERN = re.compile(
    rf"\b(?:(?:on|by)\s+)?(?:(?P<which>next|this|coming)\s+)?"
    rf"(?P<day>{_WEEKDAY_RE})s?\b(?!')",
    _I,
)

# "this evening", "in the morning", "at night", "tomorrow afternoon".
_PERIOD_PATTERN = re.compile(
    rf"\b(?:(?P<pre>this|in\s+the|at|tomorrow|tonight|{_WEEKDAY_RE})\s+)?"
    rf"(?P<period>morning|afternoon|evening|night)\b",
    _I,
)

_PERIOD_DEFAULTS = {
    "morning": (9, 0),
    "afternoon": (14, 0),
    "evening": (18, 0),
    "night": (20, 0),
}

# ---------- clock times, tried in this order

_CLOCK_PATTERNS = [
    # noon / midnight
    re.compile(rf"{_PREFIX}\b(?P<special>noon|midday|midnight)\b", _I),
    # 5pm, 5 p.m., 5:30pm, 5.30 pm, 5 o'clock pm
    re.compile(
        rf"{_PREFIX}\b(?P<h>\d{{1,2}})(?:[:.](?P<m>\d{{2}}))?\s*"
        rf"(?:o'?\s?clock\s*)?{_MERIDIEM}",
        _I,
    ),
    # five pm, five thirty p.m.
    re.compile(
        rf"{_PREFIX}\b(?P<hw>{_HOUR_WORD})\b"
        rf"(?:\s+(?P<mw>{_MINUTE_WORD}|o'?\s?clock))?\s*{_MERIDIEM}",
        _I,
    ),
    # 17:30, at 5:30, at 5.30
    re.compile(
        rf"(?:\b(?:at|by|around|for)\s+(?:around\s+)?(?P<h>\d{{1,2}})[:.](?P<m>\d{{2}})"
        rf"|\b(?P<h2>\d{{1,2}}):(?P<m2>\d{{2}}))\b",
        _I,
    ),
    # 5 o'clock
    re.compile(rf"{_PREFIX}\b(?P<h>\d{{1,2}})\s*o'?\s?clock\b", _I),
    # at 5
    re.compile(
        r"\b(?:at|by|around)\s+(?:around\s+)?(?P<h>\d{1,2})\b(?![:.]\d)",
        _I,
    ),
    # at five, at five thirty
    re.compile(
        rf"\b(?:at|by|around)\s+(?:around\s+)?(?P<hw>{_HOUR_WORD})\b"
        rf"(?:\s+(?P<mw>{_MINUTE_WORD}|o'?\s?clock)\b)?(?!\s+of\b)",
        _I,
    ),
    # five o'clock
    re.compile(rf"\b(?P<hw>{_HOUR_WORD})\s+o'?\s?clock\b", _I),
]

# ---------- what starts a reminder request

REMINDER_TRIGGER = re.compile(
    r"\b(?:"
    r"remind\s+(?:me|us|of|to)\b"
    r"|(?:set|make|create|add|schedule|put\s+in)\s+(?:up\s+)?(?:me\s+)?"
    r"(?:a\s+|an\s+|another\s+)?(?:new\s+)?reminder\b"
    r"|reminder\s+(?:to|for|about|that)\b"
    r")",
    _I,
)

# "remind me what we talked about" is a question, not a reminder.
_RECALL_QUESTION = re.compile(
    r"\s*(?:what|who|how|why|where|when|which|whether|if)\b", _I
)

_LEADING_FILLER = re.compile(
    r"^(?:(?:to|for|about|of|that|me|us|please|and|then|so|on|at|by)\b"
    r"[\s,:;.\-]*)+",
    _I,
)

_TRAILING_FILLER = re.compile(
    r"(?:[\s,:;.\-]+(?:please|thanks|thank\s+you|ok|okay|nemo|nimo|for\s+me))+"
    r"[\s.!?,]*$",
    _I,
)

_WAKE_FILLER = re.compile(
    r"^(?:(?:hey|hi|hello|ok|okay|yo|so|um|uh|nemo|nimo|nima|neemo|please|"
    r"can\s+you|could\s+you|would\s+you|will\s+you|and)\b[\s,:;.\-]*)+",
    _I,
)

_WAKE_FILLER_END = re.compile(
    r"(?:[\s,:;.\-]+(?:can\s+you|could\s+you|would\s+you|will\s+you|"
    r"please|and|so|nemo|nimo))+[\s,:;.\-]*$",
    _I,
)


def _prepare_text(text):
    # Curly quotes from speech recognition become straight ones.
    # Each replacement is one character for one character, so
    # positions in the string stay the same.
    text = (
        text.replace("’", "'")
        .replace("‘", "'")
        .replace("“", '"')
        .replace("”", '"')
    )
    return re.sub(r"\s+", " ", text).strip()


def _mask(working, start, end):
    # Blank out a matched time phrase without shifting positions.
    return working[:start] + " " * (end - start) + working[end:]


def _number_from_words(text):
    words = re.sub(r"\s+", " ", text.lower().strip())

    if re.fullmatch(r"\d+(?:\.\d+)?", words):
        return float(words)

    if words in ("a", "an"):
        return 1

    if words.startswith("a couple"):
        return 2

    if words == "a few":
        return 3

    total = 0
    found = False

    for word in re.split(r"[\s-]+", words):
        if word in _ONES:
            total += _ONES[word]
            found = True
        elif word in _TENS:
            total += _TENS[word]
            found = True
        elif word == "oh":
            continue
        else:
            return None

    return total if found else None


def _unit_seconds(unit):
    unit = unit.lower()

    if unit.startswith("sec"):
        return 1
    if unit.startswith("min"):
        return 60
    if unit.startswith(("hour", "hr")):
        return 3600
    if unit.startswith("day"):
        return 86400
    return 604800  # weeks


def _relative_seconds(span):
    """'1 hour and 30 minutes' -> (5400, False). Second value: whole days only."""
    total = 0.0
    last_unit = None
    days_only = True

    for piece in _REL_PIECE.finditer(span):
        if piece.group("num"):
            amount = _number_from_words(piece.group("num"))
            if amount is None:
                continue
            last_unit = _unit_seconds(piece.group("unit"))
            total += amount * last_unit
        elif piece.group("halfunit"):
            last_unit = _unit_seconds(piece.group("halfunit"))
            total += 0.5 * last_unit
        elif piece.group("ahalf") and last_unit:
            total += 0.5 * last_unit
        else:
            continue

        if last_unit < 86400:
            days_only = False

    days_only = days_only and total > 0 and total % 86400 == 0
    return total, days_only


def _resolve_date(month, day_number, today):
    """Next date (today or later) for 'the 10th' or 'December 10'."""
    if month is None:
        year, month_number = today.year, today.month

        for _ in range(13):
            try:
                candidate = today.replace(
                    year=year, month=month_number, day=day_number
                )
            except ValueError:
                candidate = None

            if candidate is not None and candidate >= today:
                return candidate

            month_number += 1
            if month_number > 12:
                month_number = 1
                year += 1

        raise ReminderTimeError(f"I couldn't find a date for the {day_number}th.")

    for year in (today.year, today.year + 1):
        try:
            candidate = today.replace(year=year, month=month, day=day_number)
        except ValueError:
            raise ReminderTimeError("That date doesn't exist.")

        if candidate >= today:
            return candidate

    raise ReminderTimeError("That date doesn't exist.")


def _empty_when():
    return {
        "delta": None,      # seconds from now ("in 5 minutes")
        "days_only": False, # "in 2 days" (a clock time may still apply)
        "day": None,        # ("offset", n) / ("weekday", i, which) / ("date", date)
        "clock": None,      # (hour, minute, "am" / "pm" / None)
        "period": None,     # morning / afternoon / evening / night
    }


def parse_when(text, today=None):
    """
    Find every time phrase in the text.
    Returns (parts, working) where working is the text with the time
    phrases blanked out (same length, so positions still line up).
    """
    today = today or datetime.now().date()
    text = _prepare_text(text)
    working = text
    parts = _empty_when()

    # 1. Relative: "in 5 minutes", "an hour from now"
    for pattern in _RELATIVE_PATTERNS:
        match = pattern.search(working)
        if match:
            seconds, days_only = _relative_seconds(match.group("span"))
            if seconds > 0:
                parts["delta"] = seconds
                parts["days_only"] = days_only
                working = _mask(working, match.start(), match.end())
                break

    # 2. Dates: "on December 10", "on the 10th"
    for pattern in _DATE_PATTERNS:
        match = pattern.search(working)
        if match:
            month_name = match.group("month")
            month = (
                _MONTHS.index(month_name.lower()) + 1
                if month_name
                else None
            )
            try:
                parts["day"] = (
                    "date",
                    _resolve_date(month, int(match.group("day")), today),
                )
            except ReminderTimeError as error:
                # Reported later by resolve_due().
                parts["error"] = str(error)
            working = _mask(working, match.start(), match.end())
            break

    # 3. Day words: today, tonight, tomorrow
    if parts["day"] is None:
        for pattern, offset, period in _DAY_PATTERNS:
            match = pattern.search(working)
            if match:
                parts["day"] = ("offset", offset)
                if period:
                    parts["period"] = period
                working = _mask(working, match.start(), match.end())
                break

    # 4. Weekdays: "on Friday", "next Monday"
    if parts["day"] is None:
        match = _WEEKDAY_PATTERN.search(working)
        if match:
            which = (match.group("which") or "").lower() or None
            parts["day"] = (
                "weekday",
                _WEEKDAYS.index(match.group("day").lower()),
                which,
            )
            working = _mask(working, match.start(), match.end())

    # 5. Clock time: "at 5pm", "17:30", "at noon", "at five thirty"
    for pattern in _CLOCK_PATTERNS:
        match = pattern.search(working)
        if not match:
            continue

        groups = match.groupdict()

        if groups.get("special"):
            special = groups["special"].lower()
            parts["clock"] = (
                (12, 0, "pm")
                if special in ("noon", "midday")
                else (12, 0, "am")
            )
        else:
            if groups.get("hw"):
                hour = _number_from_words(groups["hw"])
            else:
                hour = int(groups.get("h") or groups.get("h2"))

            minute_text = groups.get("mw")
            if minute_text:
                minute = (
                    0
                    if "clock" in minute_text.lower()
                    else _number_from_words(minute_text)
                )
            else:
                minute = int(groups.get("m") or groups.get("m2") or 0)

            meridiem = groups.get("mer")
            meridiem = (meridiem.lower() + "m") if meridiem else None

            parts["clock"] = (int(hour), int(minute), meridiem)

        working = _mask(working, match.start(), match.end())
        break

    # 6. Part of day: "this evening", "tomorrow morning", "at night"
    for match in _PERIOD_PATTERN.finditer(text):
        pre = (match.group("pre") or "").lower()
        if not pre:
            continue
        if pre == "at" and match.group("period").lower() != "night":
            continue
        parts["period"] = match.group("period").lower()
        working = _mask(working, match.start(), match.end())
        break

    # 7. Last resort: "set a reminder for 10 minutes"
    if (
        parts["delta"] is None
        and parts["clock"] is None
        and parts["day"] is None
        and parts["period"] is None
    ):
        match = _RELATIVE_FOR.search(working)
        if match:
            seconds, days_only = _relative_seconds(match.group("span"))
            if seconds > 0:
                parts["delta"] = seconds
                parts["days_only"] = days_only
                working = _mask(working, match.start(), match.end())

    return parts, working


def has_when(parts):
    return any(
        parts.get(key) is not None
        for key in ("delta", "day", "clock", "period", "error")
    )


def merge_when(old, new):
    merged = dict(old)
    for key in ("delta", "day", "clock", "period", "error"):
        if new.get(key) is not None:
            merged[key] = new[key]
    if new.get("delta") is not None:
        merged["days_only"] = new.get("days_only", False)
    return merged


def resolve_due(parts, now=None):
    """
    Turn parsed parts into a datetime.
    Returns None when there isn't enough to pick a time
    (for example "tomorrow" with no hour).
    Raises ReminderTimeError for impossible times.
    """
    now = (now or datetime.now()).replace(microsecond=0)

    if parts.get("error"):
        raise ReminderTimeError(parts["error"])

    delta = parts.get("delta")
    clock = parts.get("clock")
    day = parts.get("day")
    period = parts.get("period")

    if delta is not None:
        if parts.get("days_only") and clock is not None:
            # "in 2 days at 5pm"
            day = ("offset", int(delta // 86400))
        else:
            return now + timedelta(seconds=delta)

    # ---- which hour(s) could the user mean?

    if clock is None:
        if period is None:
            return None
        hour, minute = _PERIOD_DEFAULTS[period]
        hour_options = [hour]
    else:
        hour, minute, meridiem = clock

        if not 0 <= minute <= 59:
            raise ReminderTimeError(
                f"{hour}:{minute:02d} isn't a real time."
            )

        if meridiem:
            if not 1 <= hour <= 12:
                raise ReminderTimeError(
                    f"{hour} {meridiem} isn't a real time."
                )
            hour_options = [hour % 12 + (12 if meridiem == "pm" else 0)]
        elif hour == 0 or 13 <= hour <= 23:
            hour_options = [hour]                       # 24-hour clock
        elif 1 <= hour <= 12:
            if period == "morning":
                hour_options = [hour % 12]
            elif period == "night" and hour == 12:
                hour_options = [0]
            elif period in ("afternoon", "evening", "night"):
                hour_options = [hour % 12 + 12]
            elif day is not None:
                # "tomorrow at 8" -> 8 am, "tomorrow at 3" -> 3 pm
                hour_options = [hour % 12 + 12 if hour == 12 or hour <= 6 else hour]
            else:
                hour_options = [hour % 12, hour % 12 + 12]
        else:
            raise ReminderTimeError(f"{hour}:{minute:02d} isn't a real time.")

    today = now.date()

    def at(date_value, hour_value):
        return datetime.combine(date_value, datetime.min.time()).replace(
            hour=hour_value, minute=minute
        )

    # ---- no day given: the next time that clock time comes round

    if day is None or day == ("offset", 0):
        candidates = sorted(
            at(today + timedelta(days=offset), hour_value)
            for offset in (0, 1)
            for hour_value in hour_options
        )
        future = [c for c in candidates if c > now]

        if len(hour_options) > 1:
            # "at 3" said at 4:30 pm means 3 pm tomorrow, not 3 am.
            daytime = [c for c in future if 7 <= c.hour <= 22]
            if daytime:
                return daytime[0]

        return future[0]

    hour_value = hour_options[0]

    if day[0] == "offset":
        return at(today + timedelta(days=day[1]), hour_value)

    if day[0] == "weekday":
        _, weekday_index, which = day
        days_ahead = (weekday_index - today.weekday()) % 7
        if which == "next" and days_ahead == 0:
            days_ahead = 7
        due = at(today + timedelta(days=days_ahead), hour_value)
        if due <= now:
            due += timedelta(days=7)
        return due

    if day[0] == "date":
        due = at(day[1], hour_value)
        if due <= now:
            raise ReminderTimeError("That time has already passed.")
        return due

    return None


def clean_task(text, before_trigger=False):
    task = re.sub(r"\s+", " ", text).strip(" ,;:-")

    if before_trigger:
        task = _WAKE_FILLER.sub("", task)
        task = _WAKE_FILLER_END.sub("", task)

    previous = None
    while previous != task:
        previous = task
        task = _LEADING_FILLER.sub("", task).strip()
        task = _TRAILING_FILLER.sub("", task).strip()
        task = task.strip(" .,!?;:-\"'")

    return task


def parse_reminder_request(text, today=None):
    """
    Returns None when the text isn't asking for a reminder.
    Otherwise returns {"task": str or None, "parts": dict}.
    """
    text = _prepare_text(text)
    trigger = REMINDER_TRIGGER.search(text)

    if trigger is None:
        return None

    if _RECALL_QUESTION.match(text[trigger.end():]):
        return None

    parts, working = parse_when(text, today)

    task = clean_task(working[trigger.end():])

    if not task:
        # "Call mom at 5pm, remind me"
        task = clean_task(working[:trigger.start()], before_trigger=True)

    return {"task": task or None, "parts": parts}


# LLM replies that claim a reminder exists. The LLM can never create
# one, so a reply like this is always wrong.
FALSE_REMINDER_CLAIM = re.compile(
    r"\b(?:i(?:'ve|\s+have)\s+(?:set|created|scheduled|added|saved)\b[^.\n]*\breminder"
    r"|i(?:'ll|\s+will)\s+(?:remind\s+you|set\s+(?:a|the|that)\s+reminder)"
    r"|reminder\s+(?:has\s+been\s+|is\s+(?:now\s+)?|was\s+)?"
    r"(?:set|created|scheduled|saved)\b)",
    _I,
)


# ============================================================
# MESSAGE BUBBLE
# ============================================================

class MessageBubble(QFrame):

    def __init__(
        self,
        sender,
        message,
        is_user=False,
    ):

        super().__init__()

        self.setObjectName(
            "messageUser"
            if is_user
            else "messageNemo"
        )

        layout = QVBoxLayout(self)

        layout.setContentsMargins(
            16,
            12,
            16,
            12,
        )

        layout.setSpacing(5)

        sender_label = QLabel(sender)

        sender_label.setObjectName(
            "messageSender"
        )

        message_label = QLabel(message)

        message_label.setObjectName(
            "messageLabel"
        )

        message_label.setWordWrap(True)

        message_label.setTextInteractionFlags(
            Qt.TextSelectableByMouse
        )

        layout.addWidget(
            sender_label
        )

        layout.addWidget(
            message_label
        )

        self.setMaximumWidth(
            750
        )


# ============================================================
# VOICE WORKER
# ============================================================

class VoiceWorker(QObject):

    finished = Signal(str)
    error = Signal(str)

    def run(self):

        try:

            print(
                "\n🎤 Voice worker started."
            )

            print(
                "Loading Whisper..."
            )

            whisper_model = WhisperModel(
                "base",
                device="cpu",
                compute_type="int8",
            )

            print(
                "Whisper loaded."
            )

            print(
                "🎤 Listening..."
            )

            recording = sd.rec(
                int(
                    RECORD_SECONDS
                    * MIC_SAMPLE_RATE
                ),
                samplerate=MIC_SAMPLE_RATE,
                channels=1,
                dtype="float32",
            )

            sd.wait()

            audio = recording.flatten()

            if not np.all(
                np.isfinite(audio)
            ):

                self.error.emit(
                    "Invalid microphone audio detected."
                )

                return

            audio_level = np.max(
                np.abs(audio)
            )

            average_level = np.mean(
                np.abs(audio)
            )

            print(
                "Audio level:",
                audio_level,
            )

            print(
                "Average level:",
                average_level,
            )

            if audio_level < 0.001:

                self.finished.emit(
                    ""
                )

                return

            audio_16k = resample_poly(
                audio,
                1,
                3,
            ).astype(
                np.float32
            )

            print(
                "🧠 Transcribing..."
            )

            segments, info = whisper_model.transcribe(
                audio_16k,
                beam_size=5,
                language="en",
            )

            text = " ".join(
                segment.text
                for segment in segments
            ).strip()

            print(
                "📝 Transcription:",
                text,
            )

            self.finished.emit(
                text
            )

        except Exception as e:

            print(
                f"Voice error: {e}"
            )

            self.error.emit(
                str(e)
            )


# ============================================================
# NEMO BACKEND WORKER
# ============================================================

class NemoWorker(QObject):

    finished = Signal(str)
    error = Signal(str)

    def __init__(
        self,
        messages,
        user_input,
    ):

        super().__init__()

        self.messages = messages
        self.user_input = user_input

    def run(self):

        try:

            response = ollama.chat(
                model=MODEL_NAME,
                messages=self.messages,
            )

            reply = response[
                "message"
            ][
                "content"
            ]

            self.finished.emit(
                reply
            )

        except Exception as e:

            self.error.emit(
                str(e)
            )


# ============================================================
# NEMO APPLICATION
# ============================================================

class NemoApp(QMainWindow):

    def __init__(self):

        super().__init__()

        self.setWindowTitle(
            "NEMO — Naturally Embodied Multimodal Operator"
        )

        self.resize(
            1450,
            900,
        )

        self.setMinimumSize(
            1100,
            700,
        )

        # ----------------------------------------------------
        # PERSISTENT DATA
        # ----------------------------------------------------

        self.notes = load_notes()
        self.reminders = load_reminders()
        self.memory = load_memory()

        # A reminder that is waiting for its time or its task,
        # e.g. after "remind me to call mom" -> "What time?"
        self.pending_reminder = None

        # ----------------------------------------------------
        # PERSISTENT CONVERSATION
        # ----------------------------------------------------

        self.conversations = load_conversations()
        self.current_conversation_id = None

        latest = (
            self.conversations[0]
            if self.conversations
            else None
        )

        self.messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            }
        ]

        if latest:
            self.current_conversation_id = latest.get("id")

            self.messages.extend(
                latest.get("messages", [])
            )

        # ----------------------------------------------------
        # THREADS
        # ----------------------------------------------------

        self.voice_thread = None
        self.voice_worker = None

        self.current_thread = None
        self.current_worker = None

        # ----------------------------------------------------
        # REMINDER TIMER
        # ----------------------------------------------------

        self.reminder_timer = QTimer(
            self
        )

        self.reminder_timer.timeout.connect(
            self.check_reminders
        )

        self.reminder_timer.start(
            1000
        )

        # ----------------------------------------------------
        # UI
        # ----------------------------------------------------

        self.setup_ui()

    # ========================================================
    # UI SETUP
    # ========================================================

    def setup_ui(self):

        central = QWidget()

        self.setCentralWidget(
            central
        )

        root = QHBoxLayout(
            central
        )

        root.setContentsMargins(
            0,
            0,
            0,
            0,
        )

        root.setSpacing(
            0
        )

        sidebar = self.create_sidebar()

        root.addWidget(
            sidebar,
            0,
        )

        main_area = QWidget()

        main_layout = QVBoxLayout(
            main_area
        )

        main_layout.setContentsMargins(
            34,
            26,
            34,
            24,
        )

        main_layout.setSpacing(
            18
        )

        header = QHBoxLayout()

        title = QLabel(
            "Good to see you."
        )

        title.setObjectName(
            "pageTitle"
        )

        header.addWidget(
            title
        )

        header.addStretch()

        badge = QLabel(
            "LOCAL  •  PRIVATE"
        )

        badge.setObjectName(
            "localBadge"
        )

        header.addWidget(
            badge
        )

        main_layout.addLayout(
            header
        )

        main_layout.addWidget(
            self.create_hero()
        )

        main_layout.addWidget(
            self.create_conversation(),
            1,
        )

        main_layout.addWidget(
            self.create_input_bar()
        )

        root.addWidget(
            main_area,
            1,
        )

    # ========================================================
    # SIDEBAR
    # ========================================================

    def create_sidebar(self):

        sidebar = QFrame()

        sidebar.setObjectName(
            "sidebar"
        )

        sidebar.setFixedWidth(
            275
        )

        layout = QVBoxLayout(
            sidebar
        )

        layout.setContentsMargins(
            24,
            28,
            24,
            22,
        )

        layout.setSpacing(
            8
        )

        brand = QLabel(
            "NEMO"
        )

        brand.setObjectName(
            "brand"
        )

        layout.addWidget(
            brand
        )

        subtitle = QLabel(
            "Naturally Embodied\n"
            "Multimodal Operator"
        )

        subtitle.setObjectName(
            "subtitle"
        )

        layout.addWidget(
            subtitle
        )

        layout.addSpacing(
            22
        )

        online = QFrame()

        online.setStyleSheet(
            f"""
            QFrame {{
                background: #1D1825;
                border: 1px solid {BORDER};
                border-radius: 12px;
            }}
            """
        )

        online_layout = QHBoxLayout(
            online
        )

        online_layout.setContentsMargins(
            12,
            9,
            12,
            9,
        )

        dot = QLabel(
            "●"
        )

        dot.setStyleSheet(
            f"color: {GREEN}; font-size: 12px;"
        )

        online_text = QLabel(
            "NEMO is online"
        )

        online_text.setStyleSheet(
            "font-weight: 700;"
        )

        online_layout.addWidget(
            dot
        )

        online_layout.addWidget(
            online_text
        )

        online_layout.addStretch()

        layout.addWidget(
            online
        )

        layout.addSpacing(
            28
        )

        section = QLabel(
            "ASSISTANT"
        )

        section.setStyleSheet(
            f"""
            color: {PURPLE};
            font-size: 12px;
            font-weight: 700;
            """
        )

        layout.addWidget(
            section
        )

        layout.addSpacing(
            8
        )

        self.add_sidebar_button(
            layout,
            "💬",
            "Conversation",
        )

        self.add_sidebar_button(
            layout,
            "📝",
            "Notes",
        )

        self.add_sidebar_button(
            layout,
            "⏰",
            "Reminders",
        )

        self.add_sidebar_button(
            layout,
            "🧠",
            "Memory",
        )

        layout.addStretch()

        footer_line = QFrame()

        footer_line.setFixedHeight(
            1
        )

        footer_line.setStyleSheet(
            f"background: {BORDER};"
        )

        layout.addWidget(
            footer_line
        )

        footer = QLabel(
            "NEMO V0\n"
            "Local AI Assistant"
        )

        footer.setStyleSheet(
            f"""
            color: {TEXT_MUTED};
            font-size: 12px;
            """
        )

        layout.addWidget(
            footer
        )

        return sidebar

    # ========================================================
    # SIDEBAR BUTTON
    # ========================================================

    def add_sidebar_button(
        self,
        layout,
        icon,
        text,
    ):

        button = QPushButton(
            f"{icon}    {text}"
        )

        button.setObjectName(
            "sidebarButton"
        )

        button.setCursor(
            Qt.PointingHandCursor
        )

        button.clicked.connect(
            lambda: self.navigation_clicked(
                text
            )
        )

        layout.addWidget(
            button
        )

    # ========================================================
    # HERO
    # ========================================================

    def create_hero(self):

        hero = QFrame()

        hero.setObjectName(
            "hero"
        )

        hero_layout = QHBoxLayout(
            hero
        )

        hero_layout.setContentsMargins(
            30,
            18,
            38,
            18,
        )

        hero_layout.setSpacing(
            42
        )

        avatar_container = QWidget()

        avatar_layout = QVBoxLayout(
            avatar_container
        )

        avatar_layout.setContentsMargins(
            0,
            0,
            0,
            0,
        )

        avatar_layout.setAlignment(
            Qt.AlignCenter
        )

        self.avatar = QLabel()

        self.avatar.setAlignment(
            Qt.AlignCenter
        )

        self.avatar.setMinimumSize(
            350,
            280,
        )

        self.avatar.setSizePolicy(
            QSizePolicy.Expanding,
            QSizePolicy.Expanding,
        )

        if AVATAR_PATH.exists():

            pixmap = QPixmap(
                str(AVATAR_PATH)
            )

            self.avatar.setPixmap(
                pixmap.scaled(
                    QSize(
                        390,
                        330,
                    ),
                    Qt.KeepAspectRatio,
                    Qt.SmoothTransformation,
                )
            )

        else:

            self.avatar.setText(
                "NEMO\n\n"
                "nemo_avatar.png\n"
                "not found"
            )

        avatar_layout.addWidget(
            self.avatar
        )

        hero_layout.addWidget(
            avatar_container,
            1,
        )

        info = QWidget()

        info_layout = QVBoxLayout(
            info
        )

        info_layout.setContentsMargins(
            0,
            0,
            0,
            0,
        )

        info_layout.setAlignment(
            Qt.AlignVCenter
        )

        name = QLabel(
            "NEMO"
        )

        name.setObjectName(
            "heroName"
        )

        info_layout.addWidget(
            name
        )

        description = QLabel(
            "Naturally Embodied Multimodal Operator"
        )

        description.setObjectName(
            "heroDescription"
        )

        info_layout.addWidget(
            description
        )

        info_layout.addSpacing(
            18
        )

        status_row = QHBoxLayout()

        status_dot = QLabel(
            "●"
        )

        status_dot.setObjectName(
            "statusDot"
        )

        self.status_label = QLabel(
            "Ready to assist"
        )

        self.status_label.setObjectName(
            "status"
        )

        status_row.addWidget(
            status_dot
        )

        status_row.addWidget(
            self.status_label
        )

        status_row.addStretch()

        info_layout.addLayout(
            status_row
        )

        info_layout.addSpacing(
            14
        )

        description_text = QLabel(
            "Talk to me, ask me something,\n"
            "or tell me what you need."
        )

        description_text.setStyleSheet(
            f"""
            color: {TEXT_MUTED};
            font-size: 14px;
            """
        )

        info_layout.addWidget(
            description_text
        )

        hero_layout.addWidget(
            info,
            1,
        )

        return hero

    # ========================================================
    # CONVERSATION
    # ========================================================

    def create_conversation(self):

        frame = QFrame()

        frame.setObjectName(
            "conversation"
        )

        layout = QVBoxLayout(
            frame
        )

        layout.setContentsMargins(
            22,
            18,
            22,
            18,
        )

        self.scroll = QScrollArea()

        self.scroll.setWidgetResizable(
            True
        )

        self.scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarAlwaysOff
        )

        self.message_container = QWidget()

        self.message_layout = QVBoxLayout(
            self.message_container
        )

        self.message_layout.setContentsMargins(
            8,
            8,
            8,
            8,
        )

        self.message_layout.setSpacing(
            12
        )

        self.message_layout.addStretch()

        self.empty_label = QLabel(
            "Your conversation with NEMO will appear here."
        )

        self.empty_label.setObjectName(
            "emptyConversation"
        )

        self.empty_label.setAlignment(
            Qt.AlignCenter
        )

        self.message_layout.insertWidget(
            0,
            self.empty_label,
        )

        self.scroll.setWidget(
            self.message_container
        )

        layout.addWidget(
            self.scroll
        )

        return frame

    # ========================================================
    # INPUT
    # ========================================================

    def create_input_bar(self):

        frame = QFrame()

        frame.setObjectName(
            "inputBar"
        )

        layout = QHBoxLayout(
            frame
        )

        layout.setContentsMargins(
            14,
            9,
            9,
            9,
        )

        layout.setSpacing(
            10
        )

        self.input = QLineEdit()

        self.input.setObjectName(
            "input"
        )

        self.input.setPlaceholderText(
            "Talk to NEMO..."
        )

        self.input.returnPressed.connect(
            self.send_message
        )

        layout.addWidget(
            self.input,
            1,
        )

        self.mic_button = QPushButton(
            "🎙"
        )

        self.mic_button.setObjectName(
            "micButton"
        )

        self.mic_button.setFixedSize(
            48,
            48,
        )

        self.mic_button.setCursor(
            Qt.PointingHandCursor
        )

        self.mic_button.clicked.connect(
            self.start_voice_input
        )

        layout.addWidget(
            self.mic_button
        )

        self.send_button = QPushButton(
            "Send"
        )

        self.send_button.setObjectName(
            "sendButton"
        )

        self.send_button.setFixedHeight(
            48
        )

        self.send_button.clicked.connect(
            self.send_message
        )

        layout.addWidget(
            self.send_button
        )

        return frame

    # ========================================================
    # VOICE INPUT
    # ========================================================

    def start_voice_input(self):

        if self.voice_thread is not None:
            return

        if self.current_thread is not None:
            return

        self.set_status(
            "Listening..."
        )

        self.mic_button.setEnabled(
            False
        )

        self.send_button.setEnabled(
            False
        )

        self.input.setEnabled(
            False
        )

        self.voice_thread = QThread()

        self.voice_worker = VoiceWorker()

        self.voice_worker.moveToThread(
            self.voice_thread
        )

        self.voice_thread.started.connect(
            self.voice_worker.run
        )

        self.voice_worker.finished.connect(
            self.handle_voice_result
        )

        self.voice_worker.error.connect(
            self.handle_voice_error
        )

        self.voice_worker.finished.connect(
            self.voice_thread.quit
        )

        self.voice_worker.error.connect(
            self.voice_thread.quit
        )

        self.voice_thread.finished.connect(
            self.voice_finished
        )

        self.voice_thread.start()

    # ========================================================
    # VOICE RESULT
    # ========================================================

    def handle_voice_result(
        self,
        text,
    ):

        text = text.strip()

        if not text:

            self.set_status(
                "Ready to assist"
            )

            return

        print(
            f"\nYou: {text}"
        )

        self.input.setText(
            text
        )

        self.send_message()
    # ========================================================
    # VOICE ERROR
    # ========================================================

    def handle_voice_error(
        self,
        error,
    ):

        print(
            f"Voice error: {error}"
        )

        self.add_message(
            "NEMO",
            "I couldn't access the microphone right now.\n\n"
            f"{error}",
            False,
        )

        self.set_status(
            "Ready to assist"
        )

    # ========================================================
    # VOICE CLEANUP
    # ========================================================

    def voice_finished(self):

        if self.voice_thread is not None:

            self.voice_thread.deleteLater()

        self.voice_thread = None
        self.voice_worker = None

        if self.current_thread is None:

            self.mic_button.setEnabled(
                True
            )

            self.send_button.setEnabled(
                True
            )

            self.input.setEnabled(
                True
            )

    # ========================================================
    # SEND MESSAGE
    # ========================================================

    def send_message(self):

        user_input = self.input.text().strip()

        if not user_input:
            return

        if self.current_thread is not None:
            return

        self.empty_label.hide()

        self.add_message(
            "You",
            user_input,
            True,
        )

        self.input.clear()

        self.messages.append(
            {
                "role": "user",
                "content": user_input,
            }
        )

        self.current_conversation_id = save_conversation(
            self.messages,
            self.current_conversation_id,
        )

        # ====================================================
        # DETERMINISTIC ROUTER
        #
        # IMPORTANT:
        # Tool requests NEVER reach Phi.
        # ====================================================

        handled, reply = self.route_request(
            user_input
        )

        if handled:

            self.messages.append(
                {
                    "role": "assistant",
                    "content": reply,
                }
            )

            self.current_conversation_id = save_conversation(
                self.messages,
                self.current_conversation_id,
            )

            self.add_message(
                "NEMO",
                reply,
                False,
            )

            self.set_status(
                "Speaking..."
            )

            self.speak(
                reply
            )

            self.set_status(
                "Ready to assist"
            )

            self.restore_input()

            return

        # ====================================================
        # NORMAL LLM REQUEST
        # ====================================================

        self.set_status(
            "Thinking..."
        )

        self.send_button.setEnabled(
            False
        )

        self.mic_button.setEnabled(
            False
        )

        self.input.setEnabled(
            False
        )

        self.current_thread = QThread()

        self.current_worker = NemoWorker(
            self.messages,
            user_input,
        )

        self.current_worker.moveToThread(
            self.current_thread
        )

        self.current_thread.started.connect(
            self.current_worker.run
        )

        self.current_worker.finished.connect(
            self.handle_response
        )

        self.current_worker.error.connect(
            self.handle_error
        )

        self.current_worker.finished.connect(
            self.current_thread.quit
        )

        self.current_worker.error.connect(
            self.current_thread.quit
        )

        self.current_thread.finished.connect(
            self.worker_finished
        )

        self.current_thread.start()

    # ========================================================
    # DETERMINISTIC ROUTER
    # ========================================================

    def route_request(
        self,
        user_input,
    ):

        text = self.normalize_text(
            user_input
        )

        # Reload persisted stores before every stored-data operation.
        # Disk is the source of truth, not stale in-memory copies.
        self.notes = load_notes()
        self.reminders = load_reminders()
        self.memory = load_memory()

        # ----------------------------------------------------
        # ANSWER TO A REMINDER QUESTION
        #
        # e.g. NEMO asked "What time?" and the user said "5 pm".
        # Without this, the answer went to Phi, which then
        # claimed it had set a reminder that never existed.
        # ----------------------------------------------------

        if self.pending_reminder is not None:

            reply = self.continue_pending_reminder(
                user_input
            )

            if reply is not None:
                return True, reply

        # ----------------------------------------------------
        # REMINDER DELETE / LIST (checked before creation)
        # ----------------------------------------------------

        if self.is_reminder_delete_request(text):
            return True, (
                "To delete a reminder, open Reminders in the sidebar, "
                "select it, and click Delete Selected."
            )

        if self.is_reminder_list_request(text):
            return True, self.format_reminders()

        # ----------------------------------------------------
        # REMINDER CREATION
        #
        # Reminder requests never go to Phi, where they could
        # be hallucinated. If something is missing, NEMO asks.
        # ----------------------------------------------------

        request = parse_reminder_request(
            user_input
        )

        if request is not None:

            return True, self.complete_reminder(
                request["task"],
                request["parts"],
            )

        # ----------------------------------------------------
        # NOTE CREATION
        # ----------------------------------------------------

        note = self.extract_note(
            user_input
        )

        if note is not None:

            note_item = {
                "id": str(
                    uuid.uuid4()
                ),
                "text": note,
                "created_at": datetime.now().isoformat(),
            }

            self.notes.append(
                note_item
            )

            save_notes(
                self.notes
            )

            return True, (
                f"Got it. I've saved that note: "
                f"{note}"
            )

        # ----------------------------------------------------
        # NOTE LIST
        # ----------------------------------------------------

        if self.is_note_list_request(
            text
        ):

            return True, self.format_notes()

        # ----------------------------------------------------
        # MEMORY CREATION
        # ----------------------------------------------------

        memory = self.extract_memory(
            user_input
        )

        if memory is not None:

            memory_item = {
                "id": str(
                    uuid.uuid4()
                ),
                "text": memory,
                "created_at": datetime.now().isoformat(),
            }

            self.memory.append(
                memory_item
            )

            save_memory(
                self.memory
            )

            return True, (
                f"I'll remember that: {memory}"
            )

        # ----------------------------------------------------
        # MEMORY QUERY
        # ----------------------------------------------------

        if self.is_memory_query(
            text
        ):

            return True, self.format_memory()

        # ----------------------------------------------------
        # CLOCK
        # ----------------------------------------------------

        clock_reply = self.clock_tool(
            text
        )

        if clock_reply is not None:

            return True, clock_reply

        # ----------------------------------------------------
        # STORE / SHOP SEARCH
        # ----------------------------------------------------

        store_query = self.extract_store_search(
            user_input
        )

        if store_query is not None:

            return True, self.find_stores(
                store_query
            )

        # ----------------------------------------------------
        # NO DETERMINISTIC TOOL
        #
        # Send to Phi.
        # ----------------------------------------------------

        return False, None

    # ========================================================
    # NORMALIZE TEXT
    # ========================================================

    def normalize_text(
        self,
        text,
    ):

        text = text.lower().strip()

        text = re.sub(
            r"\s+",
            " ",
            text,
        )

        return text

    # ========================================================
    # REMINDER: SAVE IT, OR ASK FOR WHAT IS MISSING
    # ========================================================

    def complete_reminder(
        self,
        task,
        parts,
        due=None,
    ):

        if due is None:

            try:
                due = resolve_due(parts)

            except ReminderTimeError as error:
                # Forget the bad time and ask again.
                self.pending_reminder = {
                    "task": task,
                    "parts": _empty_when(),
                    "due": None,
                }

                return (
                    f"{error} What time should I remind you?"
                )

        if task and due:
            return self.save_new_reminder(
                task,
                due,
            )

        # Something is missing: remember what we have and ask.
        self.pending_reminder = {
            "task": task,
            "parts": parts,
            "due": due,
        }

        if task:
            return (
                f"Got it: {task}. "
                "What time should I remind you?"
            )

        if due:
            return (
                "What should I remind you about "
                f"{self.format_datetime(due)}?"
            )

        return (
            "Sure. What should I remind you about, and when?"
        )

    # ========================================================
    # REMINDER: THE USER ANSWERS NEMO'S QUESTION
    # ========================================================

    def continue_pending_reminder(
        self,
        user_input,
    ):

        pending = self.pending_reminder
        text = self.normalize_text(user_input)

        if re.match(
            r"^(?:cancel|never\s*mind|forget\s+it|no|nope|stop|"
            r"nothing|don'?t)\b",
            text,
        ):
            self.pending_reminder = None
            return "Okay, I won't set that reminder."

        # A brand-new request replaces the pending one.
        if (
            REMINDER_TRIGGER.search(user_input)
            or self.is_reminder_list_request(text)
            or self.is_reminder_delete_request(text)
        ):
            self.pending_reminder = None
            return None

        answer = _prepare_text(user_input)

        # After "What time?", a bare "5", "5:30" or "five" is a time.
        if re.fullmatch(
            rf"(?:\d{{1,2}}(?:[:.]\d{{2}})?|(?:{_HOUR_WORD})"
            rf"(?:\s+{_MINUTE_WORD})?)[\s.!?]*",
            answer,
            flags=re.IGNORECASE,
        ):
            answer = "at " + answer.rstrip(" .!?")

        try:
            new_parts, working = parse_when(answer)
        except ReminderTimeError as error:
            return f"{error} What time should I remind you?"

        task = pending["task"]
        due = pending["due"]

        if task is None:

            # NEMO asked what the reminder is for. A question or
            # another command means the user moved on.
            if re.match(
                r"^(?:what|who|how|why|where|which|is|are|can|could|"
                r"do|does|tell|show|list|take a note|make a note|"
                r"remember)\b",
                text,
            ):
                self.pending_reminder = None
                return None

            task = clean_task(
                working,
                before_trigger=True,
            ) or None

            if task is None and not has_when(new_parts):
                return (
                    "What should I remind you about? "
                    "Say cancel to drop it."
                )

        elif not has_when(new_parts):

            # NEMO asked for a time and didn't get one.
            self.pending_reminder = None

            if len(text.split()) > 4:
                # Probably a new question: let it through normally.
                return None

            return (
                "I didn't catch a time, so I haven't set that "
                f"reminder ({task}). Try again with a time, "
                "like 'at 5 pm' or 'in 10 minutes'."
            )

        if has_when(new_parts):
            parts = merge_when(
                pending["parts"],
                new_parts,
            )
            due = None
        else:
            parts = pending["parts"]

        return self.complete_reminder(
            task,
            parts,
            due,
        )

    # ========================================================
    # REMINDER: SAVE AND VERIFY
    # ========================================================

    def save_new_reminder(
        self,
        task,
        due,
    ):

        self.pending_reminder = None

        reminder = self.make_reminder(
            task,
            due,
        )

        try:
            self.reminders = load_reminders()
            self.reminders.append(reminder)
            save_reminders(self.reminders)

            # Verify the reminder really reached persistent storage.
            self.reminders = load_reminders()

        except Exception as error:
            print(f"Reminder save error: {error}")
            return (
                f"I couldn't save the reminder: {error}"
            )

        stored = any(
            item.get("id") == reminder["id"]
            for item in self.reminders
        )

        if not stored:
            return (
                "I couldn't confirm that the reminder "
                "was saved."
            )

        return (
            f"I've set the reminder: {task} — "
            f"{self.format_datetime(due)}."
        )

    # ========================================================
    # REMINDER DELETE DETECTION
    # ========================================================

    def is_reminder_delete_request(
        self,
        text,
    ):

        return bool(
            re.search(
                r"^(?:\S+\s+){0,3}?"
                r"(?:cancel|delete|remove|clear|erase|forget)\s+"
                r"(?:my\s+|the\s+|that\s+|this\s+|a\s+|"
                r"all\s+(?:of\s+)?(?:my\s+|the\s+)?)?"
                r"reminders?\b",
                text,
            )
        )

    # ========================================================
    # CREATE REMINDER OBJECT
    # ========================================================

    def make_reminder(
        self,
        task,
        due,
    ):

        return {
            "id": str(
                uuid.uuid4()
            ),
            "task": task,
            "due_at": due.isoformat(),
            "created_at": datetime.now().isoformat(),
            "completed": False,
        }

    # ========================================================
    # REMINDER LIST DETECTION
    # ========================================================

    def is_reminder_list_request(
        self,
        text,
    ):

        phrases = [
            "show my reminders",
            "show reminders",
            "show me my reminders",
            "list my reminders",
            "list reminders",
            "what are my reminders",
            "what reminders do i have",
            "do i have any reminders",
            "check my reminders",
            "reminder list",
            "show reminder list",
            "what did i ask you to remind me",
            "what did i ask you to remind me about",
            "what did i ask you to remind me of",
            "what did you remind me",
            "what have you reminded me",
        ]

        if any(
            phrase in text
            for phrase in phrases
        ):
            return True

        # "any reminders today?", "read me my reminders", ...
        return bool(
            re.search(r"\breminders\b", text)
            and not REMINDER_TRIGGER.search(text)
        )

    # ========================================================
    # FORMAT REMINDERS
    # ========================================================

    def format_reminders(self):

        self.reminders = load_reminders()

        active = [
            reminder
            for reminder in self.reminders
            if not reminder.get(
                "completed",
                False,
            )
        ]

        if not active:

            return (
                "You don't have any stored reminders."
            )

        active.sort(
            key=lambda item: item[
                "due_at"
            ]
        )

        lines = [
            "Here are your stored reminders:"
        ]

        for index, reminder in enumerate(
            active,
            start=1,
        ):

            try:

                due = datetime.fromisoformat(
                    reminder["due_at"]
                )

                formatted = self.format_datetime(
                    due
                )

            except Exception:

                formatted = reminder[
                    "due_at"
                ]

            lines.append(
                f"{index}. "
                f"{reminder['task']} — "
                f"{formatted}"
            )

        return "\n".join(
            lines
        )

    # ========================================================
    # REMINDER CHECKER
    # ========================================================

    def check_reminders(self):

        try:
            reminders = load_reminders()
        except Exception as error:
            print(f"Reminder check error: {error}")
            return

        if not reminders:
            return

        now = datetime.now()

        due_now = []

        for reminder in reminders:

            if reminder.get(
                "completed",
                False,
            ):
                continue

            try:

                due = datetime.fromisoformat(
                    reminder["due_at"]
                )

            except Exception:

                continue

            if due <= now:

                reminder["completed"] = True
                reminder["fired_at"] = now.isoformat()

                due_now.append(
                    (reminder, due)
                )

        self.reminders = reminders

        if not due_now:
            return

        # Save BEFORE speaking. Speaking blocks for a few seconds;
        # saving first means a reminder can never fire twice.
        save_reminders(
            reminders
        )

        self.empty_label.hide()
        self.bring_to_front()

        for reminder, due in due_now:

            if now - due > timedelta(minutes=2):
                # Came due while NEMO was closed.
                message = (
                    f"Missed reminder from "
                    f"{self.format_datetime(due)}: "
                    f"{reminder['task']}"
                )
            else:
                message = (
                    f"Reminder: "
                    f"{reminder['task']}"
                )

            self.add_message(
                "NEMO",
                message,
                False,
            )

            self.set_status(
                "Reminder"
            )

            self.speak(
                message
            )

        self.set_status(
            "Thinking..."
            if self.current_thread is not None
            else "Ready to assist"
        )

    # ========================================================
    # GET THE USER'S ATTENTION
    # ========================================================

    def bring_to_front(self):

        try:

            if self.isMinimized():
                self.showNormal()

            self.raise_()
            self.activateWindow()

            # Flash the taskbar button until the user looks.
            QApplication.alert(
                self,
                0,
            )

        except Exception as error:
            print(f"Window focus error: {error}")

    # ========================================================
    # NOTE EXTRACTION
    # ========================================================

    def extract_note(
        self,
        original_text,
    ):

        text = original_text.strip()

        patterns = [
            r"^take a note(?:\s+that)?\s+(.+)$",
            r"^make a note(?:\s+that)?\s+(.+)$",
            r"^note this[:\s]+(.+)$",
            r"^save this[:\s]+(.+)$",
            r"^save a note[:\s]+(.+)$",
            r"^write this down[:\s]+(.+)$",
        ]

        lowered = text.lower()

        if lowered.startswith(
            "remember that "
        ):
            return None

        for pattern in patterns:

            match = re.match(
                pattern,
                text,
                flags=re.IGNORECASE,
            )

            if match:

                return match.group(1).strip()

        return None

    # ========================================================
    # NOTE LIST DETECTION
    # ========================================================

    def is_note_list_request(
        self,
        text,
    ):

        phrases = [
            "show my notes",
            "show notes",
            "show me my notes",
            "list my notes",
            "list notes",
            "read my notes",
            "read notes",
            "what are my notes",
            "what notes do i have",
            "do i have any notes",
            "check my notes",
        ]

        return any(
            phrase in text
            for phrase in phrases
        )

    # ========================================================
    # FORMAT NOTES
    # ========================================================

    def format_notes(self):

        self.notes = load_notes()

        if not self.notes:

            return (
                "You don't have any stored notes."
            )

        lines = [
            "Here are your stored notes:"
        ]

        for index, note in enumerate(
            self.notes,
            start=1,
        ):

            lines.append(
                f"{index}. {note['text']}"
            )

        return "\n".join(
            lines
        )

    # ========================================================
    # MEMORY EXTRACTION
    # ========================================================

    def extract_memory(
        self,
        original_text,
    ):

        text = original_text.strip()

        patterns = [
            r"^remember that\s+(.+)$",
            r"^remember\s+(.+)$",
            r"^please remember that\s+(.+)$",
        ]

        for pattern in patterns:

            match = re.match(
                pattern,
                text,
                flags=re.IGNORECASE,
            )

            if match:

                memory = match.group(1).strip()

                if memory:
                    return memory

        return None

    # ========================================================
    # MEMORY QUERY
    # ========================================================

    def is_memory_query(
        self,
        text,
    ):

        phrases = [
            "what do you remember about me",
            "what do you know about me",
            "what have you remembered about me",
            "show my memory",
            "show me your memory",
            "show my memories",
            "list my memories",
            "what do you remember",
        ]

        return any(
            phrase in text
            for phrase in phrases
        )

    # ========================================================
    # FORMAT MEMORY
    # ========================================================

    def format_memory(self):

        self.memory = load_memory()

        if not self.memory:

            return (
                "I don't have any persistent memories "
                "stored about you yet."
            )

        lines = [
            "Here is what I have explicitly stored:"
        ]

        for index, item in enumerate(
            self.memory,
            start=1,
        ):

            lines.append(
                f"{index}. {item['text']}"
            )

        return "\n".join(
            lines
        )

    # ========================================================
    # CLOCK TOOL
    # ========================================================

    def clock_tool(
        self,
        text,
    ):

        time_patterns = [
            "what time",
            "what is the time",
            "whats the time",
            "what's the time",
            "current time",
            "time right now",
            "time now",
            "what time now",
            "tell me the time",
            "tell me what time it is",
            "can you tell me the time",
            "do you know the time",
            "do you know what time it is",
        ]

        date_patterns = [
            "what date",
            "what is the date",
            "whats the date",
            "what's the date",
            "current date",
            "today's date",
            "todays date",
            "what day is it",
            "what day is today",
            "what is today's date",
            "what is todays date",
            "tell me the date",
            "tell me today's date",
            "tell me todays date",
            "what date is it",
        ]

        for pattern in time_patterns:

            if pattern in text:

                now = datetime.now()

                return (
                    f"It is currently "
                    f"{now.strftime('%I:%M %p').lstrip('0')} "
                    f"on "
                    f"{now.strftime('%A, %B %d, %Y')}."
                )

        for pattern in date_patterns:

            if pattern in text:

                now = datetime.now()

                return (
                    f"Today is "
                    f"{now.strftime('%A, %B %d, %Y')}."
                )

        return None

    # ========================================================
    # STORE SEARCH DETECTION
    # ========================================================

    def extract_store_search(
        self,
        original_text,
    ):

        text = original_text.strip()

        lowered = text.lower()

        store_triggers = [
            "find stores",
            "find a store",
            "find me stores",
            "find me a store",
            "find shops",
            "find a shop",
            "find me shops",
            "find me a shop",
            "stores near",
            "shops near",
            "store near",
            "shop near",
            "where can i buy",
            "where can i find",
            "find places to buy",
        ]

        if not any(
            trigger in lowered
            for trigger in store_triggers
        ):
            return None

        # ----------------------------------------------------
        # Extract location after "near"
        # ----------------------------------------------------

        near_match = re.search(
            r"\bnear\s+(.+)$",
            text,
            flags=re.IGNORECASE,
        )

        if near_match:

            location = near_match.group(
                1
            ).strip()

            return location

        # ----------------------------------------------------
        # "where can i buy X"
        # ----------------------------------------------------

        buy_match = re.search(
            r"where can i (?:buy|find)\s+(.+)$",
            text,
            flags=re.IGNORECASE,
        )

        if buy_match:

            return buy_match.group(
                1
            ).strip()

        return text

    # ========================================================
    # STORE SEARCH
    # ========================================================

    def find_stores(
        self,
        query,
    ):

        query = query.strip()

        if not query:

            return (
                "Tell me what kind of store or product "
                "you're looking for and where."
            )

        maps_query = (
            f"stores near {query}"
        )

        maps_url = (
            "https://www.google.com/maps/search/"
            + maps_query.replace(
                " ",
                "+",
            )
        )

        try:

            # Windows can sometimes return False from webbrowser.open()
            # without raising an exception. Use it first, then fall back
            # to the Windows shell URL handler if it did not launch.
            opened = webbrowser.open_new_tab(maps_url)

            if not opened and sys.platform.startswith("win"):
                os.startfile(maps_url)

            return (
                f"I opened a Google Maps search for "
                f"stores near {query}."
            )

        except Exception as e:

            print(
                f"Store search error: {e}"
            )

            return (
                f"I couldn't open the store search "
                f"automatically. Search Google Maps "
                f"for stores near {query}."
            )

    # ========================================================
    # FORMAT DATETIME
    # ========================================================

    def format_datetime(
        self,
        value,
    ):

        time_text = value.strftime(
            "%I:%M %p"
        ).lstrip(
            "0"
        )

        today = datetime.now().date()

        if value.date() == today:
            day_text = "today"
        elif value.date() == today + timedelta(days=1):
            day_text = "tomorrow"
        else:
            # "Friday, December 11" (no leading zero, reads better aloud)
            day_text = (
                f"{value.strftime('%A, %B')} {value.day}"
            )

        return f"{day_text} at {time_text}"

    # ========================================================
    # RESPONSE
    # ========================================================

    def handle_response(
        self,
        reply,
    ):

        # Phi can't create reminders. If it says it did, correct it
        # so the user isn't left waiting for a reminder that won't come.
        if FALSE_REMINDER_CLAIM.search(reply):
            reply += (
                "\n\n(Heads up: no reminder was actually saved. "
                "To set one, say something like: "
                "remind me to call mom at 5 pm.)"
            )

        self.messages.append(
            {
                "role": "assistant",
                "content": reply,
            }
        )

        self.current_conversation_id = save_conversation(
            self.messages,
            self.current_conversation_id,
        )

        self.add_message(
            "NEMO",
            reply,
            False,
        )

        self.set_status(
            "Speaking..."
        )

        self.speak(
            reply
        )

        self.set_status(
            "Ready to assist"
        )

    # ========================================================
    # ERROR
    # ========================================================

    def handle_error(
        self,
        error,
    ):

        error_message = (
            "I ran into a problem connecting "
            "to my local AI brain.\n\n"
            f"{error}"
        )

        self.add_message(
            "NEMO",
            error_message,
            False,
        )

        self.set_status(
            "Ready to assist"
        )

    # ========================================================
    # WORKER CLEANUP
    # ========================================================

    def worker_finished(self):

        if self.current_thread is not None:

            self.current_thread.deleteLater()

        self.current_worker = None
        self.current_thread = None

        self.restore_input()

    # ========================================================
    # RESTORE INPUT
    # ========================================================

    def restore_input(self):

        self.send_button.setEnabled(
            True
        )

        self.mic_button.setEnabled(
            True
        )

        self.input.setEnabled(
            True
        )

        self.input.setFocus()

        self.set_status(
            "Ready to assist"
        )

    # ========================================================
    # ADD MESSAGE
    # ========================================================

    def add_message(
        self,
        sender,
        message,
        is_user,
    ):

        bubble = MessageBubble(
            sender,
            message,
            is_user,
        )

        row = QHBoxLayout()

        if is_user:

            row.addStretch()

            row.addWidget(
                bubble
            )

        else:

            row.addWidget(
                bubble
            )

            row.addStretch()

        self.message_layout.insertLayout(
            self.message_layout.count() - 1,
            row,
        )

        self.scroll_to_bottom()

    # ========================================================
    # SCROLL
    # ========================================================

    def scroll_to_bottom(self):

        scrollbar = (
            self.scroll.verticalScrollBar()
        )

        scrollbar.setValue(
            scrollbar.maximum()
        )

    # ========================================================
    # TEXT TO SPEECH
    # ========================================================

    def speak(
        self,
        text,
    ):

        try:

            # PowerShell also treats curly single quotes as quote
            # marks, so turn them into plain ones before escaping.
            safe_text = (
                text.replace("‘", "'")
                .replace("’", "'")
                .replace("‚", "'")
                .replace("‛", "'")
                .replace(
                    "'",
                    "''",
                )
            )

            powershell_command = (
                "Add-Type -AssemblyName System.Speech; "
                "$speaker = New-Object "
                "System.Speech.Synthesis.SpeechSynthesizer; "
                f"$speaker.Speak('{safe_text}'); "
                "$speaker.Dispose()"
            )

            subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                                        powershell_command,
                ],
                check=True,
            )

        except Exception as e:

            print(
                f"TTS error: {e}"
            )

    # ========================================================
    # STATUS
    # ========================================================

    def set_status(
        self,
        status,
    ):

        self.status_label.setText(
            status
        )

    # ========================================================
    # NAVIGATION
    # ========================================================

    def navigation_clicked(
        self,
        section,
    ):

        if section == "Conversation":

            self.show_conversation_history()

        elif section == "Notes":

            self.show_notes_dialog()

        elif section == "Reminders":

            self.show_reminders_dialog()

        elif section == "Memory":

            self.show_memory_dialog()


    # ========================================================
    # CONVERSATION HISTORY
    # ========================================================

    def show_conversation_history(self):

        self.conversations = load_conversations()

        dialog = QDialog(self)
        dialog.setWindowTitle("NEMO — Conversation History")
        dialog.resize(760, 560)

        layout = QVBoxLayout(dialog)

        title = QLabel("Previous Conversations")
        title.setStyleSheet(
            "font-size: 24px; font-weight: 700;"
        )
        layout.addWidget(title)

        list_widget = QListWidget()

        for conversation in self.conversations:
            messages = conversation.get("messages", [])
            user_messages = [
                item.get("content", "")
                for item in messages
                if item.get("role") == "user"
            ]

            preview = (
                user_messages[-1]
                if user_messages
                else "Empty conversation"
            )

            updated = conversation.get("updated_at", "")
            try:
                stamp = datetime.fromisoformat(updated).strftime(
                    "%b %d, %Y at %I:%M %p"
                ).lstrip("0")
            except Exception:
                stamp = updated

            item = QListWidgetItem(
                f"{stamp} — {preview[:90]}"
            )
            item.setData(
                Qt.UserRole,
                conversation.get("id"),
            )
            list_widget.addItem(item)

        layout.addWidget(list_widget)

        button_row = QHBoxLayout()

        load_button = QPushButton("Open Selected")
        new_button = QPushButton("New Conversation")
        close_button = QPushButton("Close")

        button_row.addWidget(load_button)
        button_row.addWidget(new_button)
        button_row.addStretch()
        button_row.addWidget(close_button)

        layout.addLayout(button_row)

        def open_selected():
            item = list_widget.currentItem()

            if item is None:
                return

            conversation_id = item.data(Qt.UserRole)

            conversation = next(
                (
                    item
                    for item in self.conversations
                    if item.get("id") == conversation_id
                ),
                None,
            )

            if conversation is None:
                return

            self.load_conversation(conversation)
            dialog.accept()

        load_button.clicked.connect(open_selected)

        new_button.clicked.connect(
            lambda: (
                self.start_new_conversation(),
                dialog.accept(),
            )
        )

        close_button.clicked.connect(dialog.reject)

        dialog.exec()

    def load_conversation(self, conversation):

        self.pending_reminder = None
        self.current_conversation_id = conversation.get("id")

        self.messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            }
        ]

        self.messages.extend(
            conversation.get("messages", [])
        )

        # Clear visible chat.
        while self.message_layout.count() > 1:
            item = self.message_layout.takeAt(0)
            widget = item.widget()

            if widget is not None:
                widget.deleteLater()

        self.empty_label.hide()

        for message in conversation.get("messages", []):
            role = message.get("role")

            if role == "user":
                self.add_message(
                    "You",
                    message.get("content", ""),
                    True,
                )

            elif role == "assistant":
                self.add_message(
                    "NEMO",
                    message.get("content", ""),
                    False,
                )

        self.set_status("Ready to assist")

    def start_new_conversation(self):

        self.pending_reminder = None
        self.messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            }
        ]

        self.current_conversation_id = str(uuid.uuid4())

        while self.message_layout.count() > 1:
            item = self.message_layout.takeAt(0)
            widget = item.widget()

            if widget is not None:
                widget.deleteLater()

        self.empty_label.show()
        self.set_status("Ready to assist")

    # ========================================================
    # NOTES DIALOG
    # ========================================================

    def show_notes_dialog(self):

        self.notes = load_notes()

        dialog = QDialog(
            self
        )

        dialog.setWindowTitle(
            "NEMO — Notes"
        )

        dialog.resize(
            650,
            500,
        )

        layout = QVBoxLayout(
            dialog
        )

        title = QLabel(
            "Your Notes"
        )

        title.setStyleSheet(
            "font-size: 24px; font-weight: 700;"
        )

        layout.addWidget(
            title
        )

        list_widget = QListWidget()

        for note in self.notes:

            item = QListWidgetItem(
                note["text"]
            )

            item.setData(
                Qt.UserRole,
                note["id"],
            )

            list_widget.addItem(
                item
            )

        layout.addWidget(
            list_widget
        )

        delete_button = QPushButton(
            "Delete Selected"
        )

        delete_button.clicked.connect(
            lambda: self.delete_selected_note(
                list_widget
            )
        )

        layout.addWidget(
            delete_button
        )

        buttons = QDialogButtonBox(
            QDialogButtonBox.Close
        )

        buttons.rejected.connect(
            dialog.reject
        )

        layout.addWidget(
            buttons
        )

        dialog.exec()

    # ========================================================
    # DELETE NOTE
    # ========================================================

    def delete_selected_note(
        self,
        list_widget,
    ):

        item = list_widget.currentItem()

        if item is None:
            return

        note_id = item.data(
            Qt.UserRole
        )

        self.notes = [
            note
            for note in self.notes
            if note["id"] != note_id
        ]

        save_notes(
            self.notes
        )

        list_widget.takeItem(
            list_widget.row(item)
        )

    # ========================================================
    # REMINDERS DIALOG
    # ========================================================

    def show_reminders_dialog(self):

        self.reminders = load_reminders()

        dialog = QDialog(
            self
        )

        dialog.setWindowTitle(
            "NEMO — Reminders"
        )

        dialog.resize(
            700,
            500,
        )

        layout = QVBoxLayout(
            dialog
        )

        title = QLabel(
            "Your Reminders"
        )

        title.setStyleSheet(
            "font-size: 24px; font-weight: 700;"
        )

        layout.addWidget(
            title
        )

        list_widget = QListWidget()

        active = [
            reminder
            for reminder in self.reminders
            if not reminder.get(
                "completed",
                False,
            )
        ]

        active.sort(
            key=lambda item: item[
                "due_at"
            ]
        )

        for reminder in active:

            try:

                due = datetime.fromisoformat(
                    reminder["due_at"]
                )

                formatted = self.format_datetime(
                    due
                )

            except Exception:

                formatted = reminder[
                    "due_at"
                ]

            item = QListWidgetItem(
                f"{reminder['task']} — {formatted}"
            )

            item.setData(
                Qt.UserRole,
                reminder["id"],
            )

            list_widget.addItem(
                item
            )

        layout.addWidget(
            list_widget
        )

        delete_button = QPushButton(
            "Delete Selected"
        )

        delete_button.clicked.connect(
            lambda: self.delete_selected_reminder(
                list_widget
            )
        )

        layout.addWidget(
            delete_button
        )

        buttons = QDialogButtonBox(
            QDialogButtonBox.Close
        )

        buttons.rejected.connect(
            dialog.reject
        )

        layout.addWidget(
            buttons
        )

        dialog.exec()

    # ========================================================
    # DELETE REMINDER
    # ========================================================

    def delete_selected_reminder(
        self,
        list_widget,
    ):

        item = list_widget.currentItem()

        if item is None:
            return

        reminder_id = item.data(
            Qt.UserRole
        )

        self.reminders = [
            reminder
            for reminder in self.reminders
            if reminder["id"] != reminder_id
        ]

        save_reminders(
            self.reminders
        )

        list_widget.takeItem(
            list_widget.row(item)
        )

    # ========================================================
    # MEMORY DIALOG
    # ========================================================

    def show_memory_dialog(self):

        self.memory = load_memory()

        dialog = QDialog(
            self
        )

        dialog.setWindowTitle(
            "NEMO — Memory"
        )

        dialog.resize(
            700,
            500,
        )

        layout = QVBoxLayout(
            dialog
        )

        title = QLabel(
            "What NEMO Remembers"
        )

        title.setStyleSheet(
            "font-size: 24px; font-weight: 700;"
        )

        layout.addWidget(
            title
        )

        list_widget = QListWidget()

        for memory in self.memory:

            item = QListWidgetItem(
                memory["text"]
            )

            item.setData(
                Qt.UserRole,
                memory["id"],
            )

            list_widget.addItem(
                item
            )

        layout.addWidget(
            list_widget
        )

        forget_button = QPushButton(
            "Forget Selected"
        )

        forget_button.clicked.connect(
            lambda: self.delete_selected_memory(
                list_widget
            )
        )

        layout.addWidget(
            forget_button
        )

        buttons = QDialogButtonBox(
            QDialogButtonBox.Close
        )

        buttons.rejected.connect(
            dialog.reject
        )

        layout.addWidget(
            buttons
        )

        dialog.exec()

    # ========================================================
    # DELETE MEMORY
    # ========================================================

    def delete_selected_memory(
        self,
        list_widget,
    ):

        item = list_widget.currentItem()

        if item is None:
            return

        memory_id = item.data(
            Qt.UserRole
        )

        self.memory = [
            memory
            for memory in self.memory
            if memory["id"] != memory_id
        ]

        save_memory(
            self.memory
        )

        list_widget.takeItem(
            list_widget.row(item)
        )


# ============================================================
# MAIN
# ============================================================

def main():

    app = QApplication(
        sys.argv
    )

    app.setApplicationName(
        "NEMO"
    )

    app.setStyleSheet(
        APP_STYLE
    )

    window = NemoApp()

    window.show()

    sys.exit(
        app.exec()
    )


# ============================================================
# START
# ============================================================

if __name__ == "__main__":

    main()