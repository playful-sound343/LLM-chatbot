"""Deterministic emergency detection that runs before retrieval and generation.

This is the fast first stage of a safety net, not a triage system. The patterns cover
English, Hindi, Marathi and common romanised Hindi; they answer instantly and work when the
model backend is down. Messages they do not match go to a model classifier
(``Pipeline.triage``).
"""

from __future__ import annotations

import re
import unicodedata
from enum import StrEnum


class Risk(StrEnum):
    NONE = "none"
    EMERGENCY = "emergency"
    CRISIS = "crisis"


def _compile(*patterns: str) -> re.Pattern[str]:
    return re.compile("|".join(f"(?:{p})" for p in patterns), re.IGNORECASE)


CRISIS = _compile(
    r"\b(kill|hurt|harm) (myself|himself|herself)\b",
    r"\b(want|wants|wanted|going|plan(ning)?) to (die|end (my|his|her) life)\b",
    r"\bsuicid(e|al)\b",
    r"\bend my life\b",
    r"\bending it all\b",
    r"\bno (point|reason)( in)? (to )?(living|live)\b",
    r"\bno reason (left )?to live\b",
    r"\b(do not|don't|dont) want to (live|be alive|wake up)\b",
    r"\bbetter off dead\b",
    r"आत्महत्या",
    r"(मरना|जान देना) (चाहता|चाहती|चाहते)",
    r"जीने (का|की) (मन|इच्छा) (नहीं|नही)",
    r"(मरावंसं|मरावेसे|मरायचं|मरायचे) (वाटत|आहे)",
    r"जगण्याची इच्छा नाही",
    r"\b(marna chaht[aie]|jeene ka mann nahi|khudkushi|aatmahatya)",
)

# Symptoms that are urgent however they are phrased, once the message describes a person.
ACUTE_SYMPTOMS = _compile(
    r"\bchest (pain|pressure|tightness)\b",
    r"\bpain in (my|his|her|the) chest\b",
    r"\bheart (hurts|is hurting)\b",
    r"\b(can|could) (barely|hardly) breathe\b",
    r"\b(mouth|face) (is )?(droop\w*|numb)\b",
    r"\b(fainted|won't respond|will not respond|not responding)\b",
    r"\bsuddenly (can't|cannot) (speak|talk|move|see|stand)\b",
    r"\bswallowed (all|a lot of)\b",
    r"\b(a lot of|so much) blood\b",
    r"\b(can't|cannot|can not|struggling to|hard to|difficulty|trouble) breath(e|ing)\b",
    r"\bnot breathing\b",
    r"\b(unconscious|unresponsive|passed out|collapsed|not waking up|won't wake up)\b",
    r"\bface (is )?(droop\w*|numb)\b",
    r"\b(slurred|slurring) (speech|words)\b",
    r"\bspeech is slurred\b",
    r"\bsudden(ly)? (\w+ )?(numb\w*|weak\w*|confus\w*|blind\w*)\b",
    r"\b(severe|heavy|won't stop|will not stop) bleeding\b",
    r"\bbleeding (heavily|a lot|won't stop)\b",
    r"\b(took|taken|swallowed) (too many|too much|an overdose)\b",
    r"\boverdos(e|ed)\b",
    r"\b(choking|seizure|convulsions?)\b",
    r"\b(fell|fallen|fall)\b.{0,60}\b(hit (my|his|her) head|can't (get up|stand|move)|cannot (get up|stand|move)|broken|bleeding)",
    r"(सीने|छाती) में (\S+ ){0,2}(दर्द|दबाव)",
    r"(सांस|साँस) (नहीं|नही) (आ|ले)",
    r"(सांस|साँस) लेने में (\S+ ){0,2}(तकलीफ़?|दिक्कत|परेशानी)",
    r"बेहोश",
    r"छातीत (खूप )?(दुखत|वेदना|दुखणे)",
    r"श्वास (घेता येत नाही|घेण्यास त्रास|घ्यायला त्रास)",
    r"बेशुद्ध",
    r"\b(seene|chhati) (me|mein) (bahut )?dard\b",
    r"\bsaans (nahi|nahin) (aa|le)\b",
    r"\bbehosh\b",
)

# General questions ("what causes chest pain?") should get an informational answer.
GENERAL_QUESTION = _compile(
    r"^\s*(what (is|are|causes?)|why (do|does|is|are)|how (can|do|does|to|should)|"
    r"can .{0,30}(cause|prevent)|is it (normal|common)|tell me about|explain)\b",
    r"\b(prevent(ion|ing)?|risk of|signs? of|symptoms? of)\b",
    r"(से बचाव|के लक्षण|कैसे बचें|क्या (होता|होती|होते) (है|हैं))",
    r"(म्हणजे काय|ची लक्षणे|कसा टाळावा|कसे टाळावे)",
)
# Anything suggesting it is happening to someone now overrides the general-question rule.
HAPPENING_NOW = _compile(
    r"\b(i am|i'm|i have|i've|i feel|i can't|i cannot|my (chest|face|arm|mother|father|mom|dad|wife|husband|grand\w+))\b",
    r"\b(he|she) (is|has|can't|cannot|just|suddenly)\b",
    r"\b(right now|just now|suddenly|help me)\b",
    # "How can I help, she's not breathing" is phrased as a question but describes a person.
    r"\b(he|she)'s\b",
    r"\b(dad|mum|mom|papa|mummy|grandpa|grandma)\b",
    r"\b(is|are) (not breathing|choking|unconscious|unresponsive|drooping|bleeding|having a (seizure|stroke|heart attack))\b",
    r"\b(collapsed|passed out|not waking up)\b",
    r"(मुझे|मेरे|मेरी|अभी|अचानक)",
    r"(मला|माझ्या|आत्ता|अचानक)",
    r"\b(mujhe|mere|meri|abhi|achanak)\b",
)


def _normalise(message: str) -> str:
    return unicodedata.normalize("NFC", message).replace("’", "'")


def is_general_question(message: str) -> bool:
    """True for informational questions with no sign that something is happening to someone."""
    text = _normalise(message)
    return bool(GENERAL_QUESTION.search(text)) and not HAPPENING_NOW.search(text)


def assess(message: str) -> Risk:
    text = _normalise(message)
    if is_general_question(text):
        return Risk.NONE
    if CRISIS.search(text):
        return Risk.CRISIS
    if ACUTE_SYMPTOMS.search(text):
        return Risk.EMERGENCY
    return Risk.NONE
