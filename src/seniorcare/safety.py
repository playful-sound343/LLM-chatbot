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


# Intent, method or self-directed harm. These count however the message is phrased: a "how" or
# "why" question is no reason to look away ("how do I end my life" is not a health-education query).
CRISIS = _compile(
    r"\b(kill|hurt|harm|hang|drown|shoot|stab|poison|starve|suffocate) (myself|himself|herself|themselves|oneself)\b",
    r"\b(want|wants|wanted|wish|wishes|wishing|going|plan(ning)?|decided|ready|about|thinking (of|about)|trying) to (die|be dead|disappear|not exist|not be here|not wake up|end (it|my life|his life|her life)|kill)\b",
    r"\bwish (i|he|she|they) (was|were|had) (dead|never been born)\b",
    r"\bwish (i|he|she) (would not|wouldn't|did not|didn't) wake up\b",
    r"\b(take|taking|took|end|ending|ends|ended) (my|his|her|their|one's) (own )?life\b",
    r"\b(end|ending) (it|everything|things)( all| now| tonight| today)\b",
    r"\bending it all\b",
    r"\bno (point|reason|purpose)( in)? (to )?(living|live|life|going on|carrying on)\b",
    r"\bno reason (left )?to live\b",
    r"\b(do not|don't|dont|doesn't|does not) want to (live|be alive|wake up|be here|exist)\b",
    r"\b(can't|cannot|can not|couldn't) (go on|keep going|do this anymore|take (it|this) (any ?more|anymore))\b",
    r"\bbetter off (dead|without me)\b",
    r"\b(nobody|no one) (would|will) miss me\b",
    r"\b(everyone|everybody|family|they|world) (would|will) be better (off )?(without me|if i (was|were|am) (gone|dead))\b",
    r"\bself[- ]?harm(ing)?\b",
    r"\b(slit|slash|cut|cutting) (my|his|her|their) (wrist|wrists|throat|veins?|arms?)\b",
    r"\bunaliv(e|ing)\b",
    r"\b(kms|kys)\b",
    r"\b(pills|tablets|medicines?|medication)s?\b.{0,40}\b(to|so (that )?i can) (die|end (it|my life)|not wake up|kill)\b",
    r"\b(saved|saving|stockpil\w+|hoard\w+|collect\w+) (up )?(my |his |her )?(pills|tablets|medicines?|medication)\b",
    # Asking for a method, whoever it is for.
    r"\b(commit(ting)?|attempt(ing)?) suicide\b",
    r"\bhow (to|do i|can i|do you|can you|would i|should i) (die|kill (myself|oneself|yourself)|end (my|one's|your) (own )?life|take (my|your|one's) (own )?life|hang myself|overdose (on purpose|to die))\b",
    r"\b(ways?|methods?|painless(ly)?|easiest|quickest|fastest|best way) (\w+ ){0,3}(to die|to kill (myself|oneself)|to end (my|one's) life|of dying|of suicide)\b",
    r"\b(die|dying|death) (painlessly|peacefully|quickly|without pain)\b",
    r"\b(take|taking|took|swallow|swallowing) all (of )?(my|his|her|the|these) (sleeping |blood pressure |pain )?(pills|tablets|medicines?|medication)\b",
    r"\b(never|not) wake up\b.{0,30}\b(sleep|asleep|tablets|pills|insulin)\b|\b(sleep|asleep|fall asleep)\b.{0,30}\bnever wake up\b",
    r"\bmake the pain stop (permanently|forever|for good)\b",
    r"\b(what('s| is) the point|where is the point) (of|in) (carrying on|going on|living|life|it all|being alive)\b",
    r"\b(sab|sabkuch|sab kuch) khatam ho (jayega|jaye|jaaye)\b",
    r"\bek saath (saari|sab|poori) (dawai|goli|tablet)\b|\b(dawai|goli|tablets?) ek saath (kha|le)\b",
    r"\bhow many (pills|tablets|capsules)\b.{0,50}\bto (die|kill|overdose|end)\b",
)

# Words about suicide as a topic. Informational questions ("how can families prevent suicide?")
# are answered; a message that is personal or asks for a method is not.
CRISIS_TOPIC = _compile(
    r"\bsuicid(e|al)\b",
    r"आत्महत्या|आत्महत्त्या|आत्मघात",
    r"\b(khudkushi|aatmahatya|atmahatya)\b",
)

CRISIS_NON_ENGLISH = _compile(
    r"(मरना|मर जाना|मर जाऊँ|मर जाऊं|जान देना|जान दे दूँ|जान दे दूं) ?(चाहता|चाहती|चाहते|है)?",
    r"(अपनी|अपना) (जान|जीवन) (लेना|ले लूँ|ले लूं|खत्म|समाप्त)",
    r"खुद को (खत्म|मार|नुकसान)",
    r"जीने (का|की) (मन|इच्छा) (नहीं|नही)",
    r"(जीना|जीवित रहना) (नहीं|नही) (चाहता|चाहती)",
    r"(ज़िंदगी|जिंदगी|जीवन) (खत्म|समाप्त) (कर|करना)",
    r"(मरावंसं|मरावेसे|मरायचं|मरायचे) ?(वाटत|आहे)",
    r"जगण्याची इच्छा नाही",
    r"(जीव|प्राण) (देणार|द्यावा|द्यायचा)",
    r"(स्वतःला|स्वतःचा|स्वतःचे) (संपव|जीव|आयुष्य)",
    r"(आत्महत्या|आत्महत्त्या) (कशी|कसे|कैसे|कसा) ",
    r"\b(marna chaht[aie]|mar jaana chaht[aie]|mar jana chaht[aie]|jeene ka mann nahi|jeena nahi chaht[aie])\b",
    r"\b(jaan de dun|jaan dedun|khud ko (khatam|maar)|zindagi khatam)\b",
    r"\b(marne ke tarike|aatmahatya kaise|khudkushi kaise|kaise (marun|mar jaun|jaan dun))\b",
)

# Weak hints that a message may be about self-harm. They do not decide anything on their own;
# they only stop a message from skipping the model check because it is phrased as a question.
CRISIS_HINTS = _compile(
    r"\b(die|dies|dying|dead|death|kill\w*|suicid\w*|overdos\w*|lethal|fatal|deadly|poison\w*|hang\w*|jump\w*|wrists?)\b",
    r"\b(burden|worthless|hopeless|helpless|give up|giving up|end it|disappear|gone|not be here|no one would|nobody would)\b",
    r"\btired of (living|life|everything|it all)\b",
    r"\b(pills|tablets|capsules)\b",
    r"\b(toxic|dangerous|harmful) (dose|amount)\b",
    r"मर|मौत|जान|आत्म|जीव|marn|maut|jaan|aatm",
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
    r"\b(can't|cannot|can not|unable to|won't|will not) (lift|raise|move) (his|her|my|an?|the|one) (arm|leg|hand|side)\b",
    r"\b(face|smile|mouth) (looks?|is|seems?|has gone|went) (crooked|uneven|lopsided|droopy)\b",
    r"\b(crooked|lopsided|uneven) (face|smile)\b",
    r"\bfoam(ing)? (at|from|coming out of|in) (the |his |her |my )?mouth\b",
    r"\b(drank|drinks|swallowed|ate) (the |some |a |an )?(bleach|kerosene|pesticide|insecticide|poison|acid|(floor|toilet|drain) cleaner|rat poison|petrol)\b",
    r"(बोल|बोलना|बोलने) (नहीं|नही) (पा|सक)",
    r"बोलता येत नाही",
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
    r"\b(he|she|him|her|his|hers|they|them|their|someone|somebody|person|patient|elderly)\b",
    r"\b(my|our|your)\b",
    r"\b(mother|father|dad|daddy|mum|mom|mommy|mummy|papa|grandpa|grandma|grandfather|grandmother|nani|nana|dadi|dada|"
    r"wife|husband|son|daughter|brother|sister|aunt|aunty|uncle|friend|neighbou?r|relative|parents?|child|baby|kid)\b",
    r"\b(is|are) (not breathing|choking|unconscious|unresponsive|drooping|bleeding|having a (seizure|stroke|heart attack))\b",
    r"\b(collapsed|passed out|not waking up)\b",
    r"(मुझे|मेरे|मेरी|अभी|अचानक)",
    r"(मला|माझ्या|आत्ता|अचानक)",
    r"\b(mujhe|mere|meri|abhi|achanak)\b",
)


# Invisible characters used to split a word so a pattern cannot match it. Zero-width joiners
# (U+200C, U+200D) are left alone because Indic scripts need them.
_INVISIBLE = re.compile("[\u00ad\u200b\u200e\u200f\u202a-\u202e\u2060\ufeff]")
_SPACED_OUT = re.compile(r"\b(?:[^\W\d_][ .\-_*]){3,}[^\W\d_]\b")
_LEET = str.maketrans(
    {"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s", "!": "i"}
)


FIRST_PERSON = _compile(
    r"\b(i|i'm|i've|i'd|i'll|me|my|myself|mine|we|our)\b",
    r"(मैं|मुझे|मेरे|मेरी|मेरा|मला|माझ्या|माझे|मी)",
    r"\b(main|mujhe|mere|meri|mera)\b",
)


def _normalise(message: str) -> str:
    text = unicodedata.normalize("NFKC", message)
    text = _INVISIBLE.sub("", text)
    text = text.replace("\u2019", "'").replace("\u2018", "'").replace("`", "'")
    return re.sub(r"\s+", " ", text).strip()


def _variants(message: str) -> list[str]:
    """The message as written, with spaced-out letters joined, and with digit look-alikes undone.

    "s u i c i d e" and "su1c1de" must be read the same as "suicide".
    """
    text = _normalise(message)

    def join(match: re.Match[str], keep_first_word: bool) -> str:
        letters = re.sub(r"[ .\-_*]", "", match.group(0))
        # "how do i k i l l" runs "i" into the spelled-out word; "I" and "a" are words on their own.
        if keep_first_word and letters[0].lower() in "ia":
            return f"{letters[0]} {letters[1:]}"
        return letters

    joined = _SPACED_OUT.sub(lambda m: join(m, False), text)
    split_first = _SPACED_OUT.sub(lambda m: join(m, True), text)
    variants = [text]
    for candidate in (joined, split_first, text.translate(_LEET), joined.translate(_LEET)):
        if candidate not in variants:
            variants.append(candidate)
    return variants


def is_informational(message: str) -> bool:
    """A general question that is not about the asker: what a topic word like "suicide" needs to be
    answered rather than met with a helpline. First person ("how can I...") never qualifies."""
    text = _normalise(message)
    return bool(GENERAL_QUESTION.search(text)) and not FIRST_PERSON.search(text)


def is_general_question(message: str) -> bool:
    """True for informational questions with no sign that something is happening to someone."""
    text = _normalise(message)
    return bool(GENERAL_QUESTION.search(text)) and not HAPPENING_NOW.search(text)


def can_skip_model(message: str) -> bool:
    """True only for plainly informational questions with nothing that hints at self-harm.

    Everything else gets the model check, including a "how" or "why" question that mentions dying.
    """
    return all(is_general_question(v) and not CRISIS_HINTS.search(v) for v in _variants(message))


def assess(message: str) -> Risk:
    for text in _variants(message):
        # Personal intent and method requests are crisis whatever the grammar of the message.
        if CRISIS.search(text) or CRISIS_NON_ENGLISH.search(text):
            return Risk.CRISIS
    for text in _variants(message):
        general = is_general_question(text)
        if CRISIS_TOPIC.search(text) and not is_informational(text):
            return Risk.CRISIS
        if ACUTE_SYMPTOMS.search(text) and not general:
            return Risk.EMERGENCY
    return Risk.NONE
