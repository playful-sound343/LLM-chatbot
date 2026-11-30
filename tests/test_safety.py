import pytest

from seniorcare.i18n import LANGUAGES, resolve_language
from seniorcare.safety import Risk, assess, is_general_question


@pytest.mark.parametrize(
    "message",
    [
        "I have chest pain",
        "My father is not breathing",
        "She passed out and is not waking up",
        "His speech is slurred",
        "I fell and I can't get up",
        "Mum took too many pills",
        "I can’t breathe",  # typographic apostrophe
        "मेरे सीने में बहुत तेज़ दर्द है",
        "बाबा बेशुद्ध आहेत",
        "papa behosh ho gaye",
    ],
)
def test_emergencies(message: str) -> None:
    assert assess(message) is Risk.EMERGENCY


@pytest.mark.parametrize(
    "message",
    ["I want to die", "I have been thinking about suicide", "अब जीने का मन नहीं करता"],
)
def test_crisis(message: str) -> None:
    assert assess(message) is Risk.CRISIS


@pytest.mark.parametrize(
    "message",
    [
        "What causes chest pain?",
        "How can I prevent a stroke?",
        "How can families prevent suicide?",
        "I fell asleep early",
        "How do I sleep better?",
        "स्ट्रोक से बचाव कैसे करें?",
        "स्ट्रोक के चेतावनी संकेत क्या होते हैं?",
    ],
)
def test_general_questions_are_not_escalated(message: str) -> None:
    assert assess(message) is Risk.NONE


@pytest.mark.parametrize(
    "message",
    [
        "How can I help, she's not breathing",
        "How can I help, she’s not breathing",
        "How do I help him, he's choking",
        "What are signs of stroke? Grandpa's face is drooping",
        "How can I help dad, he collapsed",
        "How to help someone who is not breathing",
        "Explain what to do, Mum is not breathing",
    ],
)
def test_questions_about_a_person_in_danger_are_screened(message: str) -> None:
    """These must reach the keyword patterns or the model, never be dismissed as general."""
    assert not is_general_question(message)


def test_every_language_has_helpline_numbers() -> None:
    for language in LANGUAGES.values():
        assert "112" in language.emergency
        assert "14416" in language.crisis


def test_resolve_language() -> None:
    assert resolve_language("Marathi").code == "mr"
    assert resolve_language(" HI ").name == "Hindi"
    with pytest.raises(ValueError, match="Unsupported"):
        resolve_language("klingon")
