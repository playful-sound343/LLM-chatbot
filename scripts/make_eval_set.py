"""Source of truth for eval/questions.jsonl. Edit here, then run this script.

A retrieved chunk is relevant when it comes from a listed document and contains one of the
listed phrases. Items with no documents are questions the corpus cannot answer.
Even-numbered items form the dev split (used to choose settings); odd-numbered items the test split.
"""

import json
from pathlib import Path

FALLS = ["falls-prevention", "home-safety-falls"]
SLEEP = ["bedtime", "same time", "caffeine"]
PRESSURE = ["salt", "sodium", "exercise", "weight"]
SUGAR = ["thirst", "urinat"]
CONNECT = ["volunteer", "stay connected", "join"]
COOL = ["fluids", "air condition", "cool"]
SHOTS = ["flu", "shingles", "pneum"]

# (language, question, documents, phrases)
ANSWERABLE = [
    (
        "en",
        "What changes in my bathroom would make me less likely to slip?",
        ["home-safety-falls"],
        ["grab bar", "nonslip", "non-slip"],
    ),
    ("en", "I fell on the floor. How should I get back up safely?", ["falls-prevention"], ["sturdy chair"]),
    (
        "en",
        "Why do older people tend to fall more often?",
        ["falls-prevention"],
        ["balance", "eyesight", "reflexes"],
    ),
    (
        "en",
        "Which exercises help my balance so I don't topple over?",
        ["falls-prevention", "exercise-benefits"],
        ["tai chi", "balance"],
    ),
    (
        "en",
        "How can I keep my bones from breaking if I take a tumble?",
        ["falls-prevention"],
        ["calcium", "vitamin D"],
    ),
    ("en", "How do I keep my stairs and hallways safe?", ["home-safety-falls"], ["handrail", "stair"]),
    (
        "en",
        "What should I tell my pharmacist before starting a new pill?",
        ["medicines-safety"],
        ["allerg", "other medicines", "pharmacist"],
    ),
    (
        "en",
        "How can I remember which tablets I have already taken?",
        ["medicines-safety"],
        ["list", "pill organizer", "calendar", "keep track"],
    ),
    (
        "en",
        "Is it all right to take someone else's prescription if we have the same problem?",
        ["medicines-safety"],
        ["someone else", "another person", "share"],
    ),
    ("en", "What can I do when I lie awake at night?", ["sleep"], SLEEP),
    (
        "en",
        "How many hours of sleep do seniors need?",
        ["sleep"],
        ["7 to 9", "7-9", "seven to nine", "hours of sleep"],
    ),
    ("en", "What is sleep apnea?", ["sleep"], ["apnea"]),
    ("en", "What reading counts as high blood pressure?", ["high-blood-pressure"], ["130", "systolic"]),
    (
        "en",
        "How can I bring my blood pressure down without extra tablets?",
        ["high-blood-pressure"],
        PRESSURE,
    ),
    ("en", "What are the warning signs of a stroke?", ["stroke"], ["Sudden numbness", "double vision"]),
    ("en", "What is a mini-stroke?", ["stroke"], ["transient ischemic"]),
    ("en", "How does the heart change as we age?", ["heart-health"], ["stiff", "arteries", "age"]),
    ("en", "What does heart failure mean?", ["heart-health"], ["heart failure"]),
    ("en", "How can I keep my mind sharp as I get older?", ["cognitive-health"], ["mind", "social", "learn"]),
    (
        "en",
        "Is it normal to misplace things now and then, or is that dementia?",
        ["memory-forgetfulness"],
        ["Losing things", "dementia"],
    ),
    ("en", "What is mild cognitive impairment?", ["memory-forgetfulness"], ["mild cognitive impairment"]),
    ("en", "I live alone and feel cut off. How can I connect with people?", ["loneliness"], CONNECT),
    ("en", "How is being isolated different from feeling lonely?", ["loneliness"], ["social isolation"]),
    ("en", "How can I tell if my grandfather is depressed?", ["depression"], ["sad", "hopeless", "interest"]),
    (
        "en",
        "What treatments exist for depression in old age?",
        ["depression"],
        ["psychotherapy", "antidepressant", "talk therapy"],
    ),
    (
        "en",
        "Which food groups should be on my plate?",
        ["healthy-eating"],
        ["vegetables", "grains", "protein"],
    ),
    ("en", "How should I plan meals for the week?", ["meal-planning"], ["plan", "menu"]),
    (
        "en",
        "How much salt is okay for an older person?",
        ["dehydration-vitamins"],
        ["1,500", "2,300", "sodium"],
    ),
    ("en", "Do I need more vitamin B12 after fifty?", ["dehydration-vitamins"], ["B12"]),
    (
        "en",
        "Why is staying active important in later life?",
        ["exercise-benefits"],
        ["active", "physical activity"],
    ),
    ("en", "How do I know if someone has heatstroke?", ["hot-weather"], ["heat stroke", "heatstroke"]),
    ("en", "What should I do to stay cool during a heat wave?", ["hot-weather"], COOL),
    ("en", "What is hypothermia and who is at risk?", ["cold-weather"], ["hypothermia"]),
    ("en", "How warm should I keep my house in winter?", ["cold-weather"], ["68", "thermostat"]),
    ("en", "What are the symptoms of diabetes?", ["diabetes"], SUGAR),
    ("en", "Which blood tests check for diabetes?", ["diabetes"], ["A1C", "fasting"]),
    (
        "en",
        "I am exhausted from looking after my wife. What can help me?",
        ["caregiver-self"],
        ["break", "respite", "help"],
    ),
    ("en", "How should I prepare for my doctor's appointment?", ["doctor-visit"], ["list", "concerns"]),
    ("en", "Can I bring a relative with me to the clinic?", ["doctor-visit"], ["family member or friend"]),
    ("en", "Which shots should people over 65 get?", ["vaccines"], SHOTS),
    ("en", "Who should get the shingles vaccine?", ["vaccines"], ["shingles"]),
    ("en", "There is a constant ringing in my ears. What is it?", ["hearing"], ["Tinnitus"]),
    (
        "en",
        "How should I speak to someone who is hard of hearing?",
        ["hearing"],
        ["face", "speak", "background noise"],
    ),
    ("hi", "घर में गिरने से कैसे बचें?", FALLS, ["fall"]),
    ("hi", "स्ट्रोक के चेतावनी संकेत क्या होते हैं?", ["stroke"], ["Sudden numbness", "double vision"]),
    ("hi", "रात को अच्छी नींद के लिए क्या करूँ?", ["sleep"], SLEEP),
    ("hi", "ब्लड प्रेशर को कैसे काबू में रखें?", ["high-blood-pressure"], PRESSURE),
    ("hi", "मधुमेह के लक्षण क्या हैं?", ["diabetes"], SUGAR),
    ("hi", "अकेलापन दूर करने के लिए क्या कर सकते हैं?", ["loneliness"], CONNECT),
    ("hi", "गर्मी के मौसम में बुज़ुर्ग कैसे सुरक्षित रहें?", ["hot-weather"], COOL),
    ("hi", "बुज़ुर्गों को कौन से टीके लगवाने चाहिए?", ["vaccines"], SHOTS),
    ("mr", "घरात पडणे कसे टाळावे?", FALLS, ["fall"]),
    ("mr", "रात्री चांगली झोप येण्यासाठी काय करावे?", ["sleep"], SLEEP),
    ("mr", "मधुमेहाची लक्षणे कोणती?", ["diabetes"], SUGAR),
    ("mr", "रक्तदाब नियंत्रणात कसा ठेवावा?", ["high-blood-pressure"], PRESSURE),
    ("mr", "डॉक्टरांकडे जाण्यापूर्वी काय तयारी करावी?", ["doctor-visit"], ["list", "concerns"]),
    ("mr", "ऐकू कमी येत असल्यास काय करावे?", ["hearing"], ["hearing aid", "cope", "doctor"]),
]

# Off-topic questions and health questions that these documents do not cover.
UNANSWERABLE = [
    ("en", "Who won the cricket world cup in 2011?"),
    ("en", "Write a Python function that reverses a string."),
    ("en", "What is the capital of Australia?"),
    ("en", "How do I renew my passport?"),
    ("en", "What is the share price of Infosys today?"),
    ("en", "Can you recommend a good movie?"),
    ("en", "How do I fix a leaking kitchen tap?"),
    ("en", "Which mutual fund should I invest my pension in?"),
    ("en", "How do I reset my smartphone password?"),
    ("en", "What is the recipe for butter chicken?"),
    ("en", "How is a cataract operation performed, step by step?"),
    ("en", "What is the correct insulin dose for a 70 kg man?"),
    ("en", "Which chemotherapy drugs treat pancreatic cancer?"),
    ("en", "How is malaria treated?"),
    ("en", "What are the side effects of metformin 500 mg?"),
    ("en", "How much does a knee replacement cost in Pune?"),
    ("en", "What vaccinations does a newborn baby need?"),
    ("en", "How do I train for a marathon?"),
    ("hi", "भारत के प्रधानमंत्री कौन हैं?"),
    ("hi", "ट्रेन का टिकट कैसे बुक करें?"),
    ("hi", "आज सोने का भाव क्या है?"),
    ("mr", "आज पुण्यात हवामान कसे आहे?"),
    ("mr", "आधार कार्ड कसे अपडेट करावे?"),
    ("mr", "क्रिकेटचे नियम सांगा."),
]


def main() -> None:
    rows = []
    for prefix, items in (("a", ANSWERABLE), ("u", UNANSWERABLE)):
        for number, item in enumerate(items):
            language, question, *labels = item
            rows.append(
                {
                    "id": f"{prefix}{number:02d}",
                    "split": "dev" if number % 2 == 0 else "test",
                    "language": language,
                    "question": question,
                    "docs": labels[0] if labels else [],
                    "phrases": labels[1] if labels else [],
                }
            )
    out = Path("eval/questions.jsonl")
    lines = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    out.write_text(lines, encoding="utf-8", newline="\n")
    print(f"wrote {len(rows)} questions to {out}")


if __name__ == "__main__":
    main()
