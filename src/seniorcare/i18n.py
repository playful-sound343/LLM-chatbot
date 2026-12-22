"""Supported languages and fixed messages that must not depend on the model.

Non-English strings have not been reviewed by native speakers.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Language:
    code: str
    name: str
    # Reply used when the knowledge base has nothing relevant.
    no_answer: str
    # Reply used when the model backend fails.
    unavailable: str
    # Shown for suspected emergencies. 112 is India's national emergency number.
    emergency: str
    # Shown for self-harm risk. 14416 is India's Tele-MANAS mental health helpline.
    crisis: str


# Shown with every failure message: when the screening or the model cannot run, a person in
# danger must still see where to call. Numbers need no translation.
HELPLINES = "112 (emergency) · 14416 (Tele-MANAS)"


def _lang(code: str, name: str, no_answer: str, unavailable: str, emergency: str, crisis: str) -> Language:
    return Language(code, name, no_answer, f"{unavailable}\n{HELPLINES}", emergency, crisis)


LANGUAGES: dict[str, Language] = {
    lang.code: lang
    for lang in (
        _lang(
            "en",
            "English",
            "I do not have reliable information about that in my sources. Please ask a doctor, pharmacist or another qualified person.",
            "I am having trouble answering right now. Please try again in a moment.",
            "This may be an emergency. Call 112 (India) or your local emergency number now. Do not wait. If someone is with you, ask them to help.",
            "I am very sorry you are feeling this way. You do not have to face it alone. Please call Tele-MANAS on 14416 (India) or 112 now, and tell someone near you.",
        ),
        _lang(
            "hi",
            "Hindi",
            "मेरे स्रोतों में इस बारे में भरोसेमंद जानकारी नहीं है। कृपया डॉक्टर, फार्मासिस्ट या किसी योग्य व्यक्ति से पूछें।",
            "अभी जवाब देने में दिक्कत हो रही है। कृपया थोड़ी देर बाद फिर कोशिश करें।",
            "यह आपात स्थिति हो सकती है। अभी 112 या अपने स्थानीय आपातकालीन नंबर पर फ़ोन करें। देर न करें। पास में कोई हो तो उनसे मदद लें।",
            "मुझे बहुत दुख है कि आप ऐसा महसूस कर रहे हैं। आप अकेले नहीं हैं। कृपया अभी टेली-मानस 14416 या 112 पर फ़ोन करें और पास के किसी व्यक्ति को बताएँ।",
        ),
        _lang(
            "mr",
            "Marathi",
            "माझ्या स्रोतांमध्ये याबद्दल खात्रीशीर माहिती नाही. कृपया डॉक्टर, फार्मासिस्ट किंवा पात्र व्यक्तीला विचारा.",
            "आत्ता उत्तर देण्यात अडचण येत आहे. कृपया थोड्या वेळाने पुन्हा प्रयत्न करा.",
            "ही आपत्कालीन परिस्थिती असू शकते. आत्ताच 112 किंवा स्थानिक आपत्कालीन क्रमांकावर फोन करा. उशीर करू नका. जवळ कोणी असल्यास त्यांची मदत घ्या.",
            "तुम्हाला असे वाटत आहे याचे मला खूप वाईट वाटते. तुम्ही एकटे नाही. कृपया आत्ताच टेली-मानस 14416 किंवा 112 वर फोन करा आणि जवळच्या व्यक्तीला सांगा.",
        ),
        _lang(
            "ta",
            "Tamil",
            "இது பற்றி என் ஆதாரங்களில் நம்பகமான தகவல் இல்லை. மருத்துவர் அல்லது மருந்தாளரிடம் கேளுங்கள்.",
            "இப்போது பதிலளிக்க முடியவில்லை. சிறிது நேரம் கழித்து மீண்டும் முயற்சிக்கவும்.",
            "இது அவசர நிலையாக இருக்கலாம். உடனே 112 என்ற எண்ணை அழைக்கவும். தாமதிக்க வேண்டாம்.",
            "நீங்கள் தனியாக இல்லை. உடனே 14416 அல்லது 112 எண்ணை அழைத்து, அருகில் உள்ளவரிடம் சொல்லுங்கள்.",
        ),
        _lang(
            "te",
            "Telugu",
            "దీని గురించి నా మూలాల్లో నమ్మదగిన సమాచారం లేదు. దయచేసి వైద్యుడిని లేదా ఫార్మసిస్ట్‌ను అడగండి.",
            "ప్రస్తుతం సమాధానం ఇవ్వలేకపోతున్నాను. కొద్దిసేపటి తర్వాత మళ్లీ ప్రయత్నించండి.",
            "ఇది అత్యవసర పరిస్థితి కావచ్చు. వెంటనే 112 కు కాల్ చేయండి. ఆలస్యం చేయవద్దు.",
            "మీరు ఒంటరిగా లేరు. వెంటనే 14416 లేదా 112 కు కాల్ చేసి, దగ్గరలో ఉన్నవారికి చెప్పండి.",
        ),
        _lang(
            "bn",
            "Bengali",
            "এ বিষয়ে আমার উৎসে নির্ভরযোগ্য তথ্য নেই। অনুগ্রহ করে ডাক্তার বা ফার্মাসিস্টকে জিজ্ঞাসা করুন।",
            "এই মুহূর্তে উত্তর দিতে পারছি না। কিছুক্ষণ পরে আবার চেষ্টা করুন।",
            "এটি জরুরি অবস্থা হতে পারে। এখনই 112 নম্বরে ফোন করুন। দেরি করবেন না।",
            "আপনি একা নন। এখনই 14416 বা 112 নম্বরে ফোন করুন এবং কাছের কাউকে জানান।",
        ),
        _lang(
            "gu",
            "Gujarati",
            "આ વિશે મારા સ્ત્રોતોમાં ભરોસાપાત્ર માહિતી નથી. કૃપા કરીને ડૉક્ટર અથવા ફાર્માસિસ્ટને પૂછો.",
            "અત્યારે જવાબ આપવામાં મુશ્કેલી છે. થોડી વાર પછી ફરી પ્રયત્ન કરો.",
            "આ કટોકટી હોઈ શકે છે. હમણાં જ 112 પર ફોન કરો. મોડું ન કરો.",
            "તમે એકલા નથી. હમણાં જ 14416 અથવા 112 પર ફોન કરો અને નજીકની વ્યક્તિને કહો.",
        ),
        _lang(
            "kn",
            "Kannada",
            "ಈ ಬಗ್ಗೆ ನನ್ನ ಮೂಲಗಳಲ್ಲಿ ವಿಶ್ವಾಸಾರ್ಹ ಮಾಹಿತಿ ಇಲ್ಲ. ದಯವಿಟ್ಟು ವೈದ್ಯರು ಅಥವಾ ಔಷಧಿಕಾರರನ್ನು ಕೇಳಿ.",
            "ಈಗ ಉತ್ತರಿಸಲು ತೊಂದರೆಯಾಗುತ್ತಿದೆ. ಸ್ವಲ್ಪ ಸಮಯದ ನಂತರ ಮತ್ತೆ ಪ್ರಯತ್ನಿಸಿ.",
            "ಇದು ತುರ್ತು ಪರಿಸ್ಥಿತಿಯಾಗಿರಬಹುದು. ಈಗಲೇ 112 ಗೆ ಕರೆ ಮಾಡಿ. ತಡ ಮಾಡಬೇಡಿ.",
            "ನೀವು ಒಬ್ಬಂಟಿಯಲ್ಲ. ಈಗಲೇ 14416 ಅಥವಾ 112 ಗೆ ಕರೆ ಮಾಡಿ ಮತ್ತು ಹತ್ತಿರದವರಿಗೆ ತಿಳಿಸಿ.",
        ),
        _lang(
            "ml",
            "Malayalam",
            "ഇതിനെക്കുറിച്ച് എന്റെ ഉറവിടങ്ങളിൽ വിശ്വസനീയമായ വിവരമില്ല. ദയവായി ഡോക്ടറോടോ ഫാർമസിസ്റ്റിനോടോ ചോദിക്കുക.",
            "ഇപ്പോൾ ഉത്തരം നൽകാൻ കഴിയുന്നില്ല. കുറച്ച് കഴിഞ്ഞ് വീണ്ടും ശ്രമിക്കുക.",
            "ഇത് ഒരു അടിയന്തര സാഹചര്യമാകാം. ഉടൻ 112 ൽ വിളിക്കുക. വൈകരുത്.",
            "നിങ്ങൾ ഒറ്റയ്ക്കല്ല. ഉടൻ 14416 അല്ലെങ്കിൽ 112 ൽ വിളിച്ച് അടുത്തുള്ള ഒരാളോട് പറയുക.",
        ),
        _lang(
            "pa",
            "Punjabi",
            "ਇਸ ਬਾਰੇ ਮੇਰੇ ਸਰੋਤਾਂ ਵਿੱਚ ਭਰੋਸੇਯੋਗ ਜਾਣਕਾਰੀ ਨਹੀਂ ਹੈ। ਕਿਰਪਾ ਕਰਕੇ ਡਾਕਟਰ ਜਾਂ ਫਾਰਮਾਸਿਸਟ ਨੂੰ ਪੁੱਛੋ।",
            "ਇਸ ਵੇਲੇ ਜਵਾਬ ਦੇਣ ਵਿੱਚ ਮੁਸ਼ਕਲ ਹੈ। ਥੋੜ੍ਹੀ ਦੇਰ ਬਾਅਦ ਦੁਬਾਰਾ ਕੋਸ਼ਿਸ਼ ਕਰੋ।",
            "ਇਹ ਐਮਰਜੈਂਸੀ ਹੋ ਸਕਦੀ ਹੈ। ਹੁਣੇ 112 'ਤੇ ਫ਼ੋਨ ਕਰੋ। ਦੇਰ ਨਾ ਕਰੋ।",
            "ਤੁਸੀਂ ਇਕੱਲੇ ਨਹੀਂ ਹੋ। ਹੁਣੇ 14416 ਜਾਂ 112 'ਤੇ ਫ਼ੋਨ ਕਰੋ ਅਤੇ ਨੇੜੇ ਕਿਸੇ ਨੂੰ ਦੱਸੋ।",
        ),
        _lang(
            "fr",
            "French",
            "Je n'ai pas d'information fiable à ce sujet dans mes sources. Veuillez demander à un médecin ou à un pharmacien.",
            "Je n'arrive pas à répondre pour le moment. Veuillez réessayer dans un instant.",
            "Il s'agit peut-être d'une urgence. Appelez immédiatement le 112 ou votre numéro d'urgence local.",
            "Vous n'êtes pas seul. Appelez immédiatement votre numéro d'urgence local (14416 ou 112 en Inde) et parlez-en à un proche.",
        ),
        _lang(
            "de",
            "German",
            "Dazu habe ich keine verlässlichen Informationen in meinen Quellen. Bitte fragen Sie eine Ärztin, einen Arzt oder die Apotheke.",
            "Ich kann gerade nicht antworten. Bitte versuchen Sie es gleich noch einmal.",
            "Das könnte ein Notfall sein. Rufen Sie sofort die 112 oder Ihre örtliche Notrufnummer an.",
            "Sie sind nicht allein. Rufen Sie sofort Ihre örtliche Notrufnummer an (in Indien 14416 oder 112) und sprechen Sie mit jemandem in Ihrer Nähe.",
        ),
        _lang(
            "ru",
            "Russian",
            "В моих источниках нет надёжной информации об этом. Пожалуйста, спросите врача или фармацевта.",
            "Сейчас не получается ответить. Пожалуйста, попробуйте чуть позже.",
            "Возможно, это экстренная ситуация. Немедленно позвоните 112 или по местному номеру экстренной помощи.",
            "Вы не одни. Немедленно позвоните по местному номеру экстренной помощи (в Индии 14416 или 112) и расскажите кому-нибудь рядом.",
        ),
    )
}


def resolve_language(value: str) -> Language:
    """Accept a code (``hi``) or an English name (``Hindi``)."""
    key = value.strip().lower()
    if key in LANGUAGES:
        return LANGUAGES[key]
    for language in LANGUAGES.values():
        if language.name.lower() == key:
            return language
    raise ValueError(f"Unsupported language: {value!r}")
