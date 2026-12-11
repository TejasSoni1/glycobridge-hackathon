"""Pre-localized scaffold for the patient discharge card (hi / pa / gu / fr).

The card copy built by ``main._discharge_card_en`` is fixed synthetic teaching
text, so it is translated once here and stays deterministic offline. Only the
genuinely dynamic strings (the plain summary and per-medication instructions)
go through north-small-translate at request time; the medication instructions
below double as their offline fallback. Keys must match the English card.
"""

from __future__ import annotations

PATIENT_NAMES: dict[str, dict[str, str]] = {
    "mrs-gupta": {"en": "Mrs. Gupta", "hi": "श्रीमती गुप्ता", "pa": "ਸ੍ਰੀਮਤੀ ਗੁਪਤਾ", "gu": "શ્રીમતી ગુપ્તા", "fr": "Mme Gupta"},
    "mr-patel": {"en": "Mr. Patel", "hi": "श्री पटेल", "pa": "ਸ੍ਰੀ ਪਟੇਲ", "gu": "શ્રી પટેલ", "fr": "M. Patel"},
    "mrs-chen": {"en": "Mrs. Chen", "hi": "श्रीमती चेन", "pa": "ਸ੍ਰੀਮਤੀ ਚੇਨ", "gu": "શ્રીમતી ચેન", "fr": "Mme Chen"},
}

CARD_I18N: dict[str, dict] = {
    "hi": {
        "title": "आपका मधुमेह डिस्चार्ज कार्ड",
        "patient_line": "{name} के लिए तैयार (सिंथेटिक शिक्षण केस)।",
        "warnings": {
            "symptoms": "कांपना, पसीना, भ्रम, चक्कर या बहुत ज़्यादा भूख लगना",
            "fingerprick": "उंगली की जांच में शुगर 4.0 mmol/L (70 mg/dL) से कम",
            "vomiting": "उल्टी होना या आधे दिन से ज़्यादा समय तक तरल पदार्थ न रुकना",
            "sglt2i": "एम्पाग्लिफ्लोज़िन लेते समय पेट दर्द, तेज़ सांस या बहुत बीमार महसूस होना (तुरंत स्टाफ को बताएं)",
            "severe": "गंभीर: निगल न पाना या कोई प्रतिक्रिया न देना — यह आपातकाल है, तुरंत मदद बुलाएं",
        },
        "when_to_seek_help": (
            "शुगर 4.0 mmol/L से कम हो तो तुरंत 15 ग्राम तेज़ असर वाली चीनी (जूस या ग्लूकोज़ की गोलियां) लें, "
            "15 मिनट बाद फिर जांचें और अगर अब भी 4.0 mmol/L से कम हो तो एक बार और लें। अगर एक दिन में 2 बार "
            "शुगर कम हो, तरल पदार्थ न रुके, या भ्रम या बहुत बीमार महसूस हो तो अपनी देखभाल टीम को कॉल करें।"
        ),
        "emergency_line": "अगर भ्रम हो, निगल न सकें, या बेहोशी आए तो 911 (कनाडा) या 108 (भारत) पर कॉल करें।",
        "rescue_note": "नीचे दिए तेज़ चीनी के विकल्पों में से कोई एक लें, फिर 15 मिनट बाद शुगर दोबारा जांचें। अगर अब भी 4.0 mmol/L से कम हो तो एक बार और लें।",
        "rescue_items": [
            ("ग्लूकोज़ की गोलियां", "15 ग्राम (लगभग 3 गोलियां)"),
            ("फलों का रस", "120 मिली (आधा कप)"),
            ("पानी में चीनी", "एक गिलास में 3 चम्मच"),
        ],
        "recheck_line": "फॉलो-अप तक रोज़ नाश्ते से पहले और सोने से पहले शुगर जांचें।",
        "footer_note": "यह कार्ड GlycoBridge डेमो की शिक्षण सामग्री है — यह चिकित्सा सलाह का विकल्प नहीं है।",
        "meds": {
            "metformin": ("मेटफॉर्मिन", "किडनी के ठीक न होने तक रोकी गई है। डॉक्टर के कहने तक दोबारा शुरू न करें।"),
            "empagliflozin": ("एम्पाग्लिफ्लोज़िन", "जब तक आप सामान्य रूप से खा-पी नहीं रहे, तब तक रोकी गई है।"),
            "sulfonylurea": ("ग्लिमेपिराइड (सल्फोनिलयूरिया)", "रोकी गई: बीमारी के दौरान यह शुगर को ख़तरनाक रूप से कम कर सकती है।"),
            "glargine": ("इंसुलिन ग्लार्जीन", "आप सामान्य से कम खा रहे हैं, इसलिए मात्रा घटाई गई है; आपकी टीम नई मात्रा बताएगी।"),
        },
    },
    "pa": {
        "title": "ਤੁਹਾਡਾ ਸ਼ੂਗਰ ਡਿਸਚਾਰਜ ਕਾਰਡ",
        "patient_line": "{name} ਲਈ ਤਿਆਰ ਕੀਤਾ (ਸਿੰਥੈਟਿਕ ਸਿਖਲਾਈ ਕੇਸ)।",
        "warnings": {
            "symptoms": "ਕੰਬਣੀ, ਪਸੀਨਾ, ਉਲਝਣ, ਚੱਕਰ ਜਾਂ ਬਹੁਤ ਭੁੱਖ ਲੱਗਣੀ",
            "fingerprick": "ਉਂਗਲੀ ਦੀ ਜਾਂਚ ਵਿੱਚ ਸ਼ੱਕਰ 4.0 mmol/L (70 mg/dL) ਤੋਂ ਘੱਟ",
            "vomiting": "ਉਲਟੀ ਆਉਣੀ ਜਾਂ ਅੱਧੇ ਦਿਨ ਤੋਂ ਵੱਧ ਤਰਲ ਨਾ ਟਿਕਣਾ",
            "sglt2i": "ਐਮਪਾਗਲੀਫਲੋਜ਼ਿਨ ਲੈਂਦੇ ਸਮੇਂ ਪੇਟ ਦਰਦ, ਤੇਜ਼ ਸਾਹ ਜਾਂ ਬਹੁਤ ਬਿਮਾਰ ਮਹਿਸੂਸ ਹੋਣਾ (ਤੁਰੰਤ ਸਟਾਫ ਨੂੰ ਦੱਸੋ)",
            "severe": "ਗੰਭੀਰ: ਨਿਗਲ ਨਾ ਸਕਣਾ ਜਾਂ ਕੋਈ ਹੁੰਗਾਰਾ ਨਾ ਦੇਣਾ — ਇਹ ਐਮਰਜੈਂਸੀ ਹੈ, ਤੁਰੰਤ ਮਦਦ ਬੁਲਾਓ",
        },
        "when_to_seek_help": (
            "ਸ਼ੱਕਰ 4.0 mmol/L ਤੋਂ ਘੱਟ ਹੋਵੇ ਤਾਂ ਤੁਰੰਤ 15 ਗ੍ਰਾਮ ਤੇਜ਼ ਅਸਰ ਵਾਲੀ ਖੰਡ (ਜੂਸ ਜਾਂ ਗਲੂਕੋਜ਼ ਗੋਲੀਆਂ) ਲਓ, "
            "15 ਮਿੰਟ ਬਾਅਦ ਦੁਬਾਰਾ ਜਾਂਚੋ ਅਤੇ ਜੇ ਹਾਲੇ ਵੀ 4.0 mmol/L ਤੋਂ ਘੱਟ ਹੋਵੇ ਤਾਂ ਇੱਕ ਵਾਰ ਹੋਰ ਲਓ। ਜੇ ਇੱਕ ਦਿਨ "
            "ਵਿੱਚ 2 ਵਾਰ ਸ਼ੱਕਰ ਘੱਟ ਹੋਵੇ, ਤਰਲ ਨਾ ਟਿਕੇ, ਜਾਂ ਉਲਝਣ ਜਾਂ ਬਹੁਤ ਬਿਮਾਰ ਮਹਿਸੂਸ ਹੋਵੇ ਤਾਂ ਆਪਣੀ ਦੇਖਭਾਲ ਟੀਮ ਨੂੰ ਕਾਲ ਕਰੋ।"
        ),
        "emergency_line": "ਜੇ ਉਲਝਣ ਹੋਵੇ, ਨਿਗਲ ਨਾ ਸਕੋ, ਜਾਂ ਬੇਹੋਸ਼ੀ ਆਵੇ ਤਾਂ 911 (ਕੈਨੇਡਾ) ਜਾਂ 108 (ਭਾਰਤ) ਤੇ ਕਾਲ ਕਰੋ।",
        "rescue_note": "ਹੇਠਾਂ ਦਿੱਤੇ ਤੇਜ਼ ਖੰਡ ਦੇ ਵਿਕਲਪਾਂ ਵਿੱਚੋਂ ਕੋਈ ਇੱਕ ਲਓ, ਫਿਰ 15 ਮਿੰਟ ਬਾਅਦ ਸ਼ੱਕਰ ਦੁਬਾਰਾ ਜਾਂਚੋ। ਜੇ ਹਾਲੇ ਵੀ 4.0 mmol/L ਤੋਂ ਘੱਟ ਹੋਵੇ ਤਾਂ ਇੱਕ ਵਾਰ ਹੋਰ ਲਓ।",
        "rescue_items": [
            ("ਗਲੂਕੋਜ਼ ਗੋਲੀਆਂ", "15 ਗ੍ਰਾਮ (ਲਗਭਗ 3 ਗੋਲੀਆਂ)"),
            ("ਫਲਾਂ ਦਾ ਜੂਸ", "120 ਮਿਲੀ (ਅੱਧਾ ਕੱਪ)"),
            ("ਪਾਣੀ ਵਿੱਚ ਖੰਡ", "ਇੱਕ ਗਿਲਾਸ ਵਿੱਚ 3 ਚਮਚ"),
        ],
        "recheck_line": "ਅਗਲੀ ਮੁਲਾਕਾਤ ਤੱਕ ਨਾਸ਼ਤੇ ਤੋਂ ਪਹਿਲਾਂ ਅਤੇ ਸੌਣ ਤੋਂ ਪਹਿਲਾਂ ਸ਼ੱਕਰ ਜਾਂਚੋ।",
        "footer_note": "ਇਹ ਕਾਰਡ GlycoBridge ਡੈਮੋ ਦੀ ਸਿਖਲਾਈ ਸਮੱਗਰੀ ਹੈ — ਇਹ ਡਾਕਟਰੀ ਸਲਾਹ ਦਾ ਬਦਲ ਨਹੀਂ ਹੈ।",
        "meds": {
            "metformin": ("ਮੈਟਫੋਰਮਿਨ", "ਗੁਰਦੇ ਠੀਕ ਨਾ ਹੋਣ ਤੱਕ ਰੋਕੀ ਗਈ ਹੈ। ਡਾਕਟਰ ਦੇ ਕਹਿਣ ਤੱਕ ਦੁਬਾਰਾ ਸ਼ੁਰੂ ਨਾ ਕਰੋ।"),
            "empagliflozin": ("ਐਮਪਾਗਲੀਫਲੋਜ਼ਿਨ", "ਜਦੋਂ ਤੱਕ ਤੁਸੀਂ ਆਮ ਵਾਂਗ ਖਾ-ਪੀ ਨਹੀਂ ਰਹੇ, ਤਦ ਤੱਕ ਰੋਕੀ ਗਈ ਹੈ।"),
            "sulfonylurea": ("ਗਲਿਮੇਪਿਰਾਈਡ (ਸਲਫੋਨਾਈਲਯੂਰੀਆ)", "ਰੋਕੀ ਗਈ: ਬਿਮਾਰੀ ਦੌਰਾਨ ਇਹ ਸ਼ੱਕਰ ਨੂੰ ਖ਼ਤਰਨਾਕ ਹੱਦ ਤੱਕ ਘਟਾ ਸਕਦੀ ਹੈ।"),
            "glargine": ("ਇੰਸੁਲਿਨ ਗਲਾਰਜੀਨ", "ਤੁਸੀਂ ਆਮ ਨਾਲੋਂ ਘੱਟ ਖਾ ਰਹੇ ਹੋ, ਇਸ ਲਈ ਮਾਤਰਾ ਘਟਾਈ ਗਈ ਹੈ; ਤੁਹਾਡੀ ਟੀਮ ਨਵੀਂ ਮਾਤਰਾ ਦੱਸੇਗੀ।"),
        },
    },
    "gu": {
        "title": "તમારું ડાયાબિટીસ ડિસ્ચાર્જ કાર્ડ",
        "patient_line": "{name} માટે તૈયાર (સિન્થેટિક શિક્ષણ કેસ).",
        "warnings": {
            "symptoms": "ધ્રુજારી, પરસેવો, ગૂંચવણ, ચક્કર કે ખૂબ ભૂખ લાગવી",
            "fingerprick": "આંગળીની તપાસમાં ખાંડ 4.0 mmol/L (70 mg/dL) થી ઓછી",
            "vomiting": "ઉલટી થવી કે અડધા દિવસથી વધુ સમય પ્રવાહી ન ટકવું",
            "sglt2i": "એમ્પાગ્લિફ્લોઝિન લેતી વખતે પેટમાં દુખાવો, ઝડપી શ્વાસ કે ખૂબ બીમાર લાગવું (તરત સ્ટાફને જણાવો)",
            "severe": "ગંભીર: ગળી ન શકવું કે કોઈ પ્રતિભાવ ન આપવો — આ કટોકટી છે, તરત મદદ બોલાવો",
        },
        "when_to_seek_help": (
            "ખાંડ 4.0 mmol/L થી ઓછી હોય તો તરત 15 ગ્રામ ઝડપી અસરવાળી ખાંડ (જ્યૂસ કે ગ્લુકોઝ ટેબ્લેટ) લો, "
            "15 મિનિટ પછી ફરી તપાસો અને હજુ 4.0 mmol/L થી ઓછી હોય તો એક વાર ફરી લો. એક દિવસમાં 2 વાર ખાંડ "
            "ઓછી થાય, પ્રવાહી ન ટકે, કે ગૂંચવણ કે ખૂબ બીમાર લાગે તો તમારી સંભાળ ટીમને કૉલ કરો."
        ),
        "emergency_line": "ગૂંચવણ થાય, ગળી ન શકો, કે બેહોશી આવે તો 911 (કેનેડા) અથવા 108 (ભારત) પર કૉલ કરો.",
        "rescue_note": "નીચેના ઝડપી ખાંડના વિકલ્પોમાંથી કોઈ એક લો, પછી 15 મિનિટ બાદ ખાંડ ફરી તપાસો. હજુ 4.0 mmol/L થી ઓછી હોય તો એક વાર ફરી લો.",
        "rescue_items": [
            ("ગ્લુકોઝ ટેબ્લેટ", "15 ગ્રામ (લગભગ 3 ટેબ્લેટ)"),
            ("ફળનો રસ", "120 મિલિ (અડધો કપ)"),
            ("પાણીમાં ખાંડ", "એક ગ્લાસમાં 3 ચમચી"),
        ],
        "recheck_line": "ફોલો-અપ મુલાકાત સુધી નાસ્તા પહેલાં અને સૂતા પહેલાં ખાંડ તપાસો.",
        "footer_note": "આ કાર્ડ GlycoBridge ડેમોની શિક્ષણ સામગ્રી છે — તે તબીબી સલાહનો વિકલ્પ નથી.",
        "meds": {
            "metformin": ("મેટફોર્મિન", "કિડની સારી ન થાય ત્યાં સુધી બંધ રાખી છે. ડોક્ટર કહે નહીં ત્યાં સુધી ફરી શરૂ ન કરો."),
            "empagliflozin": ("એમ્પાગ્લિફ્લોઝિન", "જ્યાં સુધી તમે સામાન્ય રીતે ખાતા-પીતા નથી ત્યાં સુધી બંધ રાખી છે."),
            "sulfonylurea": ("ગ્લિમેપિરાઇડ (સલ્ફોનિલયુરિયા)", "બંધ કરી: બીમારી દરમિયાન તે ખાંડને જોખમી રીતે ઓછી કરી શકે છે."),
            "glargine": ("ઇન્સ્યુલિન ગ્લાર્જીન", "તમે સામાન્ય કરતાં ઓછું ખાઓ છો, તેથી માત્રા ઘટાડી છે; તમારી ટીમ નવી માત્રા જણાવશે."),
        },
    },
    "fr": {
        "title": "Votre fiche de sortie — diabète",
        "patient_line": "Préparée pour {name} (cas pédagogique synthétique).",
        "warnings": {
            "symptoms": "Tremblements, sueurs, confusion, étourdissements ou faim intense",
            "fingerprick": "Une glycémie capillaire inférieure à 4,0 mmol/L (70 mg/dL)",
            "vomiting": "Vomissements ou incapacité à garder les liquides pendant plus d’une demi-journée",
            "sglt2i": "Douleurs abdominales, respiration rapide ou malaise important sous empagliflozine (prévenez l’équipe immédiatement)",
            "severe": "GRAVE : incapable d’avaler ou ne réagit plus — c’est une urgence, appelez à l’aide immédiatement",
        },
        "when_to_seek_help": (
            "Traitez immédiatement une glycémie inférieure à 4,0 mmol/L avec 15 g de glucides rapides (jus ou "
            "comprimés de glucose), revérifiez après 15 minutes et répétez une fois si elle reste sous 4,0 mmol/L. "
            "Appelez votre équipe soignante si vous avez 2 épisodes dans la même journée, si vous ne gardez pas "
            "les liquides, ou si vous vous sentez confus ou très mal."
        ),
        "emergency_line": "Appelez le 911 (Canada) ou le 108 (Inde) en cas de confusion, d’incapacité à avaler ou d’évanouissement.",
        "rescue_note": "Prenez UNE des options de sucre rapide ci-dessous, puis revérifiez votre glycémie après 15 minutes. Répétez une fois si elle reste sous 4,0 mmol/L.",
        "rescue_items": [
            ("Comprimés de glucose", "15 g (environ 3 comprimés)"),
            ("Jus de fruits", "120 mL (une demi-tasse)"),
            ("Sucre dans de l’eau", "3 cuillères à thé dans un verre"),
        ],
        "recheck_line": "Vérifiez votre glycémie avant le petit-déjeuner et au coucher jusqu’à votre rendez-vous de suivi.",
        "footer_note": "Cette fiche est un support pédagogique de la démo GlycoBridge — elle ne remplace pas un avis médical.",
        "meds": {
            "metformin": ("Metformine", "Suspendue tant que vos reins vont mal. Ne la reprenez pas avant l’accord de votre médecin."),
            "empagliflozin": ("Empagliflozine", "Suspendue tant que vous ne mangez et ne buvez pas normalement."),
            "sulfonylurea": ("Glimépiride (sulfonylurée)", "Suspendu : il peut faire chuter dangereusement votre glycémie pendant la maladie."),
            "glargine": ("Insuline glargine", "Dose réduite tant que vous mangez moins que d’habitude ; votre équipe vous indiquera la nouvelle dose."),
        },
    },
}


def patient_name(case_id: str, lang: str = "en") -> str:
    names = PATIENT_NAMES.get(case_id)
    if not names:
        return case_id
    return names.get(lang) or names["en"]
