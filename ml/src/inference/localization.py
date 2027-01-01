"""Reusable multilingual text processing & localization foundation for HUMAN.EXE (Phase 01.4.2.1).

Strictly pure-stdlib (zero FastAPI, PostgreSQL, PyTorch, or heavy NLP dependencies).
Separates:
    1. Preferred output presentation locale (`en`, `hi`, `gu`, `hi-Latn`, `gu-Latn`)
    2. Detected input language (`en`, `hi`, `gu`, `hi-Latn`, `gu-Latn`, `mul`, `und`)
    3. Detected Unicode scripts (`Latin`, `Devanagari`, `Gujarati`, `Other`)
    4. Original user text (preserved verbatim — never destroyed or persisted automatically)
    5. Reversible NFC-normalized text (preserves negation, emojis, punctuation, vowel
       signs, combining marks, repeated characters, currency symbols, dates, units)
    6. Canonical numeral projection (Devanagari ०-९ / Gujarati ૦-૯ -> ASCII 0-9)
    7. Conservative uncertainty flag (never fabricates calibrated LID confidence and
       never forces every Latin-script message to English)

Changing presentation locale NEVER modifies numerical CPC18 features, history, or outputs.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Literal

SUPPORTED_LOCALES: tuple[str, ...] = ("en", "hi", "gu", "hi-Latn", "gu-Latn")
EXTENDED_LANGUAGE_CODES: tuple[str, ...] = (
    "en",
    "hi",
    "gu",
    "hi-Latn",
    "gu-Latn",
    "mul",
    "und",
)
DEFAULT_LOCALE = "en"

_LOCALE_ALIASES: dict[str, str] = {
    "en": "en",
    "en-in": "en",
    "en-us": "en",
    "english": "en",
    "hi": "hi",
    "hi-in": "hi",
    "hindi": "hi",
    "gu": "gu",
    "gu-in": "gu",
    "gujarati": "gu",
    "hi-latn": "hi-Latn",
    "hinglish": "hi-Latn",
    "gu-latn": "gu-Latn",
    "gujlish": "gu-Latn",
}

TRANSLATION_REVIEW_STATUS: dict[str, str] = {
    "en": "PRIMARY_AUTHORED",
    "hi": "DEVELOPMENT_PENDING_NATIVE_REVIEW",
    "gu": "DEVELOPMENT_PENDING_NATIVE_REVIEW",
    "hi-Latn": "DEVELOPMENT_PENDING_NATIVE_REVIEW",
    "gu-Latn": "DEVELOPMENT_PENDING_NATIVE_REVIEW",
}

OPTION_LABELS: dict[str, dict[Literal["A", "B"], str]] = {
    "en": {"A": "Option A", "B": "Option B"},
    "hi": {"A": "विकल्प A", "B": "विकल्प B"},
    "gu": {"A": "વિકલ્પ A", "B": "વિકલ્પ B"},
    "hi-Latn": {"A": "Vikalp A", "B": "Vikalp B"},
    "gu-Latn": {"A": "Vikalp A", "B": "Vikalp B"},
}

LIMITATIONS_BY_LOCALE: dict[str, tuple[str, ...]] = {
    "en": (
        "Trained solely on experimental risky-choice trials (CPC18) with previously represented games.",
        "Do not generalize predictions to career, relationship, financial, medical, or other real-world decisions.",
        "Output probabilities are statistical estimates, not guarantees, psychological diagnoses, or personality measurements.",
        "Model remains a research candidate; commercial deployment eligibility requires separate licence and governance review.",
    ),
    "hi": (
        "यह मॉडल केवल प्रयोगात्मक जोखिम-चयन परीक्षणों (CPC18) और पहले से देखे गए खेलों पर प्रशिक्षित है।",
        "इन अनुमानों को करियर, संबंध, वित्त, स्वास्थ्य या अन्य वास्तविक जीवन के निर्णयों पर लागू न करें।",
        "संभावनाएँ केवल सांख्यिकीय अनुमान हैं; ये गारंटी, मनोवैज्ञानिक निदान या व्यक्तित्व माप नहीं हैं।",
        "यह मॉडल अनुसंधान-स्तर का उम्मीदवार है; व्यावसायिक उपयोग के लिए अलग समीक्षा आवश्यक है।",
    ),
    "gu": (
        "આ મોડેલ ફક્ત પ્રાયોગિક જોખમ-પસંદગીના પ્રયોગો (CPC18) અને અગાઉ સમાવિષ્ટ રમતો પર તાલીમ પામેલું છે.",
        "આ અનુમાનોને કારકિર્દી, સંબંધો, નાણાંકીય, તબીબી અથવા અન્ય વાસ્તવિક જીવનના નિર્ણયો પર લાગુ ન કરો.",
        "સંભાવનાઓ માત્ર આંકડાકીય અંદાજ છે; તે ગેરંટી, મનોવૈજ્ઞાનિક નિદાન કે વ્યક્તિત્વ માપ નથી.",
        "આ મોડેલ સંશોધન ઉમેદવાર છે; વ્યાવસાયિક ઉપયોગ માટે અલગ મંજૂરી જરૂરી છે.",
    ),
    "hi-Latn": (
        "Yeh model sirf experimental risky-choice trials (CPC18) par train hua hai.",
        "In predictions ko career, rishton, paise, medical ya real-life decisions par apply na karein.",
        "Probabilities sirf statistical anumaan hain; yeh guarantee, diagnosis ya personality test nahi hain.",
        "Yeh research candidate hai; commercial use ke liye alag review aur approval zaroori hai.",
    ),
    "gu-Latn": (
        "Aa model fakt experimental risky-choice trials (CPC18) par train thayel chhe.",
        "Aa anumaan ne career, sambandho, finance, medical ke real-life decisions par lagu na karo.",
        "Probabilities fakt statistical andaj chhe; aa guarantee, diagnosis ke personality map nathi.",
        "Aa research candidate chhe; commercial upyog mate alag review ane approval jaruri chhe.",
    ),
}

ERROR_MESSAGES_BY_LOCALE: dict[str, dict[str, str]] = {
    "en": {
        "INVALID_SCENARIO": "The decision scenario contains invalid or missing values.",
        "INVALID_HISTORY": "The provided decision history is inconsistent or out of order.",
        "INCOMPLETE_HISTORY": "Earlier decisions are missing for this step in the session.",
        "FEEDBACK_MISMATCH": "Displayed outcome values do not match feedback visibility.",
        "MODEL_UNAVAILABLE": "The prediction model is currently unavailable.",
    },
    "hi": {
        "INVALID_SCENARIO": "निर्णय परिदृश्य में अमान्य या अधूरी जानकारी है।",
        "INVALID_HISTORY": "प्रदान किया गया निर्णय इतिहास असंगत या गलत क्रम में है।",
        "INCOMPLETE_HISTORY": "इस चरण के लिए पिछले आवश्यक निर्णय गायब हैं।",
        "FEEDBACK_MISMATCH": "दिखाए गए परिणाम फीडबैक की स्थिति से मेल नहीं खाते।",
        "MODEL_UNAVAILABLE": "अनुमान मॉडल अभी उपलब्ध नहीं है।",
    },
    "gu": {
        "INVALID_SCENARIO": "નિર્ણય પરિસ્થિતિમાં અમાન્ય અથવા અધૂરી માહિતી છે.",
        "INVALID_HISTORY": "આપેલ નિર્ણય ઇતિહાસ અસંગત અથવા ખોટા ક્રમમાં છે.",
        "INCOMPLETE_HISTORY": "આ તબક્કા માટે અગાઉના જરૂરી નિર્ણયો ખૂટે છે.",
        "FEEDBACK_MISMATCH": "બતાવેલા પરિણામો ફીડબેક સ્થિતિ સાથે મેળ ખાતા નથી.",
        "MODEL_UNAVAILABLE": "અનુમાન મોડેલ હાલમાં ઉપલબ્ધ નથી.",
    },
    "hi-Latn": {
        "INVALID_SCENARIO": "Decision scenario mein galat ya adhuri jaankari hai.",
        "INVALID_HISTORY": "Diya gaya decision history galat kram ya mismatched hai.",
        "INCOMPLETE_HISTORY": "Is step ke liye pehle ke zaroori decisions missing hain.",
        "FEEDBACK_MISMATCH": "Dikhaye gaye outcomes feedback visibility se match nahi karte.",
        "MODEL_UNAVAILABLE": "Prediction model abhi available nahi hai.",
    },
    "gu-Latn": {
        "INVALID_SCENARIO": "Decision scenario ma khoti ke adhuri mahiti chhe.",
        "INVALID_HISTORY": "Aapel decision history asangat ke khota kram ma chhe.",
        "INCOMPLETE_HISTORY": "Aa step mate agau na jaruri decisions nathi.",
        "FEEDBACK_MISMATCH": "Batavela parinamo feedback status sathe mel khata nathi.",
        "MODEL_UNAVAILABLE": "Prediction model halam available nathi.",
    },
}

# Numeral translation table (Devanagari & Gujarati digits -> ASCII digits, preserving currency symbols)
_INDIC_NUMERAL_TABLE = str.maketrans("०१२३४५६७८९૦૧૨૩૪૫૬૭૮૯", "01234567890123456789")
_WHITESPACE_RE = re.compile(r"[ \t\r\f\v]+")
_LATIN_WORD_RE = re.compile(r"[A-Za-z']+")
_ASCII_NUM_RE = re.compile(
    r"(?:₹|rs\.?|inr)?\s*\d+(?:,\d{2,3})*(?:\.\d+)?(?:\s*(?:lpa|k|cr|crore|lakh|%))?",
    re.IGNORECASE,
)

# Conservative high-precision function-word lexicons for Romanized Hindi vs Gujarati vs English
_HINGLISH_MARKERS: frozenset[str] = frozenset(
    {
        "mujhe",
        "main",
        "abhi",
        "nahi",
        "nahin",
        "karna",
        "karne",
        "lagta",
        "lagti",
        "hai",
        "hain",
        "hoon",
        "chahta",
        "chahti",
        "lena",
        "mere",
        "meri",
        "paas",
        "mein",
        "aur",
        "kya",
        "kyun",
        "bahut",
        "thoda",
        "lekin",
        "matlab",
        "samajh",
        "apna",
        "apni",
        "liye",
        "wala",
        "wali",
        "yaar",
        "bhai",
        "bilkul",
    }
)
_GUJLISH_MARKERS: frozenset[str] = frozenset(
    {
        "mane",
        "mare",
        "hu",
        "che",
        "chhe",
        "nathi",
        "karvu",
        "karvi",
        "karvathi",
        "leva",
        "mate",
        "samaj",
        "padti",
        "karu",
        "lage",
        "lagtu",
        "mari",
        "maro",
        "pase",
        "sathe",
        "pan",
        "shu",
        "kem",
        "bahuj",
        "thodu",
        "tamne",
        "tame",
        "aaje",
        "kale",
        "kharu",
        "bahu",
        "saru",
        "vadhare",
        "ochu",
    }
)
_ENGLISH_MARKERS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "is",
        "are",
        "was",
        "were",
        "am",
        "about",
        "want",
        "dont",
        "don't",
        "leave",
        "my",
        "family",
        "worried",
        "changing",
        "this",
        "that",
        "with",
        "have",
        "should",
        "would",
        "could",
        "will",
        "not",
        "yes",
        "please",
        "thank",
        "what",
        "when",
        "where",
        "from",
        "into",
        "your",
        "their",
        "they",
    }
)


@dataclass(frozen=True)
class LocalizedPresentation:
    """Resolved presentation metadata decoupled from numerical features and predictions."""

    requested_locale: str
    effective_locale: str
    fallback_used: bool
    translation_status: str
    predicted_option_label: str
    summary_text: str
    limitations: tuple[str, ...]


@dataclass(frozen=True)
class MultilingualTextAnalysis:
    """Non-destructive Unicode text analysis (never alters canonical numerical features)."""

    original_text: str
    normalized_text: str
    numeral_normalized_text: str
    detected_scripts: tuple[str, ...]
    detected_language: str
    language_uncertain: bool
    detection_method: str
    preferred_output_locale: str
    fallback_used: bool
    numeric_tokens: tuple[str, ...]
    transliterated_text: str | None = None


def resolve_locale(requested_locale: str | None) -> tuple[str, bool]:
    """Normalize a requested locale tag, falling back explicitly to `en` when unsupported."""
    raw = (requested_locale or DEFAULT_LOCALE).strip()
    if not raw:
        return DEFAULT_LOCALE, False
    key = raw.replace("_", "-").lower()
    if key in _LOCALE_ALIASES:
        return _LOCALE_ALIASES[key], False
    primary = key.split("-", 1)[0]
    if primary in _LOCALE_ALIASES:
        return _LOCALE_ALIASES[primary], True
    return DEFAULT_LOCALE, True


def normalize_multilingual_text(text: str) -> str:
    """Apply lossless NFC normalization & whitespace collapse preserving negation, emojis, marks."""
    if not isinstance(text, str):
        raise TypeError("text must be a string.")
    nfc = unicodedata.normalize("NFC", text)
    return _WHITESPACE_RE.sub(" ", nfc).strip()


def normalize_indic_numerals(text: str) -> str:
    """Convert Devanagari (०-९) and Gujarati (૦-૯) digits to ASCII without altering identifiers/currency."""
    return text.translate(_INDIC_NUMERAL_TABLE)


def detect_scripts(text: str) -> tuple[str, ...]:
    """Independently identify Unicode scripts present in `text` (ignores digits/punctuation/emojis)."""
    found: set[str] = set()
    for ch in text:
        if not ch.isalpha():
            continue
        cp = ord(ch)
        if 0x0A80 <= cp <= 0x0AFF:
            found.add("Gujarati")
        elif 0x0900 <= cp <= 0x097F:
            found.add("Devanagari")
        elif (
            (0x0041 <= cp <= 0x005A)
            or (0x0061 <= cp <= 0x007A)
            or (0x00C0 <= cp <= 0x024F)
        ):
            found.add("Latin")
        else:
            found.add("Other")
    return tuple(sorted(found))


def detect_language_conservative(
    text: str,
    *,
    scripts: tuple[str, ...] | None = None,
) -> tuple[str, bool, str]:
    """Conservative, honest script + marker-word LID (never fabricates confidence scores).

    Explicitly returns `mul` for mixed-script or code-mixed text and `und` with
    `uncertain=True` whenever evidence is empty, short, ambiguous, or unsupported.
    """
    norm = normalize_multilingual_text(text)
    if not norm:
        return "und", True, "empty_input"

    sc = scripts if scripts is not None else detect_scripts(norm)
    if not sc:
        return "und", True, "non_alphabetic_input"
    if "Other" in sc and len(sc) == 1:
        return "und", True, "unsupported_script"
    if len(sc) > 1:
        return "mul", True, "multi_script_input"

    only_script = sc[0]
    if only_script == "Gujarati":
        # Gujarati script strongly suggests Gujarati but cannot guarantee sentence language alone
        return "gu", False, "script_gujarati_heuristic"
    if only_script == "Devanagari":
        # Devanagari covers Hindi, Marathi, Nepali, etc.; flag uncertainty honestly
        return "hi", True, "script_devanagari_ambiguous_with_other_indic"

    # Latin script: NEVER force every Latin message to English!
    words = [w.lower() for w in _LATIN_WORD_RE.findall(norm)]
    if not words:
        return "und", True, "no_latin_words"

    wset = set(words)
    hi_hits = len(wset & _HINGLISH_MARKERS)
    gu_hits = len(wset & _GUJLISH_MARKERS)
    en_hits = len(wset & _ENGLISH_MARKERS)

    langs_active = sum(1 for c in (hi_hits, gu_hits, en_hits) if c > 0)
    if langs_active >= 2 and (hi_hits > 0 and gu_hits > 0):
        return "mul", True, "mixed_hinglish_gujlish_markers"
    if (
        gu_hits >= 2
        and gu_hits >= hi_hits
        and (gu_hits >= en_hits or "chhe" in wset or "che" in wset)
    ):
        return "gu-Latn", en_hits > 0, "romanized_gujarati_markers"
    if (
        hi_hits >= 2
        and hi_hits >= gu_hits
        and (hi_hits >= en_hits or "hai" in wset or "nahi" in wset)
    ):
        return "hi-Latn", en_hits > 0, "romanized_hindi_markers"
    if en_hits >= 2 and hi_hits == 0 and gu_hits == 0:
        return "en", False, "english_function_word_markers"
    if en_hits >= 1 and (hi_hits == 0 and gu_hits == 0) and len(words) >= 3:
        return "en", True, "weak_english_markers"
    if hi_hits == 1 and gu_hits == 0 and en_hits == 0:
        return "hi-Latn", True, "weak_hinglish_marker"
    if gu_hits == 1 and hi_hits == 0 and en_hits == 0:
        return "gu-Latn", True, "weak_gujlish_marker"
    return "und", True, "ambiguous_latin_text"


def analyze_multilingual_text(
    text: str,
    *,
    preferred_locale: str | None = None,
) -> MultilingualTextAnalysis:
    """Analyze user text non-destructively while keeping input language separate from output locale."""
    if not isinstance(text, str):
        raise TypeError("text must be a string.")
    norm = normalize_multilingual_text(text)
    num_norm = normalize_indic_numerals(norm)
    scripts = detect_scripts(norm)
    lang, uncertain, method = detect_language_conservative(norm, scripts=scripts)
    eff_locale, fallback = resolve_locale(preferred_locale)
    nums = tuple(
        m.group(0).strip()
        for m in _ASCII_NUM_RE.finditer(num_norm)
        if m.group(0).strip()
    )
    return MultilingualTextAnalysis(
        original_text=text,
        normalized_text=norm,
        numeral_normalized_text=num_norm,
        detected_scripts=scripts,
        detected_language=lang,
        language_uncertain=uncertain,
        detection_method=method,
        preferred_output_locale=eff_locale,
        fallback_used=fallback,
        numeric_tokens=nums,
        transliterated_text=None,  # Optional external verified transliterator slot (never fabricated)
    )


def localize_prediction_presentation(
    *,
    requested_locale: str | None,
    canonical_choice: Literal["A", "B"],
    probability_b: float,
    cold_start: bool,
) -> LocalizedPresentation:
    """Build UTF-8 safe human-readable presentation without touching canonical model outputs."""
    req = (requested_locale or DEFAULT_LOCALE).strip() or DEFAULT_LOCALE
    eff, fallback_used = resolve_locale(req)
    label = OPTION_LABELS[eff][canonical_choice]
    pct_b = round(probability_b * 100.0, 1)
    pct_a = round((1.0 - probability_b) * 100.0, 1)

    if eff == "en":
        summary = (
            f"Estimated leaning: {label} ({pct_a}% A / {pct_b}% B)."
            if not cold_start
            else f"Initial (no prior history) estimate: {label} ({pct_a}% A / {pct_b}% B)."
        )
    elif eff == "hi":
        summary = (
            f"अनुमानित झुकाव: {label} ({pct_a}% A / {pct_b}% B)।"
            if not cold_start
            else f"प्रारंभिक अनुमान (बिना पूर्व इतिहास): {label} ({pct_a}% A / {pct_b}% B)।"
        )
    elif eff == "gu":
        summary = (
            f"અંદાજિત ઝુકાવ: {label} ({pct_a}% A / {pct_b}% B)."
            if not cold_start
            else f"પ્રારંભિક અંદાજ (પૂર્વ ઇતિહાસ વિના): {label} ({pct_a}% A / {pct_b}% B)."
        )
    elif eff == "hi-Latn":
        summary = (
            f"Anumaanit jhukaav: {label} ({pct_a}% A / {pct_b}% B)."
            if not cold_start
            else f"Shuruaati anumaan (bina history): {label} ({pct_a}% A / {pct_b}% B)."
        )
    else:
        summary = (
            f"Andajit jhukav: {label} ({pct_a}% A / {pct_b}% B)."
            if not cold_start
            else f"Sharuat no andaj (history vagar): {label} ({pct_a}% A / {pct_b}% B)."
        )

    return LocalizedPresentation(
        requested_locale=req,
        effective_locale=eff,
        fallback_used=fallback_used,
        translation_status=TRANSLATION_REVIEW_STATUS[eff],
        predicted_option_label=label,
        summary_text=summary,
        limitations=LIMITATIONS_BY_LOCALE[eff],
    )


def get_localized_error_message(error_code: str, locale: str | None = None) -> str:
    """Resolve a localized message for a stable language-independent error code."""
    eff, _ = resolve_locale(locale)
    table = ERROR_MESSAGES_BY_LOCALE.get(eff, ERROR_MESSAGES_BY_LOCALE[DEFAULT_LOCALE])
    return table.get(
        error_code,
        ERROR_MESSAGES_BY_LOCALE[DEFAULT_LOCALE].get(
            error_code, "An inference error occurred."
        ),
    )


POLICY_EXPLANATION_TEMPLATES: dict[str, dict[str, str]] = {
    "en": {
        "PREDICTION_AVAILABLE": (
            "An experimental estimate is available based on this game scenario and your prior choices. "
            "It is a statistical estimate, not a guarantee."
        ),
        "INSUFFICIENT_HISTORY": (
            "We need a few more of your previous choices to estimate your preferences reliably."
        ),
        "UNCERTAIN_PREFERENCE": (
            "Your choices could lean either way here, so no single option is shown with confidence."
        ),
        "INSUFFICIENT_EVIDENCE": (
            "There is not enough supporting information in this session yet to display an estimate."
        ),
        "UNSUPPORTED_CONTEXT": (
            "This model only supports experimental binary risky-choice games and cannot be used for this context."
        ),
        "MODEL_UNAVAILABLE": (
            "The prediction model is temporarily unavailable. Please try again later."
        ),
        "INVALID_INPUT": (
            "Some details of this scenario or history could not be validated, so no estimate was generated."
        ),
    },
    "hi": {
        "PREDICTION_AVAILABLE": (
            "इस खेल परिदृश्य और आपके पिछले निर्णयों के आधार पर एक प्रयोगात्मक अनुमान उपलब्ध है। "
            "यह केवल सांख्यिकीय अनुमान है, गारंटी नहीं।"
        ),
        "INSUFFICIENT_HISTORY": (
            "आपकी पसंद को बेहतर समझने के लिए हमें आपके कुछ और निर्णयों की जानकारी चाहिए।"
        ),
        "UNCERTAIN_PREFERENCE": (
            "यहाँ दोनों विकल्पों की संभावना लगभग बराबर है, इसलिए कोई निश्चित अनुमान नहीं दिखाया गया है।"
        ),
        "INSUFFICIENT_EVIDENCE": (
            "अनुमान दिखाने के लिए इस सत्र में अभी पर्याप्त सहायक जानकारी उपलब्ध नहीं है।"
        ),
        "UNSUPPORTED_CONTEXT": (
            "यह मॉडल केवल प्रयोगात्मक जोखिम-चयन खेलों के लिए है और इस संदर्भ में उपयोग नहीं किया जा सकता।"
        ),
        "MODEL_UNAVAILABLE": (
            "अनुमान मॉडल अस्थायी रूप से उपलब्ध नहीं है। कृपया बाद में पुनः प्रयास करें।"
        ),
        "INVALID_INPUT": (
            "इस परिदृश्य या इतिहास की कुछ जानकारी सत्यापित नहीं हो सकी, इसलिए अनुमान नहीं बनाया गया।"
        ),
    },
    "gu": {
        "PREDICTION_AVAILABLE": (
            "આ રમતની પરિસ્થિતિ અને તમારા અગાઉના નિર્ણયોના આધારે પ્રાયોગિક અંદાજ ઉપલબ્ધ છે. "
            "આ માત્ર આંકડાકીય અંદાજ છે, ગેરંટી નથી."
        ),
        "INSUFFICIENT_HISTORY": (
            "તમારી પસંદગીને વધુ સારી રીતે સમજવા માટે અમારે તમારા થોડા વધુ નિર્ણયો જાણવા પડશે."
        ),
        "UNCERTAIN_PREFERENCE": (
            "અહીં બંને વિકલ્પો તરફ ઝુકાવ લગભગ સમાન છે, તેથી કોઈ ચોક્કસ અંદાજ બતાવવામાં આવ્યો નથી."
        ),
        "INSUFFICIENT_EVIDENCE": (
            "અંદાજ બતાવવા માટે આ સત્રમાં હજુ પૂરતી સહાયક માહિતી ઉપલબ્ધ નથી."
        ),
        "UNSUPPORTED_CONTEXT": (
            "આ મોડેલ ફક્ત પ્રાયોગિક જોખમ-પસંદગીની રમતો માટે છે અને આ સંદર્ભમાં વાપરી શકાતું નથી."
        ),
        "MODEL_UNAVAILABLE": (
            "અનુમાન મોડેલ હાલ પૂરતું ઉપલબ્ધ નથી. કૃપા કરીને થોડી વાર પછી ફરી પ્રયાસ કરો."
        ),
        "INVALID_INPUT": (
            "આ પરિસ્થિતિ અથવા ઇતિહાસની કેટલીક વિગતો ચકાસી શકાઈ નથી, તેથી અંદાજ બનાવવામાં આવ્યો નથી."
        ),
    },
    "hi-Latn": {
        "PREDICTION_AVAILABLE": (
            "Is game scenario aur aapke pichle decisions ke basis par ek experimental estimate available hai. "
            "Yeh sirf statistical anumaan hai, guarantee nahi."
        ),
        "INSUFFICIENT_HISTORY": (
            "Aapki preferences samajhne ke liye hume aapke kuch aur decisions ki zarurat hai."
        ),
        "UNCERTAIN_PREFERENCE": (
            "Yahan dono options ki sambhavna kaafi kareeb hai, isliye koi clear estimate nahi dikhaya gaya hai."
        ),
        "INSUFFICIENT_EVIDENCE": (
            "Estimate dikhane ke liye is session mein abhi kaafi supporting information nahi hai."
        ),
        "UNSUPPORTED_CONTEXT": (
            "Yeh model sirf experimental binary risky-choice games ko support karta hai; is context ke liye nahi hai."
        ),
        "MODEL_UNAVAILABLE": (
            "Prediction model abhi temporarily unavailable hai. Kripya thodi der baad try karein."
        ),
        "INVALID_INPUT": (
            "Is scenario ya history ki kuch details verify nahi ho saki, isliye estimate generate nahi hua."
        ),
    },
    "gu-Latn": {
        "PREDICTION_AVAILABLE": (
            "Aa game scenario ane tamara agau na decisions na aadhare ek experimental andaj available chhe. "
            "Aa fakt statistical andaj chhe, guarantee nathi."
        ),
        "INSUFFICIENT_HISTORY": (
            "Tamari preferences samajva mate amne tamara thoda vadhu decisions ni jarur che."
        ),
        "UNCERTAIN_PREFERENCE": (
            "Ahi banne options tarf jhukav lagbhag sarkho chhe, etle koi pakko andaj batavama aavyo nathi."
        ),
        "INSUFFICIENT_EVIDENCE": (
            "Andaj batavva mate aa session ma haju purti sahayak mahiti nathi."
        ),
        "UNSUPPORTED_CONTEXT": (
            "Aa model fakt experimental binary risky-choice games mate chhe; aa context mate upyogi nathi."
        ),
        "MODEL_UNAVAILABLE": (
            "Prediction model halam temporarily unavailable chhe. Meherbani karine pachi prayas karo."
        ),
        "INVALID_INPUT": (
            "Aa scenario ke history ni ketlik mahiti verify thai shaki nathi, etle andaj banavama aavyo nathi."
        ),
    },
}


def get_localized_policy_explanation(
    status: str,
    locale: str | None = None,
) -> tuple[str, str, bool, str]:
    """Return (explanation_text, effective_locale, fallback_used, translation_status)."""
    eff, fallback = resolve_locale(locale)
    table = POLICY_EXPLANATION_TEMPLATES.get(
        eff, POLICY_EXPLANATION_TEMPLATES[DEFAULT_LOCALE]
    )
    text = table.get(
        status,
        POLICY_EXPLANATION_TEMPLATES[DEFAULT_LOCALE].get(
            status,
            POLICY_EXPLANATION_TEMPLATES[DEFAULT_LOCALE]["INSUFFICIENT_EVIDENCE"],
        ),
    )
    return text, eff, fallback, TRANSLATION_REVIEW_STATUS[eff]


__all__ = [
    "DEFAULT_LOCALE",
    "ERROR_MESSAGES_BY_LOCALE",
    "EXTENDED_LANGUAGE_CODES",
    "LIMITATIONS_BY_LOCALE",
    "OPTION_LABELS",
    "POLICY_EXPLANATION_TEMPLATES",
    "SUPPORTED_LOCALES",
    "TRANSLATION_REVIEW_STATUS",
    "LocalizedPresentation",
    "MultilingualTextAnalysis",
    "analyze_multilingual_text",
    "detect_language_conservative",
    "detect_scripts",
    "get_localized_error_message",
    "get_localized_policy_explanation",
    "localize_prediction_presentation",
    "normalize_indic_numerals",
    "normalize_multilingual_text",
    "resolve_locale",
]
