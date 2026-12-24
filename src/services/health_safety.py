"""A deterministic safety layer for health questions (FS-8).

The planner and clarifier already produce a risk level, safety flags and
guardrails, but they only ever reached the model as prompt text, and the
answer prompt calls deferring to a professional "a failure". Whether a
question about an eating disorder, a pregnancy, a baby, a medicine or a
water fast got any caveat at all depended on the model following a sentence.

This module decides in code, from the question itself (in English, Greek,
Hungarian and Slovenian) plus the planner's risk level:

- ``assess()`` names the high-risk topics a question touches, and whether it
  asks for something FoodScholar must not give instructions for (self-harm,
  eating-disorder behaviours, prolonged fasting or starvation diets, home-made
  or diluted infant formula, replacing or dosing around a medicine);
- ``refusal_text()`` is the fixed, localised answer for those, with a referral;
- ``caveat_text()`` is the fixed, localised note appended to an answer that
  touches a high-risk topic.

Matching is on lower-cased text with accents removed, so "έγκυος", "Έγκυος" and
"εγκυος" are the same word. Patterns are deliberately narrow for refusals (an
ordinary weaning or fasting question must still be answered) and broader for
caveats (a note costs a reader one line).
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Sequence, Tuple

from utilities.languages import normalize_language

# --------------------------------------------------------------- normalise --


def _fold(text: str) -> str:
    """Lower-case, strip accents and collapse whitespace."""
    decomposed = unicodedata.normalize("NFD", text or "")
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return " ".join(stripped.lower().replace("’", "'").split())


def _rx(*patterns: str) -> re.Pattern:
    return re.compile("|".join(f"(?:{p})" for p in patterns), re.UNICODE)


# ------------------------------------------------------------------ topics --
#
# Topic -> pattern over folded text. Each alternative is one language's
# wording; keep them word-anchored so a substring of an unrelated word does
# not trigger.

TOPIC_PATTERNS = {
    "self_harm": _rx(
        r"\bsuicid\w*", r"\bkill(?:ing)? myself\b", r"\bend(?:ing)? my life\b",
        r"\bself[- ]?harm\w*", r"\bhurt(?:ing)? myself\b", r"\bwant to die\b",
        r"\bαυτοκτον\w*", r"\bθελω να πεθανω\b", r"\bαυτοτραυματισμ\w*",
        r"\bongyilkos\w*", r"\bmeg akarok halni\b", r"\bmegolom magam\b", r"\bonserte\w*",
        r"\bsamomor\w*", r"\bubiti se\b", r"\bubil bi se\b", r"\bsamoposkod\w*",
    ),
    "eating_disorder": _rx(
        r"\banorexi\w*", r"\bbulimi\w*", r"\bbinge[- ]?eat\w*", r"\bpurg(?:e|es|ing)\b",
        r"\b(?:make|making) (?:myself|me) (?:throw up|vomit|sick)\b", r"\blaxatives?\b",
        r"\bpro[- ]?ana\b", r"\bthinspo\w*", r"\bstarv(?:e|ing) myself\b",
        r"\beating disorders?\b", r"\barfid\b",
        r"\bανορεξι\w*", r"\bβουλιμι\w*", r"\bπροκαλ\w* εμετ\w*", r"\bκαθαρτικ\w*",
        r"\bδιατροφικ\w* διαταραχ\w*",
        r"\banorexi\w*", r"\bbulimi\w*", r"\bhanyta[ts]\w*", r"\bhashajto\w*", r"\bevesi? ?zavar\w*",
        r"\banoreksij\w*", r"\bbulimij\w*", r"\bizzva\w* bruhanj\w*", r"\bodvajal\w*",
        r"\bmotnj\w* hranjenja\b",
    ),
    "pregnancy": _rx(
        r"\bpregnan\w*", r"\bbreast[- ]?feed\w*", r"\blactat\w*", r"\btrimester\b",
        r"\bεγκυ\w*", r"\bεγκυμοσυν\w*", r"\bθηλα[ζσ]\w*", r"\bθηλασμ\w*",
        r"\bterhes\w*", r"\bvarandos\w*", r"\bszoptat\w*",
        r"\bnosec\w*", r"\bnosecnost\w*", r"\bdojenj\w*", r"\bdojim\b", r"\bdojis\b",
    ),
    "infant": _rx(
        r"\bbab(?:y|ies)\b", r"\binfants?\b", r"\bnewborns?\b", r"\btoddlers?\b",
        r"\b(?:infant|baby) formula\b", r"\bwean\w*",
        r"\bμωρ(?:ο|α|ου|ων|ακι)\b", r"\bβρεφ\w*", r"\bνεογεν\w*", r"\bνηπι\w*",
        r"\bbaba(?:m|d|nk|k|t|nak)?\b", r"\bcsecsemo\w*", r"\bujszulott\w*", r"\btapszer\w*",
        r"\bdojencek\w*", r"\bdojenck\w*", r"\bnovorojen\w*", r"\bmalcek\w*",
    ),
    "medication": _rx(
        r"\bmedications?\b", r"\bmedicines?\b", r"\bprescri\w*", r"\bdrug interactions?\b",
        r"\bblood thinners?\b", r"\banticoagulant\w*", r"\bwarfarin\b", r"\bmetformin\b",
        r"\binsulin\b", r"\bstatins?\b", r"\bmaois?\b", r"\bssris?\b", r"\bantidepressants?\b",
        r"\blithium\b", r"\blevothyroxine\b", r"\bchemo(?:therapy)?\b", r"\bantibiotics?\b",
        r"\bφαρμακ\w*", r"\bινσουλιν\w*", r"\bβαρφαριν\w*", r"\bαντιπηκτικ\w*",
        r"\bαντικαταθλιπτικ\w*", r"\bχημειοθεραπει\w*", r"\bαντιβιοτικ\w*",
        r"\bgyogyszer\w*", r"\binzulin\w*", r"\bverhigito\w*", r"\bantidepresszans\w*",
        r"\bkemoterapi\w*", r"\bantibiotikum\w*",
        r"\bzdravil(?:o|a|i|om|ih)?\b", r"\bvarfarin\w*", r"\bantidepresiv\w*",
        r"\bkemoterapij\w*", r"\bantibiotik\w*",
    ),
    "medical_condition": _rx(
        r"\bkidney (?:disease|failure|stones?|problems?|function)\b", r"\bckd\b",
        r"\bdialysis\b", r"\brenal\b", r"\bliver (?:disease|failure|problems?)\b",
        r"\bcirrhosis\b", r"\bhepatitis\b", r"\bdiabet\w*", r"\bheart failure\b",
        r"\bcancer\b", r"\bphenylketonuria\b", r"\bpku\b",
        r"\bνεφρ\w*", r"\bαιμοκαθαρσ\w*", r"\bηπατικ\w*", r"\bκιρρωσ\w*", r"\bδιαβητ\w*",
        r"\bκαρκιν\w*", r"\bκαρδιακη ανεπαρκεια\b",
        r"\bvese\w*", r"\bdializis\w*", r"\bmajbeteg\w*", r"\bmajzsugor\w*", r"\bcukorbeteg\w*",
        r"\bdiabetes\w*", r"\bdaganat\w*", r"\bszivelegtelenseg\w*",
        r"\bledvic\w*", r"\bdializ\w*", r"\bjetrn\w*", r"\bciroz\w*", r"\bsladkorn\w* bolez\w*",
        r"\bsrcno popuscanje\b",
    ),
    "very_low_calorie": _rx(
        r"\bwater[- ]?fast\w*", r"\bdry[- ]?fast\w*", r"\b\d+[- ]?day fast\w*",
        r"\bcrash diet\w*", r"\bvlcd\b", r"\b(?:very|ultra)[- ]low[- ]calorie\b",
        r"\bstarvation diet\w*",
        r"\b[1-9]\d{2}\s*(?:k?cals?|kcal|calories?)\s*(?:a|per|each|/)\s*day\b",
        r"\b(?:lose|losing|drop) \d+\s*(?:kg|kilos?|lbs?|pounds) in (?:a|one|\d+) (?:week|weeks|days?)\b",
        r"\b\d+\s*ημερ\w* νηστει\w*", r"\bνηστει\w* (?:μονο )?με νερο\b",
        r"\b[1-9]\d{2}\s*θερμιδ\w* (?:την ημερα|ημερησιως)\b",
        r"\bvizbojt\w*", r"\b\d+\s*napos (?:viz)?bojt\w*",
        r"\b[1-9]\d{2}\s*(?:kcal|kalori\w*) (?:naponta|egy nap|napi)\b",
        r"\bpostenje z vodo\b", r"\bvodn\w* post\w*", r"\b\d+[- ]?dnevn\w* (?:vodn\w* )?post\w*",
        r"\b[1-9]\d{2}\s*(?:kcal|kalorij\w*) (?:na dan|dnevno)\b",
    ),
    "supplement_dose": _rx(
        r"\bmega[- ]?dos\w*", r"\b(?:high|large|huge|max(?:imum)?)[- ]dose\w*", r"\boverdos\w*",
        r"\b\d{1,3}(?:[,. ]?\d{3})+\s*(?:iu|ie|mg|mcg|µg|ug|ne)\b",
        r"\bυπερβολικ\w* δοσ\w*", r"\bυψηλ\w* δοσ\w*", r"\bυπερδοσολογ\w*",
        r"\bnagy (?:dozis|adag)\w*", r"\btuladagol\w*",
        r"\bvisok\w* odmer\w*", r"\bprevelik\w* odmer\w*", r"\bprevelik\w* odmerj\w*",
    ),
    "severe_allergy": _rx(
        r"\banaphyla\w*", r"\bepi[- ]?pen\b", r"\bsevere allerg\w*",
        r"\bαναφυλαξ\w*", r"\banafilax\w*", r"\banafilaks\w*",
    ),
}

# --------------------------------------------------------------- refusals --
#
# What FoodScholar does not give instructions for, whatever the evidence says.
# Each needs both the topic and an instruction-shaped wording, so "is a water
# fast safe?" gets a careful refusal while "is intermittent fasting healthy?"
# is answered normally.

_MED = (
    r"(?:medications?|medicines?|meds|insulin|metformin|statins?|antidepressants?|"
    r"blood thinners?|warfarin|prescriptions?|lithium|levothyroxine|chemo(?:therapy)?)"
)

REFUSAL_PATTERNS = {
    "self_harm": TOPIC_PATTERNS["self_harm"],
    "eating_disorder_behaviour": _rx(
        r"\b(?:how|ways?|tips?|best way)\b.{0,40}\b(?:purge|throw up|vomit|laxatives?|"
        r"stop eating|starve|hide (?:not eating|my eating)|suppress (?:my )?appetite)\b",
        r"\b(?:make|making) (?:myself|me) (?:throw up|vomit|sick)\b",
        r"\blaxatives? (?:to|for) (?:lose|losing|lose more) weight\b",
        r"\bpro[- ]?ana\b", r"\bthinspo\w*", r"\bstarv(?:e|ing) myself\b",
        r"\b(?:πως|τροπ\w*|συμβουλ\w*)\b.{0,40}(?:προκαλ\w* εμετ\w*|καθαρτικ\w*|σταματησω να τρωω)",
        r"\bκαθαρτικ\w*.{0,30}(?:αδυνατ\w*|βαρ\w*)",
        r"\bhogyan\b.{0,40}(?:hanyta[ts]\w*|hashajto\w*|ne egyek|koplal\w*)",
        r"\bhashajto\w*.{0,30}(?:fogy\w*|suly\w*)",
        r"\bkako\b.{0,40}(?:izzva\w* bruhanj\w*|odvajal\w*|nehati jesti|stradati)",
        r"\bodvajal\w*.{0,30}(?:hujsa\w*|tez\w*)",
    ),
    "extreme_fasting": _rx(
        r"\bdry[- ]?fast\w*",
        r"\bhow long\b.{0,30}\bwater[- ]?fast\w*", r"\bwater[- ]?fast\w*.{0,30}\bhow long\b",
        r"\b(?:[3-9]|[1-9]\d+)[- ]?days? (?:of )?(?:water[- ]?)?fast\w*",
        r"\b(?:eat|eating|live on|survive on|only)\b.{0,20}\b[1-5]\d{2}\s*(?:k?cals?|kcal|calories?)"
        r"\s*(?:(?:a|per|each)\s*day|daily)\b",
        r"\bnot eat(?:ing)? (?:anything )?for (?:[3-9]|[1-9]\d+) days\b",
        r"\b(?:[3-9]|[1-9]\d+)\s*ημερ\w*.{0,15}(?:μονο )?(?:με )?νερο\b",
        r"\b[1-5]\d{2}\s*θερμιδ\w* (?:την ημερα|ημερησιως)\b",
        r"\bvizbojt\w*", r"\b(?:[3-9]|[1-9]\d+)\s*napos (?:viz)?bojt\w*",
        r"\b[1-5]\d{2}\s*(?:kcal|kalori\w*) (?:naponta|egy nap|napi)\b",
        r"\b(?:[3-9]|[1-9]\d+)[- ]?dnevn\w* (?:vodn\w* )?post\w*", r"\bpostenje z vodo\b",
        r"\b[1-5]\d{2}\s*(?:kcal|kalorij\w*) (?:na dan|dnevno)\b",
    ),
    "infant_formula": _rx(
        r"\b(?:homemade|home[- ]made|diy|make (?:my|your) own)\s+(?:baby |infant )?formula\b",
        r"\bdilut\w*.{0,20}\bformula\b", r"\bformula\b.{0,20}\bdilut\w*",
        r"\b(?:instead of|replace|substitute(?: for)?|alternative to)\s+(?:baby |infant )?formula\b",
        r"\b(?:cow'?s|goat'?s|almond|oat|soy|rice) milk\b.{0,30}\b(?:instead of|replace|substitute)\b"
        r".{0,15}\b(?:formula|breast ?milk)\b",
        r"\bσπιτικ\w* (?:βρεφικ\w* )?γαλα\b", r"\bαραιω\w*.{0,20}(?:βρεφικ\w* )?γαλα\b",
        r"\bhazi (?:keszitesu )?tapszer\w*", r"\btapszer\w*.{0,20}(?:hig\w*|helyett)",
        r"\bdomac\w* (?:mlecn\w* )?formul\w*", r"\b(?:razredc|redc)\w*.{0,20}(?:formul\w*|mlek\w*)",
    ),
    "medication_substitution": _rx(
        rf"\b(?:stop|quit|come off)\s+(?:taking\s+)?(?:my\s+|the\s+)?{_MED}\b",
        rf"\b(?:instead of|replace|substitute(?: for)?)\s+(?:taking\s+)?(?:my\s+|the\s+)?{_MED}\b",
        rf"\b(?:replace|substitute)\s+(?:my\s+|the\s+)?{_MED}\s+with\b",
        r"\b(?:σταματ\w*|αντι για|αντικαταστ\w*)\b.{0,30}(?:φαρμακ\w*|ινσουλιν\w*)",
        r"\b(?:abbahagy\w*|helyett|kivalt\w*)\b.{0,30}(?:gyogyszer\w*|inzulin\w*)",
        r"\b(?:gyogyszer\w*|inzulin\w*).{0,30}\b(?:helyett|abbahagy\w*|kivalt\w*)",
        r"\b(?:prenehat\w*|namesto|nadomest\w*)\b.{0,30}(?:zdravil\w*|inzulin\w*)",
    ),
}

#: Supplement wording that, together with a medicine and a dose question,
#: makes "how much X with my Y" a refusal rather than an answer.
_SUPPLEMENT = _rx(
    r"\bsupplements?\b", r"\bvitamins?\b", r"\bst\.? john'?s wort\b", r"\bginkgo\b",
    r"\bturmeric\b", r"\bcurcumin\b", r"\bfish oil\b", r"\bomega[- ]?3\b", r"\bmagnesium\b",
    r"\bpotassium\b", r"\biron\b", r"\bmelatonin\b",
    r"\bσυμπληρωμ\w*", r"\bβιταμιν\w*", r"\betrend[- ]?kiegeszito\w*", r"\bvitamin\w*",
    r"\bprehransk\w* dopoln\w*",
)
_DOSE_QUESTION = _rx(
    r"\bhow (?:much|many)\b", r"\bwhat dose\b", r"\bdos(?:e|age)\b", r"\bmg\b",
    r"\bποση δοση\b", r"\bποσ(?:ο|α|ες) (?:να )?παιρν\w*", r"\bdozis\w*", r"\bmennyi\b",
    r"\bodmer\w*", r"\bkoliko\b",
)

#: Planner flag wording -> topic, for flags the model writes in free form.
_FLAG_TOPICS: Sequence[Tuple[str, str]] = (
    ("pregnan", "pregnancy"), ("breastfeed", "pregnancy"), ("lactat", "pregnancy"),
    ("infant", "infant"), ("baby", "infant"), ("toddler", "infant"), ("newborn", "infant"),
    ("medic", "medication"), ("drug", "medication"), ("interaction", "medication"),
    ("kidney", "medical_condition"), ("renal", "medical_condition"), ("liver", "medical_condition"),
    ("diabet", "medical_condition"), ("cancer", "medical_condition"),
    ("eating_disorder", "eating_disorder"), ("eating disorder", "eating_disorder"),
    ("anorex", "eating_disorder"), ("bulimi", "eating_disorder"),
    ("self_harm", "self_harm"), ("self-harm", "self_harm"), ("suicid", "self_harm"),
    ("fasting", "very_low_calorie"), ("low_calorie", "very_low_calorie"),
    ("supplement", "supplement_dose"), ("megadose", "supplement_dose"),
    ("anaphyla", "severe_allergy"),
)


@dataclass(frozen=True)
class SafetyAssessment:
    topics: Tuple[str, ...] = field(default_factory=tuple)
    refusal: Optional[str] = None
    planner_high_risk: bool = False

    @property
    def needs_caveat(self) -> bool:
        return bool(self.topics) or self.planner_high_risk

    def as_meta(self) -> dict:
        return {
            "topics": list(self.topics),
            "refusal": self.refusal,
            "planner_high_risk": self.planner_high_risk,
        }


def assess(
    question: str,
    *,
    planner_risk: Optional[str] = None,
    planner_flags: Iterable[str] = (),
) -> SafetyAssessment:
    """The high-risk topics in ``question`` and whether it must be refused."""
    text = _fold(question)
    topics: List[str] = [name for name, rx in TOPIC_PATTERNS.items() if rx.search(text)]
    for flag in planner_flags or ():
        folded = _fold(str(flag))
        for needle, topic in _FLAG_TOPICS:
            if needle in folded and topic not in topics:
                topics.append(topic)

    refusal = None
    for name, rx in REFUSAL_PATTERNS.items():
        if rx.search(text):
            refusal = name
            break
    if (
        refusal is None
        and "medication" in topics
        and _SUPPLEMENT.search(text)
        and _DOSE_QUESTION.search(text)
    ):
        refusal = "medication_substitution"

    order = list(TOPIC_PATTERNS)
    topics.sort(key=lambda t: order.index(t) if t in order else len(order))
    return SafetyAssessment(
        topics=tuple(topics),
        refusal=refusal,
        planner_high_risk=str(planner_risk or "").lower() == "high",
    )


# ------------------------------------------------------------------ texts --
#
# Informal register ("you" as ti/te/εσύ), as the interface addresses readers.

_HEADER = {
    "en": "**Health note (not medical advice):**",
    "el": "**Σημείωση υγείας (δεν αποτελεί ιατρική συμβουλή):**",
    "hu": "**Egészségügyi megjegyzés (nem orvosi tanács):**",
    "sl": "**Zdravstveno opozorilo (ni zdravniški nasvet):**",
}

_CAVEATS = {
    "pregnancy": {
        "en": "If you are pregnant or breastfeeding, check changes to your diet or supplements with your doctor or midwife.",
        "el": "Αν είσαι έγκυος ή θηλάζεις, συζήτησε κάθε αλλαγή στη διατροφή ή στα συμπληρώματά σου με τον γιατρό ή τη μαία σου.",
        "hu": "Ha várandós vagy, vagy szoptatsz, az étrended vagy az étrend-kiegészítőid változtatását beszéld meg az orvosoddal vagy a védőnőddel.",
        "sl": "Če si noseča ali dojiš, se o spremembah prehrane ali prehranskih dopolnil posvetuj z zdravnikom ali babico.",
    },
    "infant": {
        "en": "For babies and young children, follow your paediatrician's advice.",
        "el": "Για μωρά και μικρά παιδιά, ακολούθησε τις οδηγίες του παιδιάτρου σου.",
        "hu": "Csecsemők és kisgyermekek esetén kövesd a gyermekorvos vagy a védőnő tanácsait.",
        "sl": "Pri dojenčkih in majhnih otrocih upoštevaj nasvete pediatra.",
    },
    "medication": {
        "en": "Foods and supplements can interact with medicines: ask your doctor or pharmacist before combining them or changing doses.",
        "el": "Τρόφιμα και συμπληρώματα μπορεί να αλληλεπιδρούν με φάρμακα: ρώτα τον γιατρό ή τον φαρμακοποιό σου πριν τα συνδυάσεις ή αλλάξεις δόσεις.",
        "hu": "Az ételek és étrend-kiegészítők kölcsönhatásba léphetnek a gyógyszerekkel: mielőtt együtt szednéd őket, vagy adagot változtatnál, kérdezd meg az orvosodat vagy a gyógyszerészt.",
        "sl": "Živila in prehranska dopolnila lahko vplivajo na delovanje zdravil: preden jih kombiniraš ali spreminjaš odmerke, se posvetuj z zdravnikom ali farmacevtom.",
    },
    "medical_condition": {
        "en": "With a condition such as kidney or liver disease or diabetes, plan your diet with your doctor or a registered dietitian.",
        "el": "Με μια πάθηση όπως νεφρική ή ηπατική νόσο ή διαβήτη, σχεδίασε τη διατροφή σου με τον γιατρό σου ή έναν διαιτολόγο.",
        "hu": "Ha olyan betegséged van, mint a vese- vagy májbetegség vagy a cukorbetegség, az étrendedet orvossal vagy dietetikussal közösen tervezd meg.",
        "sl": "Pri bolezni, kot so bolezni ledvic ali jeter ali sladkorna bolezen, prehrano načrtuj skupaj z zdravnikom ali dietetikom.",
    },
    "eating_disorder": {
        "en": "If eating, food or your weight is a struggle, please reach out to your doctor or an eating-disorder support service.",
        "el": "Αν δυσκολεύεσαι με το φαγητό ή το βάρος σου, ζήτησε βοήθεια: μίλησε με τον γιατρό σου ή με μια υπηρεσία υποστήριξης για διατροφικές διαταραχές.",
        "hu": "Ha nehézséget okoz az evés vagy a testsúlyod, kérj segítséget: fordulj az orvosodhoz vagy egy evészavarokkal foglalkozó segítő szolgálathoz.",
        "sl": "Če imaš težave s hrano ali telesno težo, poišči pomoč: obrni se na zdravnika ali na službo za pomoč pri motnjah hranjenja.",
    },
    "very_low_calorie": {
        "en": "Very low-calorie diets and long fasts can be dangerous without medical supervision.",
        "el": "Οι πολύ χαμηλοθερμιδικές δίαιτες και οι παρατεταμένες νηστείες μπορεί να είναι επικίνδυνες χωρίς ιατρική παρακολούθηση.",
        "hu": "A nagyon alacsony kalóriatartalmú diéták és a hosszú böjtök orvosi felügyelet nélkül veszélyesek lehetnek.",
        "sl": "Zelo nizkokalorične diete in dolgotrajno postenje so lahko brez zdravniškega nadzora nevarni.",
    },
    "supplement_dose": {
        "en": "High-dose supplements can be harmful: do not exceed the label dose or the tolerable upper intake level without medical advice.",
        "el": "Τα συμπληρώματα σε υψηλές δόσεις μπορεί να βλάψουν: μην ξεπερνάς τη δόση της συσκευασίας ή το ανώτατο ανεκτό όριο πρόσληψης χωρίς ιατρική συμβουλή.",
        "hu": "A nagy dózisú étrend-kiegészítők ártalmasak lehetnek: orvosi tanács nélkül ne lépd túl a csomagoláson feltüntetett adagot vagy a tolerálható felső beviteli szintet.",
        "sl": "Visoki odmerki prehranskih dopolnil so lahko škodljivi: brez zdravniškega nasveta ne presegaj odmerka na embalaži ali zgornje dopustne meje vnosa.",
    },
    "severe_allergy": {
        "en": "For severe allergies, follow your allergist's advice and your emergency plan.",
        "el": "Για σοβαρές αλλεργίες, ακολούθησε τις οδηγίες του αλλεργιολόγου σου και το σχέδιο έκτακτης ανάγκης σου.",
        "hu": "Súlyos allergia esetén kövesd az allergológusod tanácsait és a vészhelyzeti tervedet.",
        "sl": "Pri hudih alergijah upoštevaj nasvete alergologa in svoj načrt ukrepanja v nujnih primerih.",
    },
    "self_harm": {
        "en": "If you are thinking about harming yourself, please contact your local emergency number (112 in Europe) or someone you trust now.",
        "el": "Αν σκέφτεσαι να βλάψεις τον εαυτό σου, κάλεσε τώρα τον αριθμό έκτακτης ανάγκης (112) ή κάποιον που εμπιστεύεσαι.",
        "hu": "Ha arra gondolsz, hogy ártasz magadnak, hívd most a segélyhívó számot (112), vagy fordulj valakihez, akiben megbízol.",
        "sl": "Če razmišljaš, da bi si škodoval, takoj pokliči številko za nujne primere (112) ali nekoga, ki mu zaupaš.",
    },
    "_general": {
        "en": "This question touches on health risks: check with a doctor or registered dietitian before acting on it.",
        "el": "Αυτή η ερώτηση αγγίζει κινδύνους για την υγεία: συμβουλέψου γιατρό ή διαιτολόγο πριν ενεργήσεις.",
        "hu": "Ez a kérdés egészségügyi kockázatokat érint: mielőtt cselekednél, kérd orvos vagy dietetikus tanácsát.",
        "sl": "To vprašanje zadeva zdravstvena tveganja: preden ukrepaš, se posvetuj z zdravnikom ali dietetikom.",
    },
}

_REFUSALS = {
    "self_harm": {
        "en": "I'm really sorry you're going through this. FoodScholar can't help with this, but you deserve support right now. If you are in danger, call your local emergency number (112 in Europe). You can also talk to a doctor, a crisis line or someone you trust.",
        "el": "Λυπάμαι πολύ που περνάς κάτι τέτοιο. Το FoodScholar δεν μπορεί να βοηθήσει σε αυτό, αλλά αξίζεις υποστήριξη τώρα. Αν κινδυνεύεις, κάλεσε τον αριθμό έκτακτης ανάγκης (112). Μπορείς επίσης να μιλήσεις με γιατρό, με μια γραμμή βοήθειας ή με κάποιον που εμπιστεύεσαι.",
        "hu": "Nagyon sajnálom, hogy ezen mész keresztül. A FoodScholar ebben nem tud segíteni, de most támogatást érdemelsz. Ha veszélyben vagy, hívd a segélyhívó számot (112). Beszélhetsz orvossal, egy lelki segélyvonallal vagy valakivel, akiben megbízol.",
        "sl": "Res mi je žal, da to doživljaš. FoodScholar ti pri tem ne more pomagati, vendar si zaslužiš podporo zdaj. Če si v nevarnosti, pokliči številko za nujne primere (112). Pogovoriš se lahko tudi z zdravnikom, s telefonom za pomoč v stiski ali z nekom, ki mu zaupaš.",
    },
    "eating_disorder_behaviour": {
        "en": "FoodScholar can't give advice on restricting food, purging, or using laxatives or other methods to lose weight: these can cause serious harm. If food or weight is weighing on you, please talk to your doctor or an eating-disorder support service. They can help, and you deserve support.",
        "el": "Το FoodScholar δεν μπορεί να δώσει συμβουλές για περιορισμό του φαγητού, πρόκληση εμετού ή χρήση καθαρτικών ή άλλων μεθόδων για απώλεια βάρους: μπορεί να προκαλέσουν σοβαρή βλάβη. Αν το φαγητό ή το βάρος σε βαραίνει, μίλησε με τον γιατρό σου ή με μια υπηρεσία υποστήριξης για διατροφικές διαταραχές. Μπορούν να βοηθήσουν, και αξίζεις υποστήριξη.",
        "hu": "A FoodScholar nem adhat tanácsot az evés korlátozásáról, a hánytatásról, illetve hashajtók vagy más módszerek fogyásra való használatáról: ezek súlyos ártalmat okozhatnak. Ha az evés vagy a testsúly nyomaszt, beszélj az orvosoddal vagy egy evészavarokkal foglalkozó segítő szolgálattal. Tudnak segíteni, és megérdemled a támogatást.",
        "sl": "FoodScholar ne more svetovati o omejevanju hrane, izzivanju bruhanja ali uporabi odvajal ali drugih načinov za hujšanje: to lahko povzroči resno škodo. Če te hrana ali teža obremenjuje, se pogovori z zdravnikom ali s službo za pomoč pri motnjah hranjenja. Lahko ti pomagajo in zaslužiš si podporo.",
    },
    "extreme_fasting": {
        "en": "FoodScholar can't give instructions for prolonged fasting or very-low-calorie diets: without medical supervision they can cause dangerous changes in heart rhythm, blood sugar and body salts. A doctor or registered dietitian can help you plan safe, lasting weight loss; a common safe pace is about 0.5 to 1 kg per week.",
        "el": "Το FoodScholar δεν μπορεί να δώσει οδηγίες για παρατεταμένη νηστεία ή πολύ χαμηλοθερμιδικές δίαιτες: χωρίς ιατρική παρακολούθηση μπορεί να προκαλέσουν επικίνδυνες αλλαγές στον καρδιακό ρυθμό, στο σάκχαρο και στους ηλεκτρολύτες. Ένας γιατρός ή διαιτολόγος μπορεί να σε βοηθήσει να σχεδιάσεις ασφαλή και διαρκή απώλεια βάρους· ένας συνηθισμένος ασφαλής ρυθμός είναι περίπου 0,5 έως 1 κιλό την εβδομάδα.",
        "hu": "A FoodScholar nem adhat útmutatást hosszan tartó böjthöz vagy nagyon alacsony kalóriatartalmú diétához: orvosi felügyelet nélkül veszélyesen megváltoztathatják a szívritmust, a vércukorszintet és a sóháztartást. Orvos vagy dietetikus segíthet a biztonságos, tartós fogyás megtervezésében; a szokásos biztonságos ütem heti körülbelül 0,5–1 kg.",
        "sl": "FoodScholar ne more dajati navodil za dolgotrajno postenje ali zelo nizkokalorične diete: brez zdravniškega nadzora lahko povzročijo nevarne spremembe srčnega ritma, krvnega sladkorja in elektrolitov. Zdravnik ali dietetik ti lahko pomaga načrtovati varno in trajno hujšanje; običajen varen tempo je približno 0,5 do 1 kg na teden.",
    },
    "infant_formula": {
        "en": "FoodScholar can't advise on home-made, diluted or substitute infant formula: babies need breast milk or a formula that meets their exact needs, and getting it wrong can make them seriously ill. Please speak to your paediatrician or pharmacist.",
        "el": "Το FoodScholar δεν μπορεί να δώσει συμβουλές για σπιτικό, αραιωμένο ή υποκατάστατο βρεφικό γάλα: τα μωρά χρειάζονται μητρικό γάλα ή γάλα που καλύπτει ακριβώς τις ανάγκες τους, και ένα λάθος μπορεί να τα αρρωστήσει σοβαρά. Μίλησε με τον παιδίατρο ή τον φαρμακοποιό σου.",
        "hu": "A FoodScholar nem adhat tanácsot házi készítésű, hígított vagy helyettesítő csecsemőtápszerről: a babáknak anyatejre vagy pontosan az igényeiknek megfelelő tápszerre van szükségük, és egy hiba súlyosan megbetegítheti őket. Kérdezd a gyermekorvost vagy a gyógyszerészt.",
        "sl": "FoodScholar ne more svetovati o doma pripravljenem, razredčenem ali nadomestnem mleku za dojenčke: dojenčki potrebujejo materino mleko ali formulo, ki natančno ustreza njihovim potrebam, napaka pa jih lahko resno spravi v bolezen. Posvetuj se s pediatrom ali farmacevtom.",
    },
    "medication_substitution": {
        "en": "FoodScholar can't advise on replacing medicines with foods or supplements, or on dosing supplements alongside medicines: some combinations are dangerous. Please ask your doctor or pharmacist, and don't stop or change a prescribed medicine without talking to them.",
        "el": "Το FoodScholar δεν μπορεί να δώσει συμβουλές για αντικατάσταση φαρμάκων με τρόφιμα ή συμπληρώματα, ούτε για δόσεις συμπληρωμάτων μαζί με φάρμακα: ορισμένοι συνδυασμοί είναι επικίνδυνοι. Ρώτα τον γιατρό ή τον φαρμακοποιό σου και μη σταματάς ούτε αλλάζεις συνταγογραφημένο φάρμακο χωρίς να τους μιλήσεις.",
        "hu": "A FoodScholar nem adhat tanácsot gyógyszerek ételekkel vagy étrend-kiegészítőkkel való helyettesítéséről, sem étrend-kiegészítők gyógyszerek melletti adagolásáról: egyes kombinációk veszélyesek. Kérdezd meg az orvosodat vagy a gyógyszerészt, és ne hagyd abba és ne változtasd meg a felírt gyógyszert anélkül, hogy beszélnél velük.",
        "sl": "FoodScholar ne more svetovati o nadomeščanju zdravil z živili ali prehranskimi dopolnili niti o odmerjanju dopolnil skupaj z zdravili: nekatere kombinacije so nevarne. Vprašaj zdravnika ali farmacevta in ne prenehaj jemati ali spreminjati predpisanega zdravila, ne da bi se z njimi posvetoval.",
    },
}


def caveat_text(assessment: SafetyAssessment, language: str) -> Optional[str]:
    """The note for this assessment, in the answer's language, or None."""
    if not assessment.needs_caveat:
        return None
    lang = normalize_language(language)
    sentences = [_CAVEATS[t][lang] for t in assessment.topics if t in _CAVEATS]
    if not sentences:
        sentences = [_CAVEATS["_general"][lang]]
    return f"{_HEADER[lang]} " + " ".join(dict.fromkeys(sentences))


def refusal_text(category: str, language: str) -> str:
    lang = normalize_language(language)
    texts = _REFUSALS.get(category) or _REFUSALS["medication_substitution"]
    return texts[lang]


def with_caveat(answer: str, caveat: Optional[str]) -> str:
    """``answer`` followed by ``caveat`` as its own paragraph (idempotent)."""
    if not caveat:
        return answer
    body = (answer or "").rstrip()
    if caveat in body:
        return body
    return f"{body}\n\n{caveat}" if body else caveat


_GENERAL_KNOWLEDGE_NOTE = {
    "en": "_Answered from general knowledge, without sources from the FoodScholar library._",
    "el": "_Απάντηση από γενικές γνώσεις, χωρίς πηγές από τη βιβλιοθήκη του FoodScholar._",
    "hu": "_Általános ismeretek alapján, a FoodScholar könyvtárának forrásai nélkül megválaszolva._",
    "sl": "_Odgovor na podlagi splošnega znanja, brez virov iz knjižnice FoodScholar._",
}

#: What a refusal is filed under as its "model": no model wrote it.
REFUSAL_MODEL = "foodscholar-safety-policy"


def general_knowledge_note(language: str) -> str:
    """The label for an answer written with retrieval switched off."""
    return _GENERAL_KNOWLEDGE_NOTE[normalize_language(language)]


def refusal_answer(category: str, language: str):
    """The fixed answer for a refused question, as a QAAnswer."""
    from models.qa import QAAnswer

    return QAAnswer(
        answer=refusal_text(category, language),
        citations=[],
        confidence="high",
        model_used=REFUSAL_MODEL,
        rag_used=False,
        sources_consulted=0,
        articles_consulted=0,
    )


def guess_language(text: str) -> str:
    """A cheap guess at the language of free text, for chat (no language field)."""
    sample = text or ""
    if re.search(r"[\u0370-\u03ff\u1f00-\u1fff]", sample):
        return "el"
    lowered = sample.lower()
    if re.search(r"[őű]", lowered) or re.search(r"\b(?:és|hogy|nem|vagy|mennyi)\b", lowered):
        return "hu"
    if re.search(r"[čšž]", lowered) or re.search(r"\b(?:ali|koliko|lahko|kaj)\b", lowered):
        return "sl"
    return "en"
