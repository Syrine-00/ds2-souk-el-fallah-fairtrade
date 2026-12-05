"""Skill 1 - DarjaDialectParserSkill (rubric 4.3: Darja / NLP parsing).

Turns a farmer's message in Tunisian Darja into a structured intent:
  "3andi 2 tonna zit zitoun fi sfax, l7moudha 0.6"
  -> intent REGISTER_HARVEST, product OLIVE_OIL, quantity_kg 2000, governorate Sfax, acidity 0.6

Darja is written three ways and the parser accepts all of them, even mixed:
  - Arabizi (Latin letters + digits for Arabic sounds: 3 = ع, 7 = ح, 9 = ق, 5 = خ): "3andi zit"
  - Arabic script: "عندي زيت"
  - French words, very common in Tunisian speech: "prix", "acidité", "kilo"

How: deterministic rule-based NLP (normalisation, tokens, lexicons, regular expressions).
Why not an LLM here? It is free, instant, works offline, gives the same answer every time and
is unit-testable. The week-3 agent can add Groq/Whisper in front of it (speech -> text) or
behind it (rephrasing); this skill stays the reliable structured core.
"""
import re
import unicodedata
from typing import Literal

from pydantic import BaseModel, Field

from .base import BaseAgentSkill

Intent = Literal["REGISTER_HARVEST", "REPORT_HOARDING", "REPORT_PRICE", "SELL_REQUEST", "UNKNOWN"]

# ---------------------------------------------------------------- lexicons
# Latin words are matched as whole tokens; Arabic words as substrings (Arabic glues
# prefixes such as "ال" (the) or "و" (and) to the word), so an Arabic entry must never
# contain another entry of the same list, or one word would be counted twice.
PRODUCTS = {
    # "ezzit" = "el" + "zit": in Darja the article assimilates to the next consonant
    "OLIVE_OIL": {"latin": {"zit", "zitoun", "zitouna", "zitoune", "ezzit", "zzit", "ezzitoun", "huile",
                            "olive", "olives"},
                  "arabic": {"زيت", "زيتون"}},
    "DATES": {"latin": {"tmar", "ettmar", "dgla", "deglet", "dattes", "datte", "dates"},
              "arabic": {"تمر", "دقلة", "دڨلة"}},
    "CEREALS": {"latin": {"9am7", "qam7", "gam7", "kam7", "ble", "cha3ir", "chair", "orge", "cereales",
                          "9mi7"},
                "arabic": {"قمح", "شعير", "حبوب"}},
}

INTENTS = {  # keyword -> intent; the intent with most hits wins
    "REGISTER_HARVEST": {"latin": {"3andi", "andi", "sajel", "sajjel", "nsajel", "nsajjel", "sajjelli",
                                   "sabba", "7sad", "7asad", "jani", "recolte", "lot", "harvest"},
                         "arabic": {"عندي", "سجل", "صابة", "حصاد"}},
    "REPORT_HOARDING": {"latin": {"khazen", "khaznin", "khaznou", "mkhazen", "mkhaznin", "ykhaznou",
                                  "ykhabbiw", "ma7tour", "bayacha", "bayech", "stockage", "hoarding",
                                  "speculation", "a7tikar"},
                        "arabic": {"يخزنو", "مخزن", "احتكار", "بياشة", "يخبيو"}},
    "REPORT_PRICE": {"latin": {"soum", "essoum", "9adech", "9addech", "prix", "ghali", "ghla", "tla3"},
                     "arabic": {"سوم", "قداش", "غالي", "غلا", "طلع"}},
    "SELL_REQUEST": {"latin": {"nbi3", "bi3", "nbi3ou", "chari", "chrey", "acheteur", "acheteurs", "vendre"},
                     "arabic": {"نبيع", "شاري", "شراي"}},
}
# order used to break ties: a hoarding report matters more than a price remark
INTENT_PRIORITY = ["REPORT_HOARDING", "SELL_REQUEST", "REGISTER_HARVEST", "REPORT_PRICE"]

REQUIRED_FIELDS = {
    "REGISTER_HARVEST": ["product", "quantity_kg", "governorate"],
    "REPORT_HOARDING": ["product", "governorate"],
    "REPORT_PRICE": ["product", "price_tnd_kg"],
    "SELL_REQUEST": ["product", "quantity_kg", "governorate"],
}

GOVERNORATES = {  # spoken / written variant -> canonical name used in the database
    "sfax": "Sfax", "sfaks": "Sfax", "صفاقس": "Sfax",
    "mahdia": "Mahdia", "المهدية": "Mahdia",
    "sousse": "Sousse", "soussa": "Sousse", "سوسة": "Sousse",
    "kebili": "Kebili", "9bili": "Kebili", "gbili": "Kebili", "قبلي": "Kebili",
    "tozeur": "Tozeur", "tozer": "Tozeur", "توزر": "Tozeur",
    "gabes": "Gabes", "9abes": "Gabes", "قابس": "Gabes",
    "beja": "Beja", "bja": "Beja", "باجة": "Beja",
    "jendouba": "Jendouba", "جندوبة": "Jendouba",
    "siliana": "Siliana", "سليانة": "Siliana",
    "tunis": "Tunis", "تونس": "Tunis",
    "kairouan": "Kairouan", "9irwen": "Kairouan", "القيروان": "Kairouan",
    "monastir": "Monastir", "المنستير": "Monastir",
    "nabeul": "Nabeul", "نابل": "Nabeul",
}

# units -> kg.  A qantar (قنطار) is 100 kg in Tunisian markets; olive oil is about 0.916 kg per litre.
UNIT_TO_KG = {"kg": 1, "kilo": 1, "kilos": 1, "klg": 1, "كيلو": 1, "كلغ": 1,
              "t": 1000, "tonne": 1000, "tonnes": 1000, "tonna": 1000, "twanen": 1000, "طن": 1000,
              "qantar": 100, "9antar": 100, "قنطار": 100,
              "l": 0.916, "litre": 0.916, "litres": 0.916, "ltr": 0.916, "لتر": 0.916}

NUM = r"(\d+(?:[.,]\d+)?)"
QUANTITY_RE = re.compile(NUM + r"\s*(" + "|".join(sorted(map(re.escape, UNIT_TO_KG), key=len, reverse=True))
                         + r")(?![\w])")
PRICE_RE = re.compile(NUM + r"\s*(?:dt|tnd|dinars?|د|دينار)(?![\w])")
ACIDITY_RE = re.compile(r"(?:acidit[e]?|7moudha|7mouda|hmoudha|l7moudha|حموضة|الحموضة)\s*[:=]?\s*" + NUM)


# ---------------------------------------------------------------- models
class DarjaInput(BaseModel):
    text: str = Field(min_length=1, max_length=2000, description="Message in Darja (Arabizi, Arabic or mixed)")


class DarjaIntent(BaseModel):
    intent: Intent
    product: str | None = Field(None, description="OLIVE_OIL, DATES or CEREALS")
    quantity_kg: float | None = None
    price_tnd_kg: float | None = None
    acidity_pct: float | None = None
    governorate: str | None = None
    keywords: list[str] = Field(description="The words that decided the intent")
    missing_fields: list[str] = Field(description="What the agent should ask the farmer next")
    confidence: float = Field(ge=0, le=1, description="0.4 for a recognised intent + 0.6 x share of its fields found")
    normalized_text: str


# ---------------------------------------------------------------- helpers
def normalize(text: str) -> str:
    """Lower case, no French accents (é -> e), no Arabic diacritics, single spaces."""
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))  # also removes Arabic harakat
    return re.sub(r"\s+", " ", text).strip()


def _number(raw: str) -> float:
    return float(raw.replace(",", "."))


def _hits(tokens, text, lexicon):
    return sorted({w for w in lexicon["latin"] if w in tokens} | {w for w in lexicon["arabic"] if w in text})


class DarjaDialectParserSkill(BaseAgentSkill):
    name = "darja_dialect_parser"
    description = ("Parse a Tunisian Darja message (Arabizi, Arabic script or mixed with French) about a "
                   "harvest, a price or suspected hoarding into a structured intent with product, quantity, "
                   "price, acidity and governorate.")
    category = "nlp"
    input_model = DarjaInput
    output_model = DarjaIntent

    def execute(self, data: DarjaInput) -> DarjaIntent:
        text = normalize(data.text)
        tokens = set(re.findall(r"[\w']+", text))

        # 1. intent: count keyword hits per intent, break ties by priority
        found = {intent: _hits(tokens, text, lex) for intent, lex in INTENTS.items()}
        best = max(INTENT_PRIORITY, key=lambda i: (len(found[i]), -INTENT_PRIORITY.index(i)))
        intent = best if found[best] else "UNKNOWN"

        # 2. slots
        product = next((p for p, lex in PRODUCTS.items() if _hits(tokens, text, lex)), None)
        governorate = next((canon for word, canon in GOVERNORATES.items()
                            if (word in tokens if word.isascii() else word in text)), None)
        quantity = None
        if m := QUANTITY_RE.search(text):
            quantity = round(_number(m.group(1)) * UNIT_TO_KG[m.group(2)], 1)
        price = _number(m.group(1)) if (m := PRICE_RE.search(text)) else None
        acidity = _number(m.group(1)) if (m := ACIDITY_RE.search(text)) else None

        # 3. what is still missing for this intent, and how sure we are
        values = {"product": product, "quantity_kg": quantity, "price_tnd_kg": price, "governorate": governorate}
        required = REQUIRED_FIELDS.get(intent, [])
        missing = [f for f in required if values[f] is None]
        confidence = 0.0 if intent == "UNKNOWN" else 0.4 + 0.6 * (len(required) - len(missing)) / len(required)

        return DarjaIntent(intent=intent, product=product, quantity_kg=quantity, price_tnd_kg=price,
                           acidity_pct=acidity, governorate=governorate,
                           keywords=found[best] if intent != "UNKNOWN" else [],
                           missing_fields=missing, confidence=round(confidence, 2), normalized_text=text)
