"""SoukTrace business logic, pure Python (no Django, no MCP): easy to unit-test and reuse.

- price policy per governorate (fair-margin rules of Track 8)
- olive-oil quality grade from acidity
- fair-margin price check  (tool: compute_fair_margin_price)
- direct co-op buyer matching (tool: match_direct_coop_buyers)

Outputs are Pydantic v2 models, so the MCP server publishes their JSON schema and
clients (the LangGraph agent in week 3) receive validated, typed data.
"""
import json
import math
import unicodedata
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, Field

DATA_DIR = Path(__file__).resolve().parent / "data"
PRODUCTS = ("OLIVE_OIL", "DATES", "CEREALS")

# Approximate governorate centres (lat, lon) - enough to rank buyers by distance.
GOVERNORATE_COORDS = {
    "tunis": (36.80, 10.18), "ariana": (36.86, 10.19), "ben arous": (36.75, 10.22),
    "manouba": (36.81, 10.10), "nabeul": (36.45, 10.74), "zaghouan": (36.40, 10.14),
    "bizerte": (37.27, 9.87), "beja": (36.73, 9.18), "jendouba": (36.50, 8.78),
    "kef": (36.17, 8.70), "siliana": (36.08, 9.37), "sousse": (35.83, 10.64),
    "monastir": (35.77, 10.83), "mahdia": (35.50, 11.06), "sfax": (34.74, 10.76),
    "kairouan": (35.68, 10.10), "kasserine": (35.17, 8.83), "sidi bouzid": (35.04, 9.48),
    "gabes": (33.88, 10.10), "medenine": (33.35, 10.50), "tataouine": (32.93, 10.45),
    "gafsa": (34.43, 8.78), "tozeur": (33.92, 8.13), "kebili": (33.70, 8.97),
}

# IOC free-acidity classes for olive oil -> price factor vs extra virgin (illustrative)
OLIVE_OIL_GRADES = [  # (max acidity %, grade, price factor)
    (0.8, "EXTRA_VIRGIN", 1.00),
    (2.0, "VIRGIN", 0.85),
    (3.3, "ORDINARY_VIRGIN", 0.70),
    (math.inf, "LAMPANTE", 0.50),
]


# ---------------------------------------------------------------- helpers
def normalize_governorate(name: str) -> str:
    """'Béja', 'BEJA', 'sidi_bouzid' -> 'beja', 'sidi bouzid'."""
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return plain.replace("_", " ").replace("-", " ").strip().lower()


def normalize_product(product: str) -> str:
    p = product.strip().upper().replace(" ", "_").replace("-", "_")
    if p not in PRODUCTS:
        raise ValueError(f"Unknown product '{product}'. Expected one of {', '.join(PRODUCTS)}.")
    return p


def distance_km(gov_a: str, gov_b: str) -> float:
    a, b = GOVERNORATE_COORDS.get(normalize_governorate(gov_a)), GOVERNORATE_COORDS.get(normalize_governorate(gov_b))
    if a is None or b is None:
        return 300.0  # unknown governorate: treated as far away, never crashes
    lat1, lon1, lat2, lon2 = map(math.radians, (*a, *b))
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return round(2 * 6371 * math.asin(math.sqrt(h)), 1)  # haversine


@lru_cache
def _load(name):
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


# ---------------------------------------------------------------- resource: price policy
def price_policy(governorate: str) -> dict:
    data = _load("price_policy.json")
    national = data["national"]
    match = next((v | {"governorate": k} for k, v in data["governorates"].items()
                  if normalize_governorate(k) == normalize_governorate(governorate)), None)
    local = match or {"governorate": governorate, "main_products": [], "tier": "Standard"}
    return {
        **local,
        "max_retail_spread_pct": national["max_retail_spread_pct"],
        "price_spike_alert_pct": national["price_spike_alert_pct"],
        "max_holding_days": national["max_holding_days"],
        "reference_farm_gate_price_tnd_kg": national["reference_farm_gate_price_tnd_kg"],
        "source": data["_note"],
    }


def buyers_for(product: str) -> list[dict]:
    p = normalize_product(product)
    return [b for b in _load("buyers.json")["buyers"] if b["product"] == p]


def olive_oil_grade(acidity_pct: float) -> tuple[str, float]:
    return next((g, f) for limit, g, f in OLIVE_OIL_GRADES if acidity_pct <= limit)


# ---------------------------------------------------------------- tool 1: fair margin
class FairPriceResult(BaseModel):
    product: str
    governorate: str
    quality_grade: str = Field(description="Olive-oil grade from acidity, or STANDARD")
    farm_gate_price_tnd_kg: float
    retail_price_tnd_kg: float
    fair_retail_ceiling_tnd_kg: float = Field(description="farm-gate price x (1 + max spread)")
    retail_spread_pct: float = Field(description="(retail - farm gate) / farm gate x 100")
    farmer_share_pct: float = Field(description="farm-gate price / retail price x 100")
    verdict: str = Field(description="FAIR, EXCESSIVE_MARGIN or FARMER_UNDERPAID")
    recommended_retail_price_tnd_kg: float
    explanation: str


def compute_fair_margin_price(product: str, governorate: str, farm_gate_price: float,
                              retail_price: float, acidity_pct: float | None = None) -> FairPriceResult:
    p = normalize_product(product)
    if farm_gate_price <= 0 or retail_price <= 0:
        raise ValueError("Prices must be positive (TND/kg).")
    policy = price_policy(governorate)
    max_spread = policy["max_retail_spread_pct"] / 100
    reference = policy["reference_farm_gate_price_tnd_kg"][p]

    grade, factor = "STANDARD", 1.0
    if p == "OLIVE_OIL" and acidity_pct is not None:
        grade, factor = olive_oil_grade(acidity_pct)

    ceiling = farm_gate_price * (1 + max_spread)
    spread = (retail_price - farm_gate_price) / farm_gate_price
    fair_farm_gate = reference * factor  # what the farmer should get for this quality
    if spread > max_spread:
        verdict = "EXCESSIVE_MARGIN"
        why = (f"Retail is {spread:.0%} above farm gate, above the {max_spread:.0%} fair-margin limit: "
               f"intermediaries keep {retail_price - ceiling:.2f} TND/kg too much.")
    elif farm_gate_price < 0.9 * fair_farm_gate:
        verdict = "FARMER_UNDERPAID"
        why = (f"Farm-gate price {farm_gate_price:.2f} is more than 10% below the reference "
               f"{fair_farm_gate:.2f} TND/kg for {grade} quality.")
    else:
        verdict = "FAIR"
        why = f"Spread {spread:.0%} is within the {max_spread:.0%} limit."

    return FairPriceResult(
        product=p, governorate=policy["governorate"], quality_grade=grade,
        farm_gate_price_tnd_kg=round(farm_gate_price, 3), retail_price_tnd_kg=round(retail_price, 3),
        fair_retail_ceiling_tnd_kg=round(ceiling, 3), retail_spread_pct=round(spread * 100, 1),
        farmer_share_pct=round(farm_gate_price / retail_price * 100, 1), verdict=verdict,
        recommended_retail_price_tnd_kg=round(min(retail_price, ceiling), 3), explanation=why)


# ---------------------------------------------------------------- tool 2: buyer matching
class BuyerMatch(BaseModel):
    buyer_id: str
    name: str
    governorate: str
    distance_km: float
    offered_price_tnd_kg: float
    allocated_kg: float = Field(description="Quantity proposed to this buyer")
    expected_revenue_tnd: float
    score: float = Field(description="0-1 ranking score (price 50%, distance 30%, capacity 20%)")


class BuyerMatchResult(BaseModel):
    product: str
    seller_governorate: str
    requested_kg: float
    allocated_kg: float
    unallocated_kg: float
    average_price_tnd_kg: float | None
    matches: list[BuyerMatch]


def match_direct_coop_buyers(product: str, quantity_kg: float, governorate: str,
                             min_price_tnd_kg: float | None = None,
                             required_certification: str | None = None,
                             max_buyers: int = 3) -> BuyerMatchResult:
    """Rank buyers, then fill the quantity greedily from the best one (no middleman)."""
    if quantity_kg <= 0:
        raise ValueError("quantity_kg must be positive.")
    p = normalize_product(product)
    candidates = [b for b in buyers_for(p)
                  if (min_price_tnd_kg is None or b["offered_price_tnd_kg"] >= min_price_tnd_kg)
                  and (required_certification is None or required_certification.upper() in b["certifications"])]

    scored = []
    if candidates:
        prices = [b["offered_price_tnd_kg"] for b in candidates]
        lo, hi = min(prices), max(prices)
        for b in candidates:
            dist = distance_km(governorate, b["governorate"])
            price_part = 1.0 if hi == lo else (b["offered_price_tnd_kg"] - lo) / (hi - lo)
            distance_part = max(0.0, 1 - dist / 600)          # 600 km ~ north-south of Tunisia
            capacity_part = min(1.0, b["capacity_kg"] / quantity_kg)
            score = 0.5 * price_part + 0.3 * distance_part + 0.2 * capacity_part
            scored.append((round(score, 3), dist, b))
    scored.sort(key=lambda t: t[0], reverse=True)

    remaining, matches = float(quantity_kg), []
    for score, dist, b in scored[:max_buyers]:
        if remaining <= 0:
            break
        take = min(remaining, b["capacity_kg"])
        remaining -= take
        matches.append(BuyerMatch(
            buyer_id=b["id"], name=b["name"], governorate=b["governorate"], distance_km=dist,
            offered_price_tnd_kg=b["offered_price_tnd_kg"], allocated_kg=take,
            expected_revenue_tnd=round(take * b["offered_price_tnd_kg"], 2), score=score))

    allocated = quantity_kg - remaining
    revenue = sum(m.expected_revenue_tnd for m in matches)
    return BuyerMatchResult(
        product=p, seller_governorate=governorate, requested_kg=quantity_kg,
        allocated_kg=allocated, unallocated_kg=remaining,
        average_price_tnd_kg=round(revenue / allocated, 3) if allocated else None, matches=matches)
