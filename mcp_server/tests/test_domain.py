"""Pure business-logic tests (no database, no MCP).
Run: python -m unittest discover -s mcp_server/tests -t .   or   python manage.py test mcp_server"""
import unittest

from mcp_server import domain


class PolicyTests(unittest.TestCase):
    def test_governorate_names_are_normalized(self):
        self.assertEqual(domain.price_policy("Béja")["governorate"], "Beja")
        self.assertEqual(domain.price_policy("SFAX")["tier"], "Priority-A")

    def test_unknown_governorate_gets_national_rules(self):
        policy = domain.price_policy("Atlantis")
        self.assertEqual(policy["max_retail_spread_pct"], 35.0)
        self.assertEqual(policy["tier"], "Standard")

    def test_unknown_product_is_rejected(self):
        with self.assertRaises(ValueError):
            domain.buyers_for("BANANAS")


class FairPriceTests(unittest.TestCase):
    def test_hoarding_price_is_excessive_margin(self):
        r = domain.compute_fair_margin_price("OLIVE_OIL", "Sfax", 14.0, 23.8, acidity_pct=0.6)
        self.assertEqual(r.verdict, "EXCESSIVE_MARGIN")
        self.assertAlmostEqual(r.fair_retail_ceiling_tnd_kg, 18.9)
        self.assertEqual(r.quality_grade, "EXTRA_VIRGIN")

    def test_normal_price_is_fair(self):
        self.assertEqual(domain.compute_fair_margin_price("OLIVE_OIL", "Sfax", 14.0, 18.0).verdict, "FAIR")

    def test_low_farm_gate_price_means_farmer_underpaid(self):
        self.assertEqual(domain.compute_fair_margin_price("DATES", "Kebili", 5.0, 6.0).verdict,
                         "FARMER_UNDERPAID")

    def test_acidity_grades(self):
        self.assertEqual(domain.olive_oil_grade(0.8)[0], "EXTRA_VIRGIN")
        self.assertEqual(domain.olive_oil_grade(1.5)[0], "VIRGIN")
        self.assertEqual(domain.olive_oil_grade(4.0)[0], "LAMPANTE")


class BuyerMatchingTests(unittest.TestCase):
    def test_quantity_is_split_between_best_buyers(self):
        r = domain.match_direct_coop_buyers("OLIVE_OIL", 50000, "Sfax")
        self.assertEqual(r.allocated_kg, 50000)
        self.assertEqual(r.matches[0].buyer_id, "BUY-OIL-01")  # local + best price
        self.assertEqual(sum(m.allocated_kg for m in r.matches), 50000)

    def test_capacity_shortage_is_reported(self):
        r = domain.match_direct_coop_buyers("DATES", 1_000_000, "Kebili")
        self.assertGreater(r.unallocated_kg, 0)

    def test_filters(self):
        r = domain.match_direct_coop_buyers("OLIVE_OIL", 1000, "Sfax", required_certification="organic")
        self.assertEqual([m.buyer_id for m in r.matches], ["BUY-OIL-01"])
        self.assertEqual(domain.match_direct_coop_buyers("OLIVE_OIL", 1000, "Sfax", min_price_tnd_kg=99).matches, [])

    def test_distance(self):
        self.assertEqual(domain.distance_km("Sfax", "sfax"), 0.0)
        self.assertTrue(100 < domain.distance_km("Sfax", "Sousse") < 140)
