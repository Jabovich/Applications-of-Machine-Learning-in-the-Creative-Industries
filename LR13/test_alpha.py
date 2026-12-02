from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import alpha
import feedback
import search
from test_feedback import copy_demo


class AlphaTests(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory(prefix="lr13 test ")
        self.addCleanup(work.cleanup)
        self.base = Path(work.name)
        self.path = copy_demo(self.base)
        self.cfg = search.validate_config(self.path)
        self.refs = feedback.allowed_refs(self.base, self.cfg)

    def test_open_only_the_requested_allowed_source(self):
        source = alpha.open_source(self.path, "D03", self.cfg, self.refs)
        self.assertEqual(source["source_ref"], "data/sources.md#d03")
        self.assertIn("восстановить", source["excerpt"])
        self.assertNotIn("Установка заготовки", source["excerpt"])
        with self.assertRaisesRegex(search.RequestError, "record_unavailable"):
            alpha.open_source(self.path, "D99", self.cfg, self.refs)

    def test_read_previously_saved_choice_from_a_read_only_sqlite_uri(self):
        with self.assertRaisesRegex(search.RequestError, "selection_unavailable"):
            alpha.read_selection(self.path, 1, self.cfg, self.refs)
        self.assertFalse((self.base / self.cfg["feedback_database"]).exists())
        selected = feedback.handle("submit", BytesIO(b'{"record_id":"D03","action":"select"}'), self.path)
        event_id = selected["event"]["event_id"]
        self.assertEqual(alpha.read_selection(self.path, event_id, self.cfg, self.refs), selected)
        with self.assertRaisesRegex(search.RequestError, "selection_unavailable"):
            alpha.read_selection(self.path, event_id, self.cfg, {})

    def test_simulated_failure_preserves_configuration_and_allowed_catalogue(self):
        files = (self.path, self.base / self.cfg["lexicon"], self.base / self.cfg["access_policy"])
        before = [p.read_bytes() for p in files]
        def request(value, simulate):
            return alpha.search_request(BytesIO(json.dumps({"query": value}).encode()), self.path, simulate)
        reserve = request("недостаточное освещение", True)
        self.assertEqual((reserve["status"], reserve["mode"]), ("fallback", "baseline"))
        self.assertTrue(all(r["document_id"] in self.refs for r in reserve["results"]))
        self.assertEqual(request("закрытыймакет", True)["status"], "no_matches")
        self.assertEqual(request("защитить сварочный участок занавесом", False)["mode"], "lexicon")
        self.assertEqual([p.read_bytes() for p in files], before)
        self.assertEqual([p.name for p in self.base.glob("*.json")], ["config.json"])
