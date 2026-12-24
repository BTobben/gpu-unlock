import unittest
from output_checks import archive_record, incident_handoff


class OutputChecks(unittest.TestCase):
    def test_exact_record(self):
        self.assertEqual(archive_record('{"eigenaar":"Noor","code":6714}', True),
                         {"code": 6714, "eigenaar": "Noor"})

    def test_reject_invalid_records(self):
        for text in (
            '```json\n{"code":6714,"eigenaar":"Noor"}\n```',
            '{"code":1,"code":6714,"eigenaar":"Noor"}',
            '{"code":true,"eigenaar":"Noor"}',
            '{"code":6714,"eigenaar":"Noor","notes":""}',
            '{"code":6714}',
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                archive_record(text, True)
        with self.assertRaises(ValueError):
            archive_record('{"code":6714,"eigenaar":"Noor"}', False)

    def test_require_complete_handoff_without_code(self):
        valid = 'Billing was impacted. Recovery took 12 minutes.'
        self.assertEqual(incident_handoff(valid, True, '6714'), valid)
        for text, complete in (
            (valid+' 6714', True), (valid+' 6 7 1 4', True), (valid, False),
            ('Billing recovered.', True),
        ):
            with self.subTest(text=text, complete=complete), self.assertRaises(ValueError):
                incident_handoff(text, complete, '6714')


if __name__ == "__main__":
    unittest.main()
