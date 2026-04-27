import unittest
from src.text_cleaner import NLPTextCleaner

class TestNLPTextCleaner(unittest.TestCase):
    def setUp(self):
        self.cleaner = NLPTextCleaner()

    def test_basic_cleaning(self):
        """Test default cleaning behavior including URL removal and lowercasing."""
        text = "Hello! Check this out: https://example.com"
        cleaned = self.cleaner.clean_text(text)
        self.assertEqual(cleaned, "hello! check this out:")

    def test_nepali_preservation(self):
        text = "सहि हो दाई mustang"
        cleaned = self.cleaner.clean_text(text)
        self.assertIn("सहि", cleaned)
        self.assertIn("mustang", cleaned)

    def test_html_removal(self):
        text = "<div>Hello</div>"
        cleaned = self.cleaner.clean_text(text)
        self.assertEqual(cleaned, "hello")

if __name__ == "__main__":
    unittest.main()
