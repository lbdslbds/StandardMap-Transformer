"""Check the downloadable study without accessing experiment folders or the network."""

import re
import unittest
from pathlib import Path
from urllib.parse import unquote, urlsplit

from scripts.dashboard import render

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs" / "results"


def headings(path):
    return {
        re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-")
        for title in re.findall(r"^#{1,6} (.+)$", path.read_text(encoding="utf-8"), re.MULTILINE)
    }


class PublicationTests(unittest.TestCase):
    def test_dashboard_matches_published_tables_and_current_template(self):
        page = (RESULTS / "study.html").read_text(encoding="utf-8")
        self.assertTrue(page == render(RESULTS), "Update the offline page with scripts.dashboard")
        self.assertNotIn("__DATA__", page)
        self.assertNotIn("__PRIMARY__", page)

    def test_local_links_are_included_in_compact_package(self):
        documents = [
            ROOT / "README.md",
            *(ROOT / "docs").rglob("*.md"),
            *(ROOT / "data").rglob("*.md"),
        ]
        for file in documents:
            markdown = file.read_text(encoding="utf-8")
            for target in re.findall(r"\]\(([^)\n]+)\)", markdown):
                link = urlsplit(target)
                if link.scheme or link.netloc:
                    continue
                with self.subTest(page=file.name, link=target):
                    dest = (file.parent / unquote(link.path)).resolve() if link.path else file
                    self.assertTrue(dest.is_relative_to(ROOT))
                    self.assertNotEqual(dest.relative_to(ROOT).parts[0], "results")
                    self.assertTrue(dest.exists(), f"Missing local link: {target}")
                    if link.fragment and dest.suffix == ".md":
                        self.assertIn(unquote(link.fragment), headings(dest))
