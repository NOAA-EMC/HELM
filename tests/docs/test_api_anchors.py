"""Check that representative generated API links retain useful targets.

Run after scripts/build_docs.py. Tests the rendered site, not checked-in output.
"""

import unittest
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

SITE = Path(__file__).resolve().parents[2] / "site"


class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.anchors = {}
        self.ids = set()
        self.links = []
        self._link = None
        self._heading = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if attrs.get("id"):
            self.ids.add(attrs["id"])
        if tag == "a" and attrs.get("href"):
            self._link = [attrs["href"], ""]
        if tag in {"h1", "h2", "h3", "h4"} and attrs.get("id"):
            self._heading = [attrs["id"], ""]

    def handle_data(self, data):
        if self._link is not None:
            self._link[1] += data
        if self._heading is not None:
            self._heading[1] += data

    def handle_endtag(self, tag):
        if tag == "a" and self._link is not None:
            self.links.append(self._link)
            self._link = None
        if tag in {"h1", "h2", "h3", "h4"} and self._heading is not None:
            self.anchors[self._heading[0]] = self._heading[1]
            self._heading = None


def load(path):
    page = Page()
    page.feed(path.read_text(encoding="utf-8"))
    return page


class ApiAnchors(unittest.TestCase):
    def test_member_links_resolve_to_intended_sections(self):
        cases = [
            (
                "axis/Classes/classaxis_1_1solver_1_1VerticalConservativeRegridder",
                "VerticalConservativeNorm::DestinationMeasure",
                "enum VerticalConservativeNorm",
            ),
            ("logs/Classes/classlogs_1_1Log__Record", "Severity_Level::FATAL", "enum Severity_Level"),
            ("halo/Classes/classhalo_1_1Environment", "detail::Serialized_MPI_Guard", "friend detail::Serialized_MPI_Guard"),
            ("tick/Classes/classtick_1_1Duration", "operator*", "function operator*"),
        ]
        for source, label, expected in cases:
            with self.subTest(source=source, label=label):
                path = SITE / "generated/api" / source / "index.html"
                links = [href for href, text in load(path).links if text.strip() == label and urlsplit(href).fragment]
                self.assertTrue(links, (source, label))
                parsed = urlsplit(links[0])
                target = (path.parent / unquote(parsed.path)).resolve() if parsed.path else path
                if target.is_dir():
                    target /= "index.html"
                target_page = load(target)
                fragment = unquote(parsed.fragment)
                if fragment.startswith("enumvalue-"):
                    self.assertIn(fragment, target_page.ids)
                    self.assertIn(expected, " ".join(target_page.anchors.values()))
                else:
                    self.assertIn(expected, target_page.anchors[fragment])

    def test_enum_value_links_land_on_value_rows(self):
        source = SITE / "generated/api/logs/Classes/classlogs_1_1Log__Record/index.html"
        links = [href for href, text in load(source).links if text.strip() == "Severity_Level::FATAL"]
        self.assertTrue(links)
        for link in links:
            parsed = urlsplit(link)
            self.assertEqual(parsed.fragment, "enumvalue-fatal")
            target = (source.parent / unquote(parsed.path)).resolve()
            if target.is_dir():
                target /= "index.html"
            self.assertIn(parsed.fragment, load(target).ids)


if __name__ == "__main__":
    unittest.main()
