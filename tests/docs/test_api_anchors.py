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
    def test_member_pages_keep_stable_anchors(self):
        cases = [
            ("axis/class_axis_solver_verticalconservativeregridder", {"field", "mask"}),
            ("logs/class_logs_log_record", {"severity", "operator"}),
            ("halo/class_halo_environment", {"detailserialized_mpi_guard"}),
            ("tick/class_tick_duration", {"nanos", "operator-"}),
        ]
        for source, anchors in cases:
            with self.subTest(source=source):
                page = load(SITE / "generated/api" / source / "index.html")
                self.assertFalse(anchors - page.ids, source)

    def test_enum_values_have_stable_anchors(self):
        page = load(SITE / "generated/api/logs/namespace_logs/index.html")
        for value in ("debug", "info", "warning", "error", "fatal"):
            with self.subTest(value=value):
                self.assertIn(f"enumvalue-{value}", page.ids)

    def test_index_groups_api_sections(self):
        page = load(SITE / "generated/api/axis/index.html")
        headings = {value.rstrip("¶") for value in page.anchors.values()}
        for expected in ("Namespaces", "Classes and Structs", "Files"):
            with self.subTest(expected=expected):
                self.assertIn(expected, headings)

    def test_class_pages_include_api_summary_tables(self):
        page = load(SITE / "generated/api/axis/class_axis_solver_weightgenerator/index.html")
        headings = {value.rstrip("¶") for value in page.anchors.values()}
        self.assertIn("API summary", headings)
        self.assertIn("Methods", headings)
        self.assertIn("Methods details", headings)
        links = {text.strip(): href for href, text in page.links}
        self.assertIn("generate(src_mesh, dst_mesh, config)", links)

    def test_namespace_pages_aggregate_owned_types(self):
        page = load(SITE / "generated/api/axis/namespace_axis_solver/index.html")
        links = {text.strip(): href for href, text in page.links}
        self.assertIn("axis::solver::WeightGenerator", links)
        self.assertIn("WeightGenerator", links)

    def test_native_api_indexes_link_generated_pages(self):
        for library in ("amio", "axis", "blend", "conf", "dagr", "halo", "logs", "span", "tick"):
            with self.subTest(library=library):
                index = SITE / "generated/api" / library / "index.html"
                links = [
                    href
                    for href, _ in load(index).links
                    if href
                    and not urlsplit(href).fragment
                    and urlsplit(href)
                    .path.rstrip("/")
                    .rsplit("/", 1)[-1]
                    .startswith(("class_", "struct_", "namespace_", "file_", "module_"))
                ]
                self.assertTrue(links, library)
                for link in links:
                    target = (index.parent / unquote(urlsplit(link).path)).resolve()
                    if target.is_dir():
                        target /= "index.html"
                    self.assertTrue(target.is_file(), (library, link))


if __name__ == "__main__":
    unittest.main()
