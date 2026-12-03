"""Verify local links across the complete rendered documentation site."""

import ast
import re
import unittest
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

import tomllib

SITE = Path(__file__).resolve().parents[2] / "site"


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()
        self.hrefs = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if attrs.get("id"):
            self.ids.add(attrs["id"])
        if tag == "a" and attrs.get("href"):
            self.hrefs.append(attrs["href"])


class SiteLinks(unittest.TestCase):
    def test_axis_python_reference_includes_compiled_bindings(self):
        page = Links()
        content = (SITE / "axis" / "python" / "index.html").read_text(encoding="utf-8")
        page.feed(content)
        self.assertIn("axis.axis_py.make_regular_mesh", page.ids)
        self.assertIn("axis.axis_py.Mesh", page.ids)
        self.assertIn("axis.axis_py.Mesh.n_nodes", page.ids)
        stub = SITE.parent / ".docs-build" / "axis-python" / "axis" / "axis_py.pyi"
        declarations = ast.parse(stub.read_text(encoding="utf-8")).body
        public_names = {
            declaration.name
            for declaration in declarations
            if isinstance(declaration, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and not declaration.name.startswith("_")
        }
        self.assertTrue(public_names, "AXIS stub has no public declarations")
        self.assertFalse({name for name in public_names if f"axis.axis_py.{name}" not in page.ids})
        signature = re.search(r'<h2 id="axis\.axis_py\.make_regular_mesh".*?</h2>', content, re.DOTALL)
        self.assertIsNotNone(signature)
        for parameter in ("ni", "nj", "lon_start", "lat_start", "dlon", "dlat"):
            self.assertIn(f">{parameter}</span>", signature.group())
        overloads = content.split('id="axis.axis_py.generate_weights"', 1)[1].split('class="doc doc-contents', 1)[0]
        self.assertEqual(overloads.count('class="language-python doc-signature highlight"'), 2)

    def test_library_navigation_includes_native_api(self):
        config = tomllib.loads((SITE.parent / "zensical.toml").read_text(encoding="utf-8"))
        library_nav = next(item["Libraries"] for item in config["project"]["nav"] if "Libraries" in item)
        for library in ("amio", "axis", "blend", "conf", "dagr", "halo", "logs", "span", "tick"):
            with self.subTest(library=library):
                sections = next(item[library.upper()] for item in library_nav if library.upper() in item)
                self.assertIn({"Native API": f"generated/api/{library}/index.md"}, sections)

    def test_omd_banner_appears_on_every_page(self):
        pages = list(SITE.rglob("*.html"))
        self.assertTrue(pages, "Build the site before checking its banner")
        for page in pages:
            with self.subTest(page=page.relative_to(SITE)):
                content = page.read_text(encoding="utf-8")
                self.assertIn("homepage-hero-brand-container", content)
                self.assertIn("NWS Office of Modeling and Development (OMD)", content)

    def test_all_rendered_pages_have_valid_local_links(self):
        root = SITE.resolve()
        config = tomllib.loads((root.parent / "zensical.toml").read_text(encoding="utf-8"))
        base_path = urlsplit(config["project"]["site_url"]).path.rstrip("/")
        pages = list(root.rglob("*.html"))
        self.assertTrue(pages, "Build the site before checking its links")
        parsed = {}
        errors = []

        def read_page(path):
            if path not in parsed:
                parser = Links()
                parser.feed(path.read_text(encoding="utf-8"))
                parsed[path] = parser
            return parsed[path]

        for page in pages:
            for href in read_page(page).hrefs:
                url = urlsplit(href)
                if url.scheme or url.netloc or not (url.path or url.fragment):
                    continue
                path = unquote(url.path)
                if path.startswith("/") and base_path:
                    if path == base_path or path.startswith(base_path + "/"):
                        path = path[len(base_path) :] or "/"
                    else:
                        errors.append(f"{page.relative_to(root)}: {href} bypasses the site prefix")
                        continue
                target = (root / path.lstrip("/") if path.startswith("/") else page.parent / path).resolve() if path else page
                if not target.is_relative_to(root):
                    errors.append(f"{page.relative_to(root)}: {href} escapes the site")
                    continue
                if target.is_dir():
                    target /= "index.html"
                if not target.is_file():
                    errors.append(f"{page.relative_to(root)}: {href} has no target")
                elif url.fragment and target.suffix == ".html" and unquote(url.fragment) not in read_page(target).ids:
                    errors.append(f"{page.relative_to(root)}: {href} has no matching anchor")
        self.assertFalse(errors, "\n".join(errors[:50]))


if __name__ == "__main__":
    unittest.main()
