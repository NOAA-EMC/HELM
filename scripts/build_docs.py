#!/usr/bin/env python3
"""Build the HELM site and each library's Doxygen reference."""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlsplit

from markdown.extensions.toc import slugify

ROOT = Path(__file__).resolve().parents[1]
LIBRARIES = ("amio", "axis", "blend", "conf", "dagr", "halo", "logs", "span", "tick")


def stage_guides():
    """Expose existing guides without maintaining a second copy of their text."""
    target = ROOT / "docs" / "website" / "generated"
    target.mkdir(parents=True, exist_ok=True)
    sources = [ROOT / "libs" / name / "README.md" for name in LIBRARIES]
    sources += list((ROOT / "libs" / "axis" / "docs").glob("*.md"))
    for source in sources:
        if source.name == "README.md":
            destination = target / source.parent.name / "index.md"
        else:
            destination = target / "axis" / source.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        text = source.read_text(encoding="utf-8")

        def rewrite(match, source=source):
            link = match.group(2)
            if not link or link.startswith(("#", "/")) or urlsplit(link).scheme:
                return match.group(0)
            path, separator, fragment = link.partition("#")
            absolute = (source.parent / path).resolve()
            if not absolute.is_relative_to(ROOT):
                return match.group(0)
            url = "https://github.com/NOAA-EMC/HELM/blob/develop/" + absolute.relative_to(ROOT).as_posix()
            return match.group(1) + url + (separator + fragment if separator else "") + match.group(3)

        text = re.sub(r"(\]\()([^ )]+)(\))", rewrite, text)
        destination.write_text(text, encoding="utf-8")


def main():
    doxygen = shutil.which("doxygen")
    if not doxygen:
        sys.exit("Doxygen is required; install it before building the documentation.")
    doxybook = shutil.which("doxybook2")
    if not doxybook:
        sys.exit("doxybook2 is required; install it before building the documentation.")
    build = ROOT / ".docs-build"
    build.mkdir(exist_ok=True)
    for name in LIBRARIES:
        library = ROOT / "libs" / name
        inputs = [library / "include", library / "fortran"]
        inputs = [path for path in inputs if path.is_dir()]
        if not inputs:
            sys.exit(f"No public source directories found for {name}")
        output = build / name
        if output.exists():
            shutil.rmtree(output)
        output.mkdir()
        config = f'''PROJECT_NAME = "HELM {name.upper()}"
OUTPUT_DIRECTORY = "{output}"
INPUT = {" ".join(f'"{path}"' for path in inputs)}
RECURSIVE = YES
FILE_PATTERNS = *.h *.hpp *.f90 *.F90
EXCLUDE_PATTERNS = */detail/*
GENERATE_HTML = NO
GENERATE_XML = YES
GENERATE_LATEX = NO
EXTRACT_ALL = YES
QUIET = YES
'''
        subprocess.run([doxygen, "-"], input=config, text=True, check=True, cwd=ROOT)
        xml = output / "xml"
        if not (xml / "index.xml").is_file():
            sys.exit(f"Doxygen did not produce XML for {name}")
        api = ROOT / "docs" / "website" / "generated" / "api" / name
        if api.exists():
            shutil.rmtree(api)
        api.mkdir(parents=True)
        subprocess.run([doxybook, "--input", str(xml), "--output", str(api), "--quiet"], check=True, cwd=ROOT)
        # Doxybook links are relative to its output root, even on nested pages.
        # Rewrite those links relative to each Markdown file for Zensical.
        for page in api.rglob("*.md"):
            prefix = os.path.relpath(api, page.parent)

            def fix_link(match, prefix=prefix):
                return match.group(1) + ("" if prefix == "." else prefix + "/") + match.group(2)

            content = page.read_text(encoding="utf-8")
            # Generated metadata is not reliably YAML-escaped; headings contain the same title.
            content = re.sub(r"\A---\n.*?\n---\n", "", content, count=1, flags=re.DOTALL)
            text = re.sub(r"(\]\()((?:Classes|Files|Namespaces|Modules|Pages|Examples)/[^ )]+)", fix_link, content)
            page.write_text(text, encoding="utf-8")
        # Doxybook's anchor syntax differs from Zensical's heading slugs.
        # Keep valid fragments and link to the page when no matching heading exists.
        headings = {}
        aliases = {}
        for page in api.rglob("*.md"):
            counts = {}
            anchors = set()
            heading_aliases = {}
            active_enum = None
            lines = page.read_text(encoding="utf-8").splitlines()
            for line_index, line in enumerate(lines):
                match = re.match(r"^#{1,6}\s+(.+?)\s*#*\s*$", line)
                if match:
                    raw_title = re.sub(r"</?[A-Za-z][^>]*>|`", "", match.group(1))
                    title = raw_title.replace("*", "")
                    slug = slugify(title, "-")
                    number = counts.get(slug, 0)
                    counts[slug] = number + 1
                    anchor = slug if number == 0 else f"{slug}_{number}"
                    anchors.add(anchor)
                    # Doxybook retains punctuation in its fragment names.
                    # Map those names to Zensical's actual heading slugs.
                    doxy_anchor = re.sub(r"\s+", "-", raw_title.strip().lower())
                    active_enum = anchor if raw_title.startswith("enum ") else None
                    heading_aliases.setdefault(doxy_anchor, anchor)
                    heading_aliases.setdefault(re.sub(r"[^a-z0-9]", "", doxy_anchor), anchor)
                    heading_aliases.setdefault(doxy_anchor.replace("_", "-"), anchor)
                    if line.startswith("# "):
                        filename = raw_title.rsplit("/", 1)[-1].lower().replace("_", "-")
                        heading_aliases.setdefault("file-" + filename, anchor)
                        heading_aliases.setdefault("dir-" + filename, anchor)
                        heading_aliases.setdefault("dir-" + raw_title.lower().replace("_", "-"), anchor)
                        heading_aliases.setdefault("page-" + page.stem.lower().replace("_", "-"), anchor)
                elif active_enum:
                    value = re.match(r"^\|\s*([A-Za-z_][A-Za-z_0-9]*)\s*\|", line)
                    if value and value.group(1) not in ("Enumerator",):
                        value_anchor = "enumvalue-" + value.group(1).lower().replace("_", "-")
                        if value_anchor not in anchors:
                            anchors.add(value_anchor)
                            lines[line_index] = line[: value.start(1)] + f'<a id="{value_anchor}"></a>' + line[value.start(1) :]
                        heading_aliases.setdefault(value_anchor, value_anchor)
            page.write_text("\n".join(lines) + "\n", encoding="utf-8")
            headings[page.resolve()] = anchors
            aliases[page.resolve()] = heading_aliases
        for page in api.rglob("*.md"):

            def validate_fragment(match, page=page, headings=headings, aliases=aliases):
                label, link = match.groups()
                parsed = urlsplit(link)
                if parsed.scheme or parsed.netloc or not parsed.fragment:
                    return match.group(0)
                target = (page.parent / parsed.path).resolve() if parsed.path else page.resolve()
                if target in headings and parsed.fragment not in headings[target]:
                    alias = aliases[target].get(parsed.fragment) or aliases[target].get(
                        re.sub(r"[^a-z0-9]", "", parsed.fragment.lower())
                    )
                    if alias:
                        return f"[{label}]({parsed.path}#{alias})"
                    return f"[{label}]({parsed.path or '#'} )".replace(" )", ")")
                return match.group(0)

            content = re.sub(r"\[((?:[^]\n]|\[\])+)\]\(([^ )]+)\)", validate_fragment, page.read_text(encoding="utf-8"))
            # C array notation can otherwise be mistaken for Markdown reference links.
            content = re.sub(r"(?<![\w`])(?:\[[a-zA-Z_][\w:]*\]){2,}(?![\w`(])", lambda m: f"`{m.group()}`", content)
            page.write_text(content, encoding="utf-8")
        indexes = [
            (title, api / f"index_{key}.md")
            for title, key in (
                ("Classes and types", "classes"),
                ("Namespaces and modules", "namespaces"),
                ("Files", "files"),
                ("Groups", "groups"),
                ("Pages", "pages"),
            )
        ]
        links = [f"- [{title}]({path.name})" for title, path in indexes if path.exists()]
        if not links:
            sys.exit(f"Doxybook2 produced no API index for {name}")
        (api / "index.md").write_text(f"# {name.upper()} native API\n\n" + "\n".join(links) + "\n", encoding="utf-8")
    stage_guides()
    subprocess.run([sys.executable, "-m", "zensical", "build", "--clean"], check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
