#!/usr/bin/env python3
"""Convert Doxygen XML output into Zensical-ready Markdown reference pages."""

from __future__ import annotations

import argparse
import re
import shutil
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from defusedxml import ElementTree as safe_xml

KINDS = {"module", "class", "struct", "namespace", "file"}
TYPE_KINDS = {"class", "struct"}


@dataclass(frozen=True)
class Target:
    """Link target for a Doxygen compound or member."""

    filename: str
    anchor: str = ""


@dataclass
class Compound:
    """Doxygen compound with its generated page name."""

    compound_id: str
    name: str
    kind: str
    filename: str
    cdef: ET.Element


def clean_text(elem: ET.Element | None) -> str:
    """Extract readable single-line text from a Doxygen XML element."""
    if elem is None:
        return ""
    text = "".join(elem.itertext())
    return re.sub(r"\s+", " ", text).strip()


def escape_inline(text: str) -> str:
    """Escape literal bracketed text so Zensical does not treat it as a link."""
    return re.sub(r"\[([^\[\]\n]+)\]", r"\\[\1\\]", text)


def target_link(refid: str, filename: str, symbols: dict[str, Target]) -> str:
    """Return a Markdown link target for a Doxygen reference ID."""
    target = symbols.get(refid)
    if target is None:
        return ""
    if target.filename == filename:
        return f"#{target.anchor}" if target.anchor else ""
    return f"{target.filename}#{target.anchor}" if target.anchor else target.filename


def render_inline(
    elem: ET.Element | None,
    filename: str,
    symbols: dict[str, Target],
    skip: frozenset[str] = frozenset(),
) -> str:
    """Render XML inline content, converting Doxygen references to links."""
    if elem is None:
        return ""
    parts = [escape_inline(elem.text or "")]
    for child in elem:
        if child.tag in skip:
            pass
        elif child.tag == "ref":
            label = escape_inline(clean_text(child))
            link = target_link(child.attrib.get("refid", ""), filename, symbols)
            parts.append(f"[`{label}`]({link})" if link else label)
        else:
            parts.append(render_inline(child, filename, symbols, skip))
        parts.append(escape_inline(child.tail or ""))
    return re.sub(r"\s+", " ", "".join(parts)).strip()


def render_typed_text(elem: ET.Element | None, filename: str, symbols: dict[str, Target]) -> str:
    """Render a type expression with code spans and links for referenced types."""
    if elem is None:
        return ""

    def text(value: str | None) -> str:
        if not value:
            return ""
        escaped = escape_inline(value).replace("|", "\\|")
        return f"`{escaped}`"

    parts = [text(elem.text)]
    for child in elem:
        if child.tag == "ref":
            label = escape_inline(clean_text(child))
            link = target_link(child.attrib.get("refid", ""), filename, symbols)
            parts.append(f"[`{label}`]({link})" if link else f"`{label}`")
        else:
            parts.append(render_typed_text(child, filename, symbols))
        parts.append(text(child.tail))
    return "".join(parts)


def extract_prose(detailed_elem: ET.Element | None, filename: str, symbols: dict[str, Target]) -> str:
    """Extract narrative paragraphs from detaileddescription, excluding param/return lists."""
    if detailed_elem is None:
        return ""
    paragraphs: list[str] = []
    for para in detailed_elem.findall("para"):
        cleaned = render_inline(para, filename, symbols, frozenset({"parameterlist", "simplesect"}))
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        if cleaned:
            paragraphs.append(cleaned)
    return "\n\n".join(paragraphs)


def parse_param_docs(
    detailed_elem: ET.Element | None,
    filename: str,
    symbols: dict[str, Target],
) -> dict[str, tuple[str, str]]:
    """Parse <parameterlist kind='param'> into {param_name: (direction, description)}."""
    param_docs: dict[str, tuple[str, str]] = {}
    if detailed_elem is None:
        return param_docs

    for plist in detailed_elem.findall(".//parameterlist"):
        if plist.attrib.get("kind") != "param":
            continue
        for item in plist.findall("parameteritem"):
            desc = render_inline(item.find("parameterdescription"), filename, symbols).replace("|", "\\|")
            namelist = item.find("parameternamelist")
            if namelist is None:
                continue
            for pname_elem in namelist.findall("parametername"):
                pname = clean_text(pname_elem)
                direction = pname_elem.attrib.get("direction", "")
                if pname:
                    param_docs[pname] = (direction, desc)
    return param_docs


def parse_return_docs(
    detailed_elem: ET.Element | None,
    filename: str,
    symbols: dict[str, Target],
) -> list[tuple[str, str]]:
    """Parse <simplesect kind='return'> and <parameterlist kind='retval'> entries."""
    returns: list[tuple[str, str]] = []
    if detailed_elem is None:
        return returns

    for ssect in detailed_elem.findall(".//simplesect"):
        if ssect.attrib.get("kind") == "return":
            desc = render_inline(ssect, filename, symbols)
            if desc:
                returns.append(("", desc))

    for plist in detailed_elem.findall(".//parameterlist"):
        if plist.attrib.get("kind") == "retval":
            for item in plist.findall("parameteritem"):
                desc = render_inline(item.find("parameterdescription"), filename, symbols)
                namelist = item.find("parameternamelist")
                if namelist is None:
                    continue
                for pname_elem in namelist.findall("parametername"):
                    val_name = clean_text(pname_elem)
                    if val_name:
                        returns.append((val_name, desc))
    return returns


def parse_exception_docs(
    detailed_elem: ET.Element | None,
    filename: str,
    symbols: dict[str, Target],
) -> list[tuple[str, str]]:
    """Parse <parameterlist kind='exception'> (@throws) into (type, description) pairs."""
    exceptions: list[tuple[str, str]] = []
    if detailed_elem is None:
        return exceptions

    for plist in detailed_elem.findall(".//parameterlist"):
        if plist.attrib.get("kind") != "exception":
            continue
        for item in plist.findall("parameteritem"):
            desc = render_inline(item.find("parameterdescription"), filename, symbols)
            namelist = item.find("parameternamelist")
            if namelist is None:
                continue
            for exception_elem in namelist.findall("parametername"):
                exception_type = clean_text(exception_elem)
                if exception_type or desc:
                    exceptions.append((exception_type, desc))
    return exceptions


SIMPLESECT_SECTIONS = {
    "note": "Notes",
    "warning": "Warnings",
    "pre": "Preconditions",
    "post": "Postconditions",
    "remark": "Remarks",
}


def parse_simplesect_docs(
    detailed_elem: ET.Element | None,
    filename: str,
    symbols: dict[str, Target],
) -> list[tuple[str, list[str]]]:
    """Parse <simplesect> notes, warnings, and pre/post conditions in section order."""
    sections: list[tuple[str, list[str]]] = []
    if detailed_elem is None:
        return sections

    grouped: dict[str, list[str]] = defaultdict(list)
    for ssect in detailed_elem.findall(".//simplesect"):
        title = SIMPLESECT_SECTIONS.get(ssect.attrib.get("kind", ""))
        if title is None:
            continue
        desc = render_inline(ssect, filename, symbols)
        if desc:
            grouped[title].append(desc)
    for title in dict.fromkeys(SIMPLESECT_SECTIONS.values()):
        if grouped[title]:
            sections.append((title, grouped[title]))
    return sections


def safe_slug(name: str) -> str:
    """Convert a symbol/compound name into a filesystem-safe Markdown slug."""
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", name).strip("_")
    return slug.lower() or "unnamed"


def member_anchor(member: ET.Element) -> str:
    """Return a stable anchor for a Doxygen member."""
    identifier = member.attrib.get("id") or safe_slug(clean_text(member.find("name")))
    return "member-" + re.sub(r"[^A-Za-z0-9_-]+", "-", identifier).strip("-")


def referenced_types(member: ET.Element, filename: str, symbols: dict[str, Target]) -> list[tuple[str, str]]:
    """Return unique linked types used in a member signature or parameters."""
    types: list[tuple[str, str]] = []
    seen: set[str] = set()
    for type_elem in member.findall(".//type"):
        for ref in type_elem.iter("ref"):
            label = clean_text(ref)
            link = target_link(ref.attrib.get("refid", ""), filename, symbols)
            if link and label and label not in seen:
                seen.add(label)
                types.append((label, link))
    return types


def unique_anchor(base: str, used_anchors: set[str] | None) -> str:
    """Return a page-unique anchor, suffixing duplicates with a counter."""
    if used_anchors is None:
        return base
    anchor = base
    counter = 2
    while anchor in used_anchors:
        anchor = f"{base}-{counter}"
        counter += 1
    used_anchors.add(anchor)
    return anchor


def render_member(
    member: ET.Element,
    filename: str,
    symbols: dict[str, Target],
    used_anchors: set[str] | None = None,
) -> list[str]:
    """Render a single Doxygen memberdef (function, subroutine, variable) to Markdown."""
    name = clean_text(member.find("name"))
    type_str = clean_text(member.find("type"))
    args_str = clean_text(member.find("argsstring"))
    brief = render_inline(member.find("briefdescription"), filename, symbols)
    detailed_elem = member.find("detaileddescription")
    prose = extract_prose(detailed_elem, filename, symbols)
    param_docs = parse_param_docs(detailed_elem, filename, symbols)
    return_docs = parse_return_docs(detailed_elem, filename, symbols)
    exception_docs = parse_exception_docs(detailed_elem, filename, symbols)
    simplesect_docs = parse_simplesect_docs(detailed_elem, filename, symbols)

    sig = f"{type_str} {name}{args_str}".strip()
    lines = [
        f'<a id="{member_anchor(member)}"></a>',
        "",
        f"### `{name}`",
        "",
        f"```text\n{sig}\n```",
        "",
    ]
    if brief:
        lines.extend([brief, ""])
    if prose and prose != brief:
        lines.extend([prose, ""])

    types = referenced_types(member, filename, symbols)
    if types:
        lines.extend(["**Types:** " + ", ".join(f"[`{label}`]({link})" for label, link in types), ""])

    params = member.findall("param")
    if params:
        has_direction = any(
            param_docs.get(clean_text(p.find("declname")) or clean_text(p.find("defname")), ("", ""))[0] for p in params
        )
        if has_direction:
            lines.extend(
                [
                    "| Parameter | Intent / Dir | Type | Description |",
                    "| :--- | :--- | :--- | :--- |",
                ]
            )
        else:
            lines.extend(
                [
                    "| Parameter | Type | Description |",
                    "| :--- | :--- | :--- |",
                ]
            )

        for p in params:
            p_type = render_typed_text(p.find("type"), filename, symbols) or "—"
            p_name = clean_text(p.find("declname")) or clean_text(p.find("defname"))
            direction, p_desc = param_docs.get(p_name, ("", ""))
            p_name = p_name or "—"
            desc_cell = p_desc if p_desc else "—"
            if has_direction:
                dir_cell = f"`{direction}`" if direction else "—"
                lines.append(f"| `{p_name}` | {dir_cell} | {p_type} | {desc_cell} |")
            else:
                lines.append(f"| `{p_name}` | {p_type} | {desc_cell} |")
        lines.append("")

    if return_docs:
        lines.append("**Returns:**")
        lines.append("")
        for val_name, r_desc in return_docs:
            if val_name:
                lines.append(f"- `{val_name}`: {r_desc}")
            else:
                lines.append(f"- {r_desc}")
        lines.append("")

    if exception_docs:
        lines.append("**Throws:**")
        lines.append("")
        for exception_type, e_desc in exception_docs:
            prefix = f"`{exception_type}`: " if exception_type else ""
            lines.append(f"- {prefix}{e_desc or '—'}")
        lines.append("")

    for title, descriptions in simplesect_docs:
        lines.append(f"**{title}:**")
        lines.append("")
        lines.extend(f"- {description}" for description in descriptions)
        lines.append("")

    enum_values = member.findall("enumvalue")
    if enum_values:
        lines.extend(
            [
                "| Enumerator | Value | Description |",
                "| :--- | :--- | :--- |",
            ]
        )
        for value in enum_values:
            value_name = clean_text(value.find("name"))
            initializer = clean_text(value.find("initializer")).lstrip("= ").replace("|", "\\|")
            value_cell = f"`{initializer}`" if initializer else "—"
            description = render_inline(value.find("briefdescription"), filename, symbols).replace("|", "\\|") or "—"
            anchor = unique_anchor("enumvalue-" + re.sub(r"[^a-z0-9]+", "-", value_name.lower()).strip("-"), used_anchors)
            lines.append(f'| <a id="{anchor}"></a>`{value_name}` | {value_cell} | {description} |')
        lines.append("")

    return lines


def compound_brief(compound: Compound) -> str:
    """Return a compound brief description for index pages."""
    return escape_inline(clean_text(compound.cdef.find("briefdescription")))


def member_category(member: ET.Element, compound_kind: str) -> str:
    """Group members into xarray-style API categories."""
    kind = member.attrib.get("kind", "")
    if kind in {"enum", "typedef", "using", "typealias"}:
        return "Types"
    if kind in {"variable", "property"}:
        return "Attributes" if compound_kind in TYPE_KINDS else "Variables"
    if kind in {"function", "signal", "slot"}:
        return "Methods" if compound_kind in TYPE_KINDS else "Functions"
    if kind == "friend":
        return "Friends"
    if kind == "define":
        return "Macros"
    return "Other"


MEMBER_CATEGORIES = ("Types", "Attributes", "Methods", "Functions", "Variables", "Friends", "Macros", "Other")


def group_members(compound: Compound) -> dict[str, list[ET.Element]]:
    """Group a compound's members by display category, preserving source order."""
    groups: dict[str, list[ET.Element]] = defaultdict(list)
    for section in compound.cdef.findall("sectiondef"):
        for member in section.findall("memberdef"):
            groups[member_category(member, compound.kind)].append(member)
    return groups


def member_label(member: ET.Element) -> str:
    """Return a concise summary label for a member."""
    name = clean_text(member.find("name"))
    if member.attrib.get("kind") in {"function", "signal", "slot"}:
        params = [clean_text(param.find("declname")) or clean_text(param.find("defname")) for param in member.findall("param")]
        name = f"{name}({', '.join(param for param in params if param)})"
    return escape_inline(name).replace("|", "\\|")


def member_brief(member: ET.Element, filename: str, symbols: dict[str, Target]) -> str:
    """Return a member brief description for summary tables."""
    return render_inline(member.find("briefdescription"), filename, symbols).replace("|", "\\|")


def render_summary_table(rows: list[tuple[str, str, str]]) -> list[str]:
    """Render a two-column summary table."""
    lines = ["| Name | Description |", "| :--- | :--- |"]
    for label, link, description in rows:
        lines.append(f"| [`{label}`]({link}) | {description or '—'} |")
    return lines


def render_summary(compound: Compound, compounds: list[Compound], symbols: dict[str, Target]) -> list[str]:
    """Render xarray-style summary tables before the detailed reference."""
    sections: list[tuple[str, list[tuple[str, str, str]]]] = []
    if compound.kind == "namespace":
        prefix = compound.name + "::"
        namespaces = [
            item
            for item in compounds
            if item.kind == "namespace" and item.name.startswith(prefix) and "::" not in item.name[len(prefix) :]
        ]
        types = [item for item in compounds if item.kind in TYPE_KINDS and item.name.rsplit("::", 1)[0] == compound.name]
        if namespaces:
            sections.append(
                (
                    "Namespaces",
                    [(item.name, item.filename, compound_brief(item)) for item in sorted(namespaces, key=lambda entry: entry.name)],
                )
            )
        if types:
            sections.append(
                (
                    "Classes and Structs",
                    [(item.name, item.filename, compound_brief(item)) for item in sorted(types, key=lambda entry: entry.name)],
                )
            )

    groups = group_members(compound)
    for category in MEMBER_CATEGORIES:
        members = groups.get(category)
        if not members:
            continue
        rows = []
        for member in members:
            rows.append(
                (
                    member_label(member),
                    f"#{member_anchor(member)}",
                    member_brief(member, compound.filename, symbols),
                )
            )
        sections.append((category, rows))

    if not sections:
        return []

    lines = ["## API summary", ""]
    for title, rows in sections:
        lines.extend([f"### {title}", ""])
        lines.extend(render_summary_table(rows))
        lines.append("")
    return lines


def render_details(compound: Compound, symbols: dict[str, Target]) -> list[str]:
    """Render grouped detailed member reference below the summary."""
    groups = group_members(compound)

    lines: list[str] = []
    used_anchors: set[str] = set()
    for category in MEMBER_CATEGORIES:
        members = groups.get(category)
        if not members:
            continue
        lines.extend([f"## {category} details", ""])
        for member in members:
            lines.extend(render_member(member, compound.filename, symbols, used_anchors))
    return lines


def read_compounds(xml_dir: Path) -> list[Compound]:
    """Read and normalize all supported Doxygen compounds."""
    compounds: list[Compound] = []
    seen_filenames: set[str] = set()
    for xml_file in sorted(xml_dir.glob("*.xml")):
        if xml_file.name == "index.xml":
            continue
        root = safe_xml.parse(xml_file).getroot()
        cdef = root.find("compounddef")
        if cdef is None:
            continue
        kind = cdef.attrib.get("kind", "compound")
        if kind not in KINDS:
            continue
        name = clean_text(cdef.find("compoundname"))
        if not name:
            continue
        base = f"{kind}_{safe_slug(name)}"
        filename = f"{base}.md"
        if filename in seen_filenames:
            filename = f"{base}_{safe_slug(cdef.attrib.get('id', ''))}.md"
        seen_filenames.add(filename)
        compounds.append(
            Compound(
                compound_id=cdef.attrib.get("id", ""),
                name=name,
                kind=kind,
                filename=filename,
                cdef=cdef,
            )
        )
    return compounds


def build_symbols(compounds: list[Compound]) -> tuple[dict[str, Target], dict[str, Compound]]:
    """Map Doxygen compound and member IDs to their pages and anchors."""
    symbols: dict[str, Target] = {}
    namespaces: dict[str, Compound] = {}
    for compound in compounds:
        symbols[compound.compound_id] = Target(compound.filename)
        if compound.kind == "namespace":
            namespaces[compound.name] = compound
        for member in compound.cdef.iter("memberdef"):
            member_id = member.attrib.get("id")
            if member_id:
                symbols[member_id] = Target(compound.filename, member_anchor(member))
    return symbols, namespaces


def write_compound(
    compound: Compound, out_dir: Path, compounds: list[Compound], symbols: dict[str, Target], namespaces: dict[str, Compound]
) -> None:
    """Write one compound page with links and namespace context."""
    lines = [
        "---",
        f'title: "{compound.name}"',
        "---",
        "",
        f"# `{compound.name}` ({compound.kind})",
        "",
    ]
    brief = render_inline(compound.cdef.find("briefdescription"), compound.filename, symbols)
    if brief:
        lines.extend([brief, ""])
    detailed = extract_prose(compound.cdef.find("detaileddescription"), compound.filename, symbols)
    if detailed and detailed != brief:
        lines.extend([detailed, ""])

    if compound.kind in TYPE_KINDS and "::" in compound.name:
        parent = namespaces.get(compound.name.rsplit("::", 1)[0])
        if parent:
            lines.extend([f"Part of [`{parent.name}`]({parent.filename}).", ""])
    lines.extend(render_summary(compound, compounds, symbols))
    lines.extend(render_details(compound, symbols))

    (out_dir / compound.filename).write_text("\n".join(lines), encoding="utf-8")


def render_index(
    compounds: list[Compound], title: str = "API Reference", subtitle: str = "Auto-generated from Doxygen XML."
) -> str:
    """Render a grouped API hub for namespaces, types, files, and modules."""
    lines = [
        "---",
        f'title: "{title}"',
        "---",
        "",
        f"# {title}",
        "",
        subtitle,
        "",
    ]

    namespaces = sorted((item for item in compounds if item.kind == "namespace"), key=lambda item: item.name)
    if namespaces:
        lines.extend(["## Namespaces", ""])
        for item in namespaces:
            depth = item.name.count("::")
            brief = compound_brief(item)
            suffix = f" — {brief}" if brief else ""
            lines.append(f"{'  ' * depth}- [`{item.name}`]({item.filename}){suffix}")
        lines.append("")

    types = [item for item in compounds if item.kind in TYPE_KINDS]
    if types:
        lines.extend(["## Classes and Structs", ""])
        groups: dict[str, list[Compound]] = defaultdict(list)
        for item in types:
            groups[item.name.rsplit("::", 1)[0] if "::" in item.name else "Global"].append(item)
        for group in sorted(groups):
            lines.extend([f"### `{group}`", ""])
            for item in sorted(groups[group], key=lambda entry: entry.name):
                brief = compound_brief(item)
                suffix = f" — {brief}" if brief else ""
                lines.append(f"- [`{item.name}`]({item.filename}){suffix}")
            lines.append("")

    for title, kind in (("Files", "file"), ("Modules", "module")):
        items = sorted((item for item in compounds if item.kind == kind), key=lambda item: item.name)
        if not items:
            continue
        lines.extend([f"## {title}", ""])
        for item in items:
            brief = compound_brief(item)
            suffix = f" — {brief}" if brief else ""
            lines.append(f"- [`{item.name}`]({item.filename}){suffix}")
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert Doxygen XML to Zensical Markdown.")
    parser.add_argument("--xml-dir", type=Path, required=True, help="Path to Doxygen XML directory")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output Markdown directory")
    parser.add_argument("--clean", action="store_true", help="Remove existing output directory first")
    parser.add_argument("--title", default="API Reference", help="Title and frontmatter for the generated index page")
    parser.add_argument(
        "--subtitle",
        default="Auto-generated from Doxygen XML.",
        help="Subtitle line under the generated index heading",
    )
    args = parser.parse_args()

    if args.clean and args.out_dir.exists():
        shutil.rmtree(args.out_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    compounds = read_compounds(args.xml_dir)
    symbols, namespaces = build_symbols(compounds)
    for compound in compounds:
        write_compound(compound, args.out_dir, compounds, symbols, namespaces)
    (args.out_dir / "index.md").write_text(render_index(compounds, args.title, args.subtitle), encoding="utf-8")
    print(f"Generated {len(compounds)} API pages in {args.out_dir}")


if __name__ == "__main__":
    main()
