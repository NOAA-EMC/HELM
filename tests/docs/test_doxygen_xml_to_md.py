"""Check that the Doxygen converter preserves contracts and stable output."""

import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import doxygen_xml_to_md as converter  # noqa: E402

MEMBER_XML = """
<memberdef kind="function" id="namespacefoo_1a1">
  <type>void</type>
  <name>configure</name>
  <argsstring>(int value)</argsstring>
  <briefdescription><para>Configure the value.</para></briefdescription>
  <detaileddescription>
    <para>Configure the value.</para>
    <parameterlist kind="param">
      <parameteritem>
        <parameternamelist><parametername>value</parametername></parameternamelist>
        <parameterdescription><para>New value.</para></parameterdescription>
      </parameteritem>
    </parameterlist>
    <parameterlist kind="exception">
      <parameteritem>
        <parameternamelist><parametername>std::invalid_argument</parametername></parameternamelist>
        <parameterdescription><para>Thrown when the value is negative.</para></parameterdescription>
      </parameteritem>
    </parameterlist>
    <simplesect kind="note"><para>Call once per instance.</para></simplesect>
    <simplesect kind="pre"><para>The instance is constructed.</para></simplesect>
    <simplesect kind="post"><para>The value is stored.</para></simplesect>
  </detaileddescription>
</memberdef>
"""


def render_member_xml(xml_text):
    return converter.render_member(ET.fromstring(xml_text), "file.md", {}, set())


class DoxygenContracts(unittest.TestCase):
    def test_throws_and_simplesect_sections_are_rendered(self):
        rendered = "\n".join(render_member_xml(MEMBER_XML))

        self.assertIn("**Throws:**", rendered)
        self.assertIn("`std::invalid_argument`: Thrown when the value is negative.", rendered)
        self.assertIn("**Notes:**", rendered)
        self.assertIn("Call once per instance.", rendered)
        self.assertIn("**Preconditions:**", rendered)
        self.assertIn("**Postconditions:**", rendered)


class CompoundFilenames(unittest.TestCase):
    def test_duplicate_basenames_get_distinct_pages(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for index, compound_id in enumerate(("a_2types_8hpp", "b_2types_8hpp")):
                (root / f"{index}.xml").write_text(
                    f"""
<doxygen>
  <compounddef kind="file" id="{compound_id}">
    <compoundname>types.hpp</compoundname>
  </compounddef>
</doxygen>
""",
                    encoding="utf-8",
                )

            compounds = converter.read_compounds(root)

        self.assertEqual(len(compounds), 2)
        self.assertEqual(len({compound.filename for compound in compounds}), 2)


class MemberTables(unittest.TestCase):
    def test_enum_values_escape_pipes_and_unique_anchors(self):
        member = ET.fromstring(
            """
<memberdef kind="enum" id="namespacefoo_1a2">
  <name>first</name>
  <enumvalue id="e1"><name>None</name>
    <briefdescription><para>A | B</para></briefdescription>
  </enumvalue>
</memberdef>
"""
        )
        duplicate = ET.fromstring(
            """
<memberdef kind="enum" id="namespacefoo_1a3">
  <name>second</name>
  <enumvalue id="e2"><name>None</name>
    <briefdescription><para>C | D</para></briefdescription>
  </enumvalue>
</memberdef>
"""
        )
        used = set()
        first = converter.render_member(member, "file.md", {}, used)
        second = converter.render_member(duplicate, "file.md", {}, used)
        rendered = "\n".join(first + second)

        self.assertIn("A \\| B", rendered)
        self.assertIn("C \\| D", rendered)
        self.assertIn('id="enumvalue-none"', rendered)
        self.assertIn('id="enumvalue-none-2"', rendered)
        row = next(line for line in first if line.startswith("| <a id="))
        # Three columns produce two separators; the escaped description pipe adds none.
        self.assertEqual(row.count(" | "), 2)


class IndexPage(unittest.TestCase):
    def test_title_and_subtitle_apply_to_frontmatter_and_heading(self):
        rendered = converter.render_index([], title="AMIO native API", subtitle="Generated from headers.")

        self.assertIn('title: "AMIO native API"', rendered)
        self.assertIn("# AMIO native API", rendered)
        self.assertIn("Generated from headers.", rendered)


if __name__ == "__main__":
    unittest.main()
