from teleagent_rag.ingestion.pdf_parser import detect_sections


def test_page_number_is_not_section_heading():
    text = """
3.1 Definitions
The gNB-DU hosts RLC, MAC and PHY layers.

10
3GPP TS 38.401 version 17.9.0 Release 17

3.2 Interfaces
The F1 interface connects the CU and DU.
"""

    sections = detect_sections(text)

    section_ids = [
        section["section_id"]
        for section in sections
    ]

    assert section_ids == ["3.1", "3.2"]

def test_valid_section_headings():
    text = """
3 Definitions
Some technical information.

3.1 Architecture
More technical information.

3.1.2 Interfaces
Additional technical information.
"""

    sections = detect_sections(text)

    assert [s["section_id"] for s in sections] == [
        "3", "3.1", "3.1.2"
    ]