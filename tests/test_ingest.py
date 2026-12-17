from dsagent.ingest.chunk import _is_heading, chunk_pages
from dsagent.ingest.parse import Page
from dsagent.tools.at_commands import build_at_index, find_commands_in_text


def test_heading_detection_rejects_table_rows():
    assert _is_heading("4.2 Electrical Characteristics")
    assert _is_heading("AT+CWMODE: Query/Set the Wi-Fi Mode")
    for row in ["84 MHz)", "49 GND", "14 C10 23", "2 MHz"]:
        assert not _is_heading(row)


def test_chunks_keep_their_page():
    pages = [Page("d", 1, "1.1 Overview\n" + "alpha " * 300), Page("d", 2, "beta " * 50)]
    chunks = chunk_pages(pages, kind="datasheet", size=400, overlap=50)
    assert {c.page for c in chunks} == {1, 2}
    assert all("beta" not in c.text for c in chunks if c.page == 1)


def test_at_index_prefers_definition_over_table_of_contents():
    pages = [Page("at", 2, "AT+RESTORE: Restore Factory Default Settings"),
             Page("at", 37, "AT+RESTORE: Restore Factory Default Settings\nExecute Command\nAT+RESTORE")]
    assert build_at_index(pages)["AT+RESTORE"].page == 37


def test_find_commands_in_text():
    assert find_commands_in_text("use at+cwjap then AT+CIPSTART") == ["AT+CIPSTART", "AT+CWJAP"]
