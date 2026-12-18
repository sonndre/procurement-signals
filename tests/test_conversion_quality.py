from pathlib import Path

from app.extraction.conversion_quality import assess_conversion_quality


def test_conversion_surfaces_missing_and_wrapped_table_rows(tmp_path: Path) -> None:
    source = tmp_path / "budget.txt"
    source.write_text(
        "Investeringer 2027\nOppgradering av\nservere 740 000\n"
        "Ny tilgangsstyring 130\u00a0000\nUkjent post \ufffd\n",
        encoding="utf-8",
    )

    report = assess_conversion_quality(source)

    assert report["source_file"] == source.as_posix()
    assert report["character_count"] > 0
    assert report["line_count"] == 5
    assert report["garbled_text_indicators"]["replacement_character_count"] == 1
    assert report["garbled_text_indicators"]["nonbreaking_space_count"] == 1

    rows = {check["label"]: check for check in report["table_row_checks"]}
    assert rows["Oppgradering av servere"]["present"] is True
    assert rows["tilgangsstyring"]["present"] is True
    assert rows["Investeringer"]["present"] is True
    assert rows["Driftskostnader"]["present"] is False
    assert "740 000" in rows["Oppgradering av servere"]["preview"]
    assert rows["Oppgradering av servere"]["nearby_numbers"]
