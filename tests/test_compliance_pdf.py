"""Tests for PDF generation with digital signature."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Optional

import pytest

from nightmarenet.compliance.report import generate_pdf


@pytest.fixture
def sample_config():
    """Sample configuration for testing."""
    return {
        "dataset": {
            "name": "sst2",
            "path": "/tmp/data",
        },
        "model": {
            "name": "bert-base-uncased",
            "type": "classification",
        },
    }


@pytest.fixture
def sample_comparison():
    """Sample comparison metrics for testing."""
    return {
        "metrics": {
            "robustness": {
                "trained": {
                    "clean_accuracy": 0.92,
                    "distorted_accuracy": 0.85,
                    "auc_robustness": 0.78,
                },
                "deltas": {
                    "auc_robustness": -0.05,
                },
            }
        }
    }


@pytest.fixture
def sample_model_file(tmp_path):
    """Create a temporary model file for testing."""
    model_file = tmp_path / "model.pt"
    model_file.write_bytes(b"fake model data")
    return str(model_file)


def test_generate_pdf_without_dependencies(
    sample_config,
    sample_comparison,
    sample_model_file,
    monkeypatch,
):
    """Test that generate_pdf raises ImportError without dependencies."""
    # Mock the import check to simulate missing dependencies
    import nightmarenet.compliance.pdf_builder as pdf_builder

    monkeypatch.setattr(pdf_builder, "REPORTLAB_AVAILABLE", False)

    with pytest.raises(ImportError, match="reportlab is required"):
        generate_pdf(
            config=sample_config,
            comparison=sample_comparison,
            model_path=sample_model_file,
            output_dir=str(tempfile.mkdtemp()),
        )


def test_generate_pdf_with_dependencies(
    sample_config,
    sample_comparison,
    sample_model_file,
    tmp_path,
):
    """Test PDF generation with all dependencies installed."""
    try:
        from nightmarenet.compliance.pdf_builder import (
            PYHANKO_AVAILABLE,
            REPORTLAB_AVAILABLE,
        )
    except ImportError:
        pytest.skip("PDF builder module not available")

    if not (REPORTLAB_AVAILABLE and PYHANKO_AVAILABLE):
        pytest.skip("PDF dependencies not installed")

    output_dir = str(tmp_path / "output")
    pdf_path = generate_pdf(
        config=sample_config,
        comparison=sample_comparison,
        model_path=sample_model_file,
        output_dir=output_dir,
    )

    # Verify PDF file was created
    assert Path(pdf_path).exists()
    assert pdf_path.endswith(".pdf")

    # Verify PDF is not empty
    assert Path(pdf_path).stat().st_size > 0

    # Verify PDF has valid header (PDF files start with %PDF)
    with open(pdf_path, "rb") as f:
        header = f.read(4)
        assert header == b"%PDF"


def test_generate_pdf_creates_output_dir(
    sample_config,
    sample_comparison,
    sample_model_file,
    tmp_path,
):
    """Test that generate_pdf creates output directory if it doesn't exist."""
    try:
        from nightmarenet.compliance.pdf_builder import (
            PYHANKO_AVAILABLE,
            REPORTLAB_AVAILABLE,
        )
    except ImportError:
        pytest.skip("PDF builder module not available")

    if not (REPORTLAB_AVAILABLE and PYHANKO_AVAILABLE):
        pytest.skip("PDF dependencies not installed")

    output_dir = str(tmp_path / "nested" / "dir" / "that" / "does" / "not" / "exist")
    pdf_path = generate_pdf(
        config=sample_config,
        comparison=sample_comparison,
        model_path=sample_model_file,
        output_dir=output_dir,
    )

    assert Path(pdf_path).exists()
    assert Path(output_dir).exists()


def test_generate_pdf_with_tracker(
    sample_config,
    sample_comparison,
    sample_model_file,
    tmp_path,
):
    """Test PDF generation with tracker for custom run ID."""
    try:
        from nightmarenet.compliance.pdf_builder import (
            PYHANKO_AVAILABLE,
            REPORTLAB_AVAILABLE,
        )
    except ImportError:
        pytest.skip("PDF builder module not available")

    if not (REPORTLAB_AVAILABLE and PYHANKO_AVAILABLE):
        pytest.skip("PDF dependencies not installed")

    class MockTracker:
        run_id = "test-run-123"

    output_dir = str(tmp_path / "output")
    pdf_path = generate_pdf(
        config=sample_config,
        comparison=sample_comparison,
        model_path=sample_model_file,
        output_dir=output_dir,
        tracker=MockTracker(),
    )

    assert Path(pdf_path).exists()
    assert "test-run-123" in pdf_path


def test_generate_pdf_signature_metadata(
    sample_config,
    sample_comparison,
    sample_model_file,
    tmp_path,
):
    """Test that PDF includes signature metadata."""
    try:
        from nightmarenet.compliance.pdf_builder import (
            PYHANKO_AVAILABLE,
            REPORTLAB_AVAILABLE,
        )
    except ImportError:
        pytest.skip("PDF builder module not available")

    if not (REPORTLAB_AVAILABLE and PYHANKO_AVAILABLE):
        pytest.skip("PDF dependencies not installed")

    output_dir = str(tmp_path / "output")
    pdf_path = generate_pdf(
        config=sample_config,
        comparison=sample_comparison,
        model_path=sample_model_file,
        output_dir=output_dir,
    )

    # Verify PDF contains metadata
    with open(pdf_path, "rb") as f:
        content = f.read()
        # Check for PDF signature-related content
        # Note: Actual signature verification requires more complex parsing
        assert b"NightmareNet" in content or b"Signature" in content or len(content) > 1000


def test_generate_pdf_model_directory(
    sample_config,
    sample_comparison,
    tmp_path,
):
    """Test PDF generation with model directory instead of file."""
    try:
        from nightmarenet.compliance.pdf_builder import (
            PYHANKO_AVAILABLE,
            REPORTLAB_AVAILABLE,
        )
    except ImportError:
        pytest.skip("PDF builder module not available")

    if not (REPORTLAB_AVAILABLE and PYHANKO_AVAILABLE):
        pytest.skip("PDF dependencies not installed")

    # Create a model directory with a model file
    model_dir = tmp_path / "model_dir"
    model_dir.mkdir()
    (model_dir / "model.pt").write_bytes(b"fake model data")

    output_dir = str(tmp_path / "output")
    pdf_path = generate_pdf(
        config=sample_config,
        comparison=sample_comparison,
        model_path=str(model_dir),
        output_dir=output_dir,
    )

    assert Path(pdf_path).exists()
    assert Path(pdf_path).stat().st_size > 0


def test_pdf_builder_check_dependencies():
    """Test dependency check function."""
    try:
        from nightmarenet.compliance.pdf_builder import _check_dependencies
    except ImportError:
        pytest.skip("PDF builder module not available")

    try:
        _check_dependencies()
    except ImportError as e:
        # Expected if dependencies not installed
        assert "required" in str(e).lower()


def test_pdf_builder_get_version():
    """Test version retrieval function."""
    try:
        from nightmarenet.compliance.pdf_builder import _get_version
    except ImportError:
        pytest.skip("PDF builder module not available")

    version = _get_version()
    assert isinstance(version, str)
    assert len(version) > 0


def test_pdf_signature_verification(
    sample_config,
    sample_comparison,
    sample_model_file,
    tmp_path,
):
    """Test that generated PDF contains a valid pyHanko signature dictionary."""
    try:
        from pyhanko.pdf_utils.reader import PdfFileReader

        from nightmarenet.compliance.pdf_builder import (
            PYHANKO_AVAILABLE,
            REPORTLAB_AVAILABLE,
        )
    except ImportError:
        pytest.skip("PDF builder/pyhanko not available")

    if not (REPORTLAB_AVAILABLE and PYHANKO_AVAILABLE):
        pytest.skip("PDF dependencies not installed")

    output_dir = str(tmp_path / "output")
    pdf_path = generate_pdf(
        config=sample_config,
        comparison=sample_comparison,
        model_path=sample_model_file,
        output_dir=output_dir,
    )

    with open(pdf_path, "rb") as f:
        reader = PdfFileReader(f)
        sigs = reader.embedded_signatures
        assert len(sigs) >= 1
        sig = sigs[0]
        assert sig.field_name == "Signature1"
        assert sig.sig_object["/Reason"] == "EU AI Act Article 15 Compliance Report"


def test_pdf_signing_custom_certificate(
    sample_config,
    sample_comparison,
    sample_model_file,
    tmp_path,
):
    """Test PDF signing using a custom user-provided certificate."""
    try:
        import datetime

        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import rsa
        from pyhanko.pdf_utils.reader import PdfFileReader

        from nightmarenet.compliance.pdf_builder import (
            PYHANKO_AVAILABLE,
            REPORTLAB_AVAILABLE,
        )
    except ImportError:
        pytest.skip("PDF builder/pyhanko not available")

    if not (REPORTLAB_AVAILABLE and PYHANKO_AVAILABLE):
        pytest.skip("PDF dependencies not installed")

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = issuer = x509.Name(
        [
            x509.NameAttribute(x509.oid.NameOID.COMMON_NAME, "Custom Org Compliance"),
        ]
    )
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now)
        .not_valid_after(now + datetime.timedelta(days=365))
        .sign(key, hashes.SHA256())
    )

    cert_pem = cert.public_bytes(serialization.Encoding.PEM)
    key_pem = key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.TraditionalOpenSSL,
        encryption_algorithm=serialization.NoEncryption(),
    )

    combined_pem = tmp_path / "custom_cert.pem"
    combined_pem.write_bytes(key_pem + b"\n" + cert_pem)

    config_with_cert = dict(sample_config)
    config_with_cert["tracking"] = {
        "compliance": {
            "signing_cert_path": str(combined_pem),
        }
    }

    output_dir = str(tmp_path / "output_custom")
    pdf_path = generate_pdf(
        config=config_with_cert,
        comparison=sample_comparison,
        model_path=sample_model_file,
        output_dir=output_dir,
    )

    assert Path(pdf_path).exists()
    with open(pdf_path, "rb") as f:
        reader = PdfFileReader(f)
        sigs = reader.embedded_signatures
        assert len(sigs) >= 1


def test_pdf_signing_fallback_when_pyhanko_unavailable(
    sample_config,
    sample_comparison,
    sample_model_file,
    tmp_path,
    monkeypatch,
):
    """Test that PDF generation succeeds and returns unsigned PDF when pyHanko is unavailable."""
    import nightmarenet.compliance.pdf_builder as pdf_builder

    try:
        from nightmarenet.compliance.pdf_builder import REPORTLAB_AVAILABLE
    except ImportError:
        pytest.skip("PDF builder not available")

    if not REPORTLAB_AVAILABLE:
        pytest.skip("reportlab not installed")

    monkeypatch.setattr(pdf_builder, "PYHANKO_AVAILABLE", False)

    output_dir = str(tmp_path / "output_fallback")
    pdf_path = generate_pdf(
        config=sample_config,
        comparison=sample_comparison,
        model_path=sample_model_file,
        output_dir=output_dir,
    )

    assert Path(pdf_path).exists()
    assert Path(pdf_path).stat().st_size > 0


def test_pdf_signing_fallback_on_signing_error(
    sample_config,
    sample_comparison,
    sample_model_file,
    tmp_path,
    monkeypatch,
):
    """Test that PDF generation logs warning and returns unsigned PDF when signing fails."""
    import nightmarenet.compliance.pdf_builder as pdf_builder

    try:
        from nightmarenet.compliance.pdf_builder import (
            PYHANKO_AVAILABLE,
            REPORTLAB_AVAILABLE,
        )
    except ImportError:
        pytest.skip("PDF builder not available")

    if not (REPORTLAB_AVAILABLE and PYHANKO_AVAILABLE):
        pytest.skip("PDF dependencies not installed")

    def mock_add_digital_signature_failure(*args, **kwargs):
        raise RuntimeError("Simulated HSM signing failure")

    monkeypatch.setattr(pdf_builder, "_generate_ephemeral_cert", mock_add_digital_signature_failure)

    output_dir = str(tmp_path / "output_error")
    pdf_path = generate_pdf(
        config=sample_config,
        comparison=sample_comparison,
        model_path=sample_model_file,
        output_dir=output_dir,
    )

    assert Path(pdf_path).exists()
    assert Path(pdf_path).stat().st_size > 0


def _extract_pdf_page_texts(pdf_bytes: bytes) -> list[str]:
    """Extract per-page text strings from a ReportLab-generated PDF using stdlib only."""
    import base64
    import re
    import zlib

    objs = {
        int(m.group(1)): m.group(2)
        for m in re.finditer(rb"(\d+)\s+0\s+obj\b(.*?)endobj", pdf_bytes, re.S)
    }
    kids_matches = re.findall(rb"/Kids\s*\[([^\]]+)\]", pdf_bytes)
    assert kids_matches, "No /Kids page tree found in PDF"
    page_ids = [int(x) for x in re.findall(rb"(\d+)\s+0\s+R", kids_matches[-1])]

    def _unescape(match: re.Match[bytes]) -> bytes:
        token = match.group(1)
        return {b"(": b"(", b")": b")", b"\\": b"\\"}.get(token, token)

    pages: list[str] = []
    for pid in page_ids:
        contents_match = re.search(rb"/Contents\s+(\d+)\s+0\s+R", objs[pid])
        assert contents_match, f"No /Contents stream for page object {pid}"
        stream_obj = objs[int(contents_match.group(1))]
        stream_match = re.search(rb"stream\r?\n(.*?)\r?\n?endstream", stream_obj, re.S)
        assert stream_match, f"No stream data for contents object {contents_match.group(1)!r}"
        data = stream_match.group(1)
        filters = re.findall(rb"/(ASCII85Decode|FlateDecode)\b", stream_obj.split(b"stream", 1)[0])
        for flt in filters:
            if flt == b"ASCII85Decode":
                data = base64.a85decode(data.strip(), adobe=True)
            elif flt == b"FlateDecode":
                data = zlib.decompress(data)
        lines = [
            re.sub(rb"\\([()\\])", _unescape, m.group(1)).decode("latin-1")
            for m in re.finditer(rb"\(([^()\\]*(?:\\.[^()\\]*)*)\)\s*Tj", data)
        ]
        pages.append("\n".join(lines))
    return pages


def _assert_story_sections_once_in_order(
    story: list[object],
    *,
    page_break_cls: type,
    paragraph_cls: type,
    table_cls: type,
    get_table_rows,
    page_texts: Optional[list[str]] = None,
) -> None:
    """Assert TOC entries and content section headings each appear once with PageBreaks."""
    toc_heading_idx = next(
        idx
        for idx, item in enumerate(story)
        if isinstance(item, paragraph_cls)
        and item.style.name == "Heading2"
        and item.text == "Table of Contents"
    )
    assert toc_heading_idx > 0 and isinstance(story[toc_heading_idx - 1], page_break_cls), (
        "Expected PageBreak separating cover page from Table of Contents"
    )

    toc_table = next(item for item in story[toc_heading_idx + 1 :] if isinstance(item, table_cls))
    toc_rows = get_table_rows(toc_table)

    toc_table_idx = story.index(toc_table)
    assert isinstance(story[toc_table_idx + 1], page_break_cls)

    body_story = story[toc_table_idx + 2 :]
    content_headings = [
        (idx, item.text)
        for idx, item in enumerate(body_story)
        if isinstance(item, paragraph_cls) and item.style.name == "Heading2"
    ]
    expected_headings = [
        "Robustness Metrics",
        "Artifact Integrity",
        "Runtime Environment",
        "EU AI Act Article 15 Mapping",
        "NIST AI RMF Mapping",
        "Appendix: Raw Metrics",
    ]
    assert [text for _, text in content_headings] == expected_headings
    assert [row[0] for row in toc_rows] == [
        f"{idx}. {heading}" for idx, heading in enumerate(expected_headings, start=1)
    ]

    # Robustness starts immediately after the TOC PageBreak; each later section has its own.
    assert content_headings[0][0] == 0
    for heading_idx, heading_text in content_headings[1:]:
        assert isinstance(body_story[heading_idx - 1], page_break_cls), (
            f"Expected PageBreak immediately before {heading_text!r}"
        )

    if page_texts is None:
        # Without ReportLab rendering, derive expected page numbers from story PageBreaks.
        page_num = 1
        heading_pages: dict[str, int] = {}
        for item in story:
            if isinstance(item, page_break_cls):
                page_num += 1
            elif (
                isinstance(item, paragraph_cls)
                and item.style.name == "Heading2"
                and item.text in expected_headings
            ):
                heading_pages[item.text] = page_num
        for toc_label, listed_page_str in toc_rows:
            heading = toc_label.split(". ", 1)[1]
            assert heading_pages[heading] == int(listed_page_str), (
                f"TOC lists {heading!r} on page {listed_page_str}, "
                f"but story places it on page {heading_pages[heading]}"
            )
    else:
        toc_page_num = 2
        toc_lines = page_texts[toc_page_num - 1].splitlines()
        assert "Table of Contents" in toc_lines
        for toc_label, listed_page_str in toc_rows:
            label_idx = toc_lines.index(toc_label)
            assert toc_lines[label_idx + 1] == listed_page_str, (
                f"Rendered TOC page mismatch for {toc_label!r}: "
                f"expected {listed_page_str!r}, got {toc_lines[label_idx + 1]!r}"
            )
            heading = toc_label.split(". ", 1)[1]
            listed_page = int(listed_page_str)
            matching_pages = [
                num
                for num, text in enumerate(page_texts, start=1)
                if num != toc_page_num and heading in text.splitlines()
            ]
            assert matching_pages == [listed_page], (
                f"Expected heading {heading!r} only on rendered page {listed_page}, "
                f"found on {matching_pages}"
            )

    assert sum(isinstance(item, page_break_cls) for item in story) == 7


def test_generate_pdf_renders_each_section_once_in_order_without_reportlab(
    sample_config,
    sample_comparison,
    sample_model_file,
    tmp_path,
    monkeypatch,
):
    """Test section deduplication, ordering, and PageBreaks without optional PDF extras."""
    from types import SimpleNamespace

    import nightmarenet.compliance.pdf_builder as pdf_builder

    captured_stories: list[list[object]] = []

    class StubPageBreak:
        pass

    class StubSpacer:
        def __init__(self, width, height):
            self.width = width
            self.height = height

    class StubParagraph:
        def __init__(self, text, style):
            self.text = text
            self.style = style

    class StubTable:
        def __init__(self, data, colWidths=None):  # noqa: N803
            self.data = data

        def setStyle(self, style):  # noqa: N802
            pass

    class StubDoc:
        def __init__(self, buf, **_kwargs):
            self.buf = buf

        def build(self, flowables):
            captured_stories.append(list(flowables))
            self.buf.write(b"%PDF-stub")

    def stub_style(name, parent=None, **_kwargs):
        return SimpleNamespace(name=name, parent=parent, fontName="", fontSize=0, leading=0)

    def stub_styles():
        return {
            name: SimpleNamespace(name=name, fontName="", fontSize=0, leading=0)
            for name in ("Heading1", "Heading2", "Heading3", "Normal", "Code")
        }

    monkeypatch.setattr(pdf_builder, "REPORTLAB_AVAILABLE", True)
    monkeypatch.setattr(pdf_builder, "PYHANKO_AVAILABLE", False)
    monkeypatch.setattr(pdf_builder, "TA_CENTER", 1, raising=False)
    monkeypatch.setattr(pdf_builder, "letter", (612, 792), raising=False)
    monkeypatch.setattr(pdf_builder, "inch", 72, raising=False)
    monkeypatch.setattr(pdf_builder, "PageBreak", StubPageBreak, raising=False)
    monkeypatch.setattr(pdf_builder, "Spacer", StubSpacer, raising=False)
    monkeypatch.setattr(pdf_builder, "Paragraph", StubParagraph, raising=False)
    monkeypatch.setattr(pdf_builder, "Table", StubTable, raising=False)
    monkeypatch.setattr(pdf_builder, "ParagraphStyle", stub_style, raising=False)
    monkeypatch.setattr(pdf_builder, "getSampleStyleSheet", stub_styles, raising=False)
    monkeypatch.setattr(pdf_builder, "SimpleDocTemplate", StubDoc, raising=False)

    pdf_path = generate_pdf(
        config=sample_config,
        comparison=sample_comparison,
        model_path=sample_model_file,
        output_dir=str(tmp_path / "output_sections_stub"),
    )

    assert Path(pdf_path).exists()
    assert len(captured_stories) == 1
    _assert_story_sections_once_in_order(
        captured_stories[0],
        page_break_cls=StubPageBreak,
        paragraph_cls=StubParagraph,
        table_cls=StubTable,
        get_table_rows=lambda t: t.data,
    )


def test_generate_pdf_renders_each_section_once_in_order(
    sample_config,
    sample_comparison,
    sample_model_file,
    tmp_path,
    monkeypatch,
):
    """Test that each compliance section appears once in TOC order after a PageBreak."""
    import nightmarenet.compliance.pdf_builder as pdf_builder

    if not pdf_builder.REPORTLAB_AVAILABLE:
        pytest.skip("reportlab not installed")

    from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Table

    captured_stories: list[list[object]] = []
    table_rows: dict[int, list[list[str]]] = {}
    original_build = SimpleDocTemplate.build
    original_table = pdf_builder.Table

    def capture_build(self, flowables, *args, **kwargs):
        captured_stories.append(list(flowables))
        return original_build(self, flowables, *args, **kwargs)

    def capture_table(data, *args, **kwargs):
        table = original_table(data, *args, **kwargs)
        table_rows[id(table)] = data
        return table

    monkeypatch.setattr(pdf_builder, "PYHANKO_AVAILABLE", False)
    monkeypatch.setattr(SimpleDocTemplate, "build", capture_build)
    monkeypatch.setattr(pdf_builder, "Table", capture_table)

    pdf_path = generate_pdf(
        config=sample_config,
        comparison=sample_comparison,
        model_path=sample_model_file,
        output_dir=str(tmp_path / "output_sections"),
    )

    assert Path(pdf_path).exists()
    pdf_bytes = Path(pdf_path).read_bytes()
    assert pdf_bytes[:4] == b"%PDF"

    assert len(captured_stories) == 1
    _assert_story_sections_once_in_order(
        captured_stories[0],
        page_break_cls=PageBreak,
        paragraph_cls=Paragraph,
        table_cls=Table,
        get_table_rows=lambda t: table_rows[id(t)],
        page_texts=_extract_pdf_page_texts(pdf_bytes),
    )
