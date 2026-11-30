"""Render finished Markdown reports without importing analysis or LLM code."""
from html import escape
from pathlib import Path
import tempfile
from urllib.parse import unquote, urlsplit


def render_pdf(input_path: str | Path, output_path: str | Path | None = None) -> Path:
    """Render Markdown and local figures, atomically replacing the destination.

    Images resolve relative to the Markdown file, never the working directory.
    Remote images and raw HTML are deliberately unsupported. Rendering errors
    propagate to the caller; no partial PDF replaces an existing report.
    """
    source = Path(input_path).resolve()
    if source.suffix.lower() != ".md":
        raise ValueError("PDF input must be a Markdown (.md) file.")
    content = source.read_text(encoding="utf-8-sig")
    if not content.strip():
        raise ValueError("Cannot render an empty Markdown report.")
    destination = Path(output_path).resolve() if output_path else source.with_suffix(".pdf")
    if destination.suffix.lower() != ".pdf" or destination == source:
        raise ValueError("PDF output must have a .pdf extension.")
    try:
        from markdown_it import MarkdownIt
        from reportlab.lib import colors
        from reportlab.lib.enums import TA_CENTER
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.platypus import (
            CondPageBreak, Image, KeepTogether, LongTable, Paragraph,
            SimpleDocTemplate, Spacer, TableStyle,
        )
    except ImportError as error:
        raise ImportError("PDF support requires: python -m pip install -r requirements-pdf.txt") from error

    styles = getSampleStyleSheet()
    styles["BodyText"].fontSize = 10
    styles["BodyText"].leading = 14
    styles["BodyText"].spaceAfter = 7
    styles["BodyText"].splitLongWords = True
    for name in ("Title", "Heading1", "Heading2", "Heading3"):
        styles[name].textColor = colors.HexColor("#20364b")
        styles[name].keepWithNext = True
    styles.add(ParagraphStyle("Cell", parent=styles["BodyText"], fontSize=8, leading=11, spaceAfter=0))
    styles.add(ParagraphStyle("Caption", parent=styles["BodyText"], fontSize=9,
                              alignment=TA_CENTER, textColor=colors.HexColor("#52616b")))
    styles.add(ParagraphStyle("CodeBlock", parent=styles["BodyText"], fontName="Courier",
                              fontSize=8, leading=11, backColor=colors.HexColor("#f1f4f6")))
    width = A4[0] - 100
    tokens = MarkdownIt("commonmark", {"html": False}).enable("table").parse(content)
    story = []

    def inline(children):
        parts = []
        links = []
        for child in children or []:
            kind = child.type
            if kind in ("text", "html_inline"):
                parts.append(escape(child.content))
            elif kind == "code_inline":
                parts.append('<font name="Courier">' + escape(child.content) + "</font>")
            elif kind in ("strong_open", "strong_close", "em_open", "em_close"):
                parts.append({"strong_open": "<b>", "strong_close": "</b>",
                              "em_open": "<i>", "em_close": "</i>"}[kind])
            elif kind == "softbreak":
                parts.append(" ")
            elif kind == "hardbreak":
                parts.append("<br/>")
            elif kind == "link_open":
                # Retain link text for local artifact directories; only web links
                # become PDF hyperlinks, avoiding unresolved internal anchors.
                href = child.attrGet("href") or ""
                parts.append('<font color="#245a81">')
                clickable = urlsplit(href).scheme in ("https", "http", "mailto")
                links.append(clickable)
                if clickable:
                    parts.append(f'<a href="{escape(href, quote=True)}">')
            elif kind == "link_close":
                parts.append("</a></font>" if links.pop() else "</font>")
            elif kind == "image":
                parts.append(escape(child.content))
        return "".join(parts)

    def figure(token):
        reference = token.attrGet("src") or ""
        parsed = urlsplit(reference)
        if parsed.scheme or parsed.netloc:
            raise ValueError("PDF figures must reference local image files.")
        path = source.parent / unquote(parsed.path)
        if not path.is_file():
            raise FileNotFoundError(f"Report figure not found: {path.name}")
        picture = Image(str(path))
        scale = min(width / picture.imageWidth, 285 / picture.imageHeight, 1)
        picture.drawWidth = picture.imageWidth * scale
        picture.drawHeight = picture.imageHeight * scale
        picture.hAlign = "CENTER"
        return KeepTogether([picture, Spacer(1, 5),
                             Paragraph(escape(token.content), styles["Caption"])])

    lists = []
    bullet = None
    heading = None
    table_rows = None
    row = None
    index = 0
    while index < len(tokens):
        token = tokens[index]
        kind = token.type
        if kind == "heading_open":
            heading = int(token.tag[1])
        elif kind == "heading_close":
            heading = None
        elif kind in ("bullet_list_open", "ordered_list_open"):
            lists.append([kind, int(token.attrGet("start") or 1)])
        elif kind in ("bullet_list_close", "ordered_list_close"):
            lists.pop()
        elif kind == "list_item_open":
            bullet = "-" if lists[-1][0] == "bullet_list_open" else f"{lists[-1][1]}."
            lists[-1][1] += 1
        elif kind == "list_item_close":
            bullet = None
        elif kind == "table_open":
            table_rows = []
        elif kind == "tr_open":
            row = []
        elif kind == "tr_close":
            table_rows.append(row)
        elif kind == "table_close":
            table = LongTable(table_rows, colWidths=[width / len(table_rows[0])] * len(table_rows[0]),
                              repeatRows=1, hAlign="LEFT", spaceAfter=12, splitInRow=1)
            table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e3ebf0")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f7f9")]),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.HexColor("#a9b9c5")),
            ]))
            story.append(table)
            table_rows = None
        elif kind == "inline":
            if table_rows is not None:
                row.append(Paragraph(inline(token.children), styles["Cell"]))
            elif heading:
                if heading > 1:
                    story.append(CondPageBreak(90))
                style = "Title" if heading == 1 else f"Heading{min(heading - 1, 3)}"
                story.append(Paragraph(inline(token.children), styles[style]))
            else:
                # Split inline images into full-width figures without losing prose.
                chunk = []
                for child in token.children or []:
                    if child.type == "image":
                        if chunk:
                            story.append(Paragraph(inline(chunk), styles["BodyText"], bulletText=bullet))
                            chunk, bullet = [], None
                        story.append(figure(child))
                    else:
                        chunk.append(child)
                if chunk:
                    style = ParagraphStyle("ListItem", parent=styles["BodyText"],
                                           leftIndent=14 * len(lists)) if lists else styles["BodyText"]
                    story.append(Paragraph(inline(chunk), style, bulletText=bullet))
                bullet = None
        elif kind in ("fence", "code_block"):
            for line in token.content.splitlines():
                story.append(Paragraph(escape(line).replace(" ", "&#160;") or "&#160;", styles["CodeBlock"]))
        elif kind == "hr":
            story.append(Spacer(1, 12))
        index += 1

    def footer(canvas, document):
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor("#ccd6de"))
        canvas.line(50, 42, A4[0] - 50, 42)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#52616b"))
        canvas.drawString(50, 29, "Exploratory data analysis")
        canvas.drawRightString(A4[0] - 50, 29, f"Page {document.page}")
        canvas.restoreState()

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".pdf", delete=False) as handle:
            temporary = Path(handle.name)
        document = SimpleDocTemplate(str(temporary), pagesize=A4, rightMargin=50, leftMargin=50,
                                     topMargin=48, bottomMargin=58, title=source.stem,
                                     author="EDA dimension-reduction agent")
        document.build(story, onFirstPage=footer, onLaterPages=footer)
        temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return destination
