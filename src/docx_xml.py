"""Small WordprocessingML helpers that write paragraphs, figures, tables and equations
with the style IDs of the University of Vaasa template (Word_template_ENG_VY_06_2025_5.dotx).

Inline markup in text:  **bold**, *italic*, ^{superscript}, _{subscript}.
"""
import re
from xml.sax.saxutils import escape

LANG = '<w:lang w:val="en-GB"/>'
TWIP_PER_CM = 567
EMU_PER_INCH = 914400


# order of run-property children required by the WordprocessingML schema (subset used here)
_RPR_ORDER = ["rStyle", "rFonts", "b", "bCs", "i", "iCs", "color", "sz", "szCs", "u", "vertAlign", "lang"]


def _rpr(*fragments):
    """Join rPr child elements, dropping duplicates and putting them in schema order."""
    elems = {}
    for frag in fragments:
        for el in re.findall(r"<w:\w+[^>]*/>", frag):
            name = re.match(r"<w:(\w+)", el).group(1)
            elems.setdefault(name, el)
    return "".join(elems[n] for n in sorted(elems, key=lambda n: _RPR_ORDER.index(n) if n in _RPR_ORDER else 99))


def _run(text, bold=False, italic=False, vert=None, extra=""):
    rpr = _rpr(extra,
               "<w:b/><w:bCs/>" if bold else "",
               "<w:i/><w:iCs/>" if italic else "",
               f'<w:vertAlign w:val="{vert}"/>' if vert else "",
               LANG)
    return f'<w:r><w:rPr>{rpr}</w:rPr><w:t xml:space="preserve">{escape(text)}</w:t></w:r>'


_TOKEN = re.compile(r"(https?://\S+[^\s.,;)]|\*\*.+?\*\*|\*.+?\*|\^\{.+?\}|_\{.+?\})")


def hyperlink(url, extra=""):
    """Clickable link as a HYPERLINK field (needs no relationship entry), Hyperlink character style."""
    rpr = f'<w:rStyle w:val="Hyperlinkki"/>{extra}{LANG}'
    return (f'<w:r><w:rPr>{LANG}</w:rPr><w:fldChar w:fldCharType="begin"/></w:r>'
            f'<w:r><w:rPr>{LANG}</w:rPr><w:instrText xml:space="preserve"> HYPERLINK "{escape(url)}" </w:instrText></w:r>'
            f'<w:r><w:rPr>{LANG}</w:rPr><w:fldChar w:fldCharType="separate"/></w:r>'
            f'<w:r><w:rPr>{rpr}</w:rPr><w:t xml:space="preserve">{escape(url)}</w:t></w:r>'
            f'<w:r><w:rPr>{LANG}</w:rPr><w:fldChar w:fldCharType="end"/></w:r>')


_MINUS = re.compile(r"(?<![\w)\]])-(?=\d)")


def typographic(text):
    """Hyphen used as a sign before a number becomes a true minus sign (−0.76)."""
    return _MINUS.sub("−", text)


def runs(text, bold=False, extra=""):
    """Convert a string with light markup into Word runs."""
    out = []
    for part in _TOKEN.split(text):
        if not part.startswith("http"):
            part = typographic(part)
        if not part:
            continue
        if part.startswith("http"):
            out.append(hyperlink(part, extra))
        elif part.startswith("**"):
            out.append(_run(part[2:-2], bold=True, extra=extra))
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            out.append(_run(part[1:-1], bold=bold, italic=True, extra=extra))
        elif part.startswith("^{"):
            out.append(_run(part[2:-1], bold=bold, vert="superscript", extra=extra))
        elif part.startswith("_{"):
            out.append(_run(part[2:-1], bold=bold, vert="subscript", extra=extra))
        else:
            out.append(_run(part, bold=bold, extra=extra))
    return "".join(out)


def para(text="", style=None, ppr_extra="", bold=False, rpr_extra=""):
    st = f'<w:pStyle w:val="{style}"/>' if style else ""
    return f"<w:p><w:pPr>{st}{ppr_extra}<w:rPr>{LANG}</w:rPr></w:pPr>{runs(text, bold, rpr_extra)}</w:p>"


def body(text):
    return para(text, "Normaali")


def blank():
    return para("", "Normaali")


class Bookmarks:
    def __init__(self):
        self.n = 100

    def wrap(self, inner_runs, name):
        self.n += 1
        return (f'<w:bookmarkStart w:id="{self.n}" w:name="{name}"/>{inner_runs}'
                f'<w:bookmarkEnd w:id="{self.n}"/>')


BM = Bookmarks()


def heading(text, level):
    style = {1: "Otsikko1", 2: "Otsikko2", 3: "Otsikko3"}[level]
    return f'<w:p><w:pPr><w:pStyle w:val="{style}"/><w:rPr>{LANG}</w:rPr></w:pPr>{runs(text)}</w:p>'


def ref_heading(text):
    """'References' / 'Appendices' heading (unnumbered, in the contents table)."""
    return f'<w:p><w:pPr><w:pStyle w:val="RefAppendheading"/><w:rPr>{LANG}</w:rPr></w:pPr>{runs(text)}</w:p>'


def appendix_name(text, page_break=False):
    pb = "<w:pageBreakBefore/>" if page_break else ""
    return f'<w:p><w:pPr><w:pStyle w:val="Appendname"/>{pb}<w:rPr>{LANG}</w:rPr></w:pPr>{runs(text)}</w:p>'


def small_heading(text):
    return f'<w:p><w:pPr><w:pStyle w:val="Headingsmall"/><w:rPr>{LANG}</w:rPr></w:pPr>{runs(text)}</w:p>'


def page_break():
    return f'<w:p><w:pPr><w:rPr>{LANG}</w:rPr></w:pPr><w:r><w:br w:type="page"/></w:r></w:p>'


def field(instr, placeholder="1"):
    """A complex field (updated by Word)."""
    return (f'<w:r><w:rPr>{LANG}</w:rPr><w:fldChar w:fldCharType="begin"/></w:r>'
            f'<w:r><w:rPr>{LANG}</w:rPr><w:instrText xml:space="preserve"> {escape(instr)} </w:instrText></w:r>'
            f'<w:r><w:rPr>{LANG}</w:rPr><w:fldChar w:fldCharType="separate"/></w:r>'
            f'<w:r><w:rPr>{LANG}</w:rPr><w:t xml:space="preserve">{escape(placeholder)}</w:t></w:r>'
            f'<w:r><w:rPr>{LANG}</w:rPr><w:fldChar w:fldCharType="end"/></w:r>')


def toc_paragraph(instr, style="Sisluet1"):
    return (f'<w:p><w:pPr><w:pStyle w:val="{style}"/><w:rPr>{LANG}</w:rPr></w:pPr>'
            f'{field(instr, "Right-click and choose Update Field to build this list.")}</w:p>')


def caption(kind, number, text, keep_next=False):
    """'Figure 1.' / 'Table 1.' in bold followed by the caption in regular weight (template style)."""
    kn = "<w:keepNext/>" if keep_next else '<w:keepNext w:val="0"/>'
    label = (_run(f"{kind} ", bold=False, extra="<w:b/>") + field(f"SEQ {kind} \\* ARABIC", str(number))
             + _run(".", extra="<w:b/>"))
    not_bold = '<w:b w:val="0"/><w:bCs w:val="0"/>'
    inner = BM.wrap(label + runs(" " + text, extra=not_bold), f"_Ref{kind}{number}")
    return (f'<w:p><w:pPr><w:pStyle w:val="Kuvaotsikko"/>{kn}<w:keepLines/><w:rPr>{LANG}</w:rPr></w:pPr>'
            f'{inner}</w:p>')


class Images:
    """Collects image relationships for word/_rels/document.xml.rels."""

    def __init__(self, start_id=500):
        self.items = []  # (rId, target)
        self.next = start_id
        self.docpr = 1000

    def add(self, target):
        rid = f"rId{self.next}"
        self.next += 1
        self.items.append((rid, target))
        return rid


def figure(images, media_name, width_in, height_in, alt):
    rid = images.add(f"media/{media_name}")
    images.docpr += 1
    cx, cy = int(width_in * EMU_PER_INCH), int(height_in * EMU_PER_INCH)
    alt_e = escape(alt, {'"': "&quot;"})
    return (f'<w:p><w:pPr><w:keepNext/><w:spacing w:before="240" w:line="240" w:lineRule="auto"/>'
            f'<w:jc w:val="center"/><w:rPr>{LANG}</w:rPr></w:pPr><w:r><w:rPr><w:noProof/>{LANG}</w:rPr>'
            f'<w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0">'
            f'<wp:extent cx="{cx}" cy="{cy}"/><wp:effectExtent l="0" t="0" r="0" b="0"/>'
            f'<wp:docPr id="{images.docpr}" name="Figure {images.docpr}" descr="{alt_e}" title=""/>'
            f'<wp:cNvGraphicFramePr><a:graphicFrameLocks xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" noChangeAspect="1"/></wp:cNvGraphicFramePr>'
            f'<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
            f'<a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            f'<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            f'<pic:nvPicPr><pic:cNvPr id="{images.docpr}" name="{escape(media_name)}" descr="{alt_e}"/><pic:cNvPicPr/></pic:nvPicPr>'
            f'<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
            f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
            f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic>'
            f'</wp:inline></w:drawing></w:r></w:p>')


def table(header, rows, widths_cm, align=None, font_half_pts=20, alt=""):
    """Academic table: rules above/below the header and at the bottom, repeated header row,
    text left-aligned and numbers right-aligned (guidelines, Section 2.5.2)."""
    n = len(header)
    align = align or (["left"] + ["right"] * (n - 1))
    tw = [int(w * TWIP_PER_CM) for w in widths_cm]
    total = sum(tw)
    rule = '<w:{e} w:val="single" w:sz="8" w:space="0" w:color="000000"/>'
    alt_xml = '<w:tblDescription w:val="%s"/>' % escape(alt, {'"': "&quot;"}) if alt else ""
    grid = "".join('<w:gridCol w:w="%d"/>' % w for w in tw)
    out = [f'<w:tbl><w:tblPr><w:tblW w:w="{total}" w:type="dxa"/><w:jc w:val="center"/>'
           f'<w:tblBorders>{rule.format(e="top")}{rule.format(e="bottom")}</w:tblBorders>'
           f'<w:tblLayout w:type="fixed"/><w:tblCellMar><w:left w:w="70" w:type="dxa"/><w:right w:w="70" w:type="dxa"/></w:tblCellMar>'
           f'<w:tblLook w:val="04A0" w:firstRow="1" w:lastRow="0" w:firstColumn="1" w:lastColumn="0" w:noHBand="0" w:noVBand="1"/>{alt_xml}</w:tblPr>'
           f'<w:tblGrid>{grid}</w:tblGrid>']

    def cell(text, w, al, is_header, last_row):
        borders = ""
        if is_header:
            borders = f'<w:tcBorders>{rule.format(e="bottom")}</w:tcBorders>'
        sz = f'<w:sz w:val="{font_half_pts}"/><w:szCs w:val="{font_half_pts}"/>'
        p = (f'<w:p><w:pPr><w:keepNext/><w:suppressAutoHyphens/><w:spacing w:before="20" w:after="20" w:line="240" w:lineRule="auto"/>'
             f'<w:jc w:val="{al}"/><w:rPr>{sz}{LANG}</w:rPr></w:pPr>{runs(str(text), bold=is_header, extra=sz)}</w:p>')
        return f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/>{borders}<w:vAlign w:val="center"/></w:tcPr>{p}</w:tc>'

    out.append('<w:tr><w:trPr><w:cantSplit/><w:tblHeader/></w:trPr>'
               + "".join(cell(h, tw[i], "left" if align[i] == "left" else "right", True, False)
                         for i, h in enumerate(header)) + "</w:tr>")
    for k, r in enumerate(rows):
        out.append('<w:tr><w:trPr><w:cantSplit/></w:trPr>'
                   + "".join(cell(v, tw[i], align[i], False, k == len(rows) - 1) for i, v in enumerate(r))
                   + "</w:tr>")
    out.append("</w:tbl>")
    return "".join(out)


def code(lines):
    """Code in the template's "code" style (monospaced, indented, single spacing), 10 pt, never hyphenated."""
    sz = '<w:sz w:val="20"/><w:szCs w:val="20"/>'
    out = []
    for i, l in enumerate(lines):
        kn = "<w:keepNext/>" if i < len(lines) - 1 else ""
        out.append(f'<w:p><w:pPr><w:pStyle w:val="code"/>{kn}<w:suppressAutoHyphens/><w:jc w:val="left"/>'
                   f'<w:rPr>{sz}{LANG}</w:rPr></w:pPr><w:r><w:rPr>{sz}{LANG}</w:rPr>'
                   f'<w:t xml:space="preserve">{escape(l)}</w:t></w:r></w:p>')
    return "".join(out)


# ---------------- Office Math (OMML) ----------------
M = "m"


def mr(text, italic=True):
    sty = "" if italic else '<m:rPr><m:sty m:val="p"/></m:rPr>'
    return f'<m:r>{sty}<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/>{LANG}</w:rPr><m:t xml:space="preserve">{escape(text)}</m:t></m:r>'


def mt(text):  # upright text (function names, words)
    return mr(text, italic=False)


def mfrac(num, den):
    return f"<m:f><m:num>{num}</m:num><m:den>{den}</m:den></m:f>"


def msub(base, sub):
    return f"<m:sSub><m:e>{base}</m:e><m:sub>{sub}</m:sub></m:sSub>"


def msup(base, sup):
    return f"<m:sSup><m:e>{base}</m:e><m:sup>{sup}</m:sup></m:sSup>"


def msubsup(base, sub, sup):
    return f"<m:sSubSup><m:e>{base}</m:e><m:sub>{sub}</m:sub><m:sup>{sup}</m:sup></m:sSubSup>"


def msqrt(inner):
    return f'<m:rad><m:radPr><m:degHide m:val="1"/></m:radPr><m:deg/><m:e>{inner}</m:e></m:rad>'


def msum(sub, sup, inner):
    return (f'<m:nary><m:naryPr><m:chr m:val="∑"/><m:limLoc m:val="undOvr"/></m:naryPr>'
            f"<m:sub>{sub}</m:sub><m:sup>{sup}</m:sup><m:e>{inner}</m:e></m:nary>")


def mparen(inner, left="(", right=")"):
    return f'<m:d><m:dPr><m:begChr m:val="{left}"/><m:endChr m:val="{right}"/></m:dPr><m:e>{inner}</m:e></m:d>'


def mhat(inner):
    return f'<m:acc><m:accPr><m:chr m:val="̂"/></m:accPr><m:e>{inner}</m:e></m:acc>'


def mcases(rows):
    """Left brace with stacked rows (each row: list of OMML strings joined)."""
    eqs = "".join(f"<m:e>{r}</m:e>" for r in rows)
    return (f'<m:d><m:dPr><m:begChr m:val="{{"/><m:endChr m:val=""/></m:dPr><m:e>'
            f'<m:eqArr>{eqs}</m:eqArr></m:e></m:d>')


def equation(omml, number):
    """Display equation: indented to a fixed position, number in parentheses at the right margin
    (guidelines, Section 2.6.1). Blank space before and after."""
    return (f'<w:p><w:pPr><w:tabs><w:tab w:val="left" w:pos="1134"/><w:tab w:val="right" w:pos="8504"/></w:tabs>'
            f'<w:spacing w:before="200" w:after="200"/><w:jc w:val="left"/><w:rPr>{LANG}</w:rPr></w:pPr>'
            f'<w:r><w:rPr>{LANG}</w:rPr><w:tab/></w:r><m:oMath>{omml}</m:oMath>'
            f'<w:r><w:rPr>{LANG}</w:rPr><w:tab/><w:t>({number})</w:t></w:r></w:p>')
