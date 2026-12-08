"""Ground truth of the Unlimited-OCR-2 paper pages (data/images/uocr2-paper-p01..p15.png) from the paper's arXiv
HTML (LaTeXML): text in the shape the model's converted output has. Markdown headings numbered as the PDF prints
them, HTML tables, $ .. $ and $$ .. $$ math from the formulas' LaTeX, captions as plain lines, the label lines of sub-figures. Pictures and the list
of references are left out (the PDF typesets the references differently). The contents page is not in the HTML: its
lines come from the PDF's text layer of page 2 (PyMuPDF `page.get_text()`).

    curl -L -o paper.html https://arxiv.org/html/2610.39308v2
    python -I tools/arxiv_html_to_ground_truth.py paper.html pages-1-15.txt page2-text.txt

Writes the whole paper and, next to it, the cuts at the end of page 2 (the contents page) and of page 3 (section 1).
Needs lxml.
"""
import re, sys
import lxml.html

doc = lxml.html.parse(sys.argv[1]).getroot()
art = doc.xpath('//article[contains(@class,"ltx_document")]')[0]
out = []

def cls(e): return (e.get("class") or "").split()
def has(e, c): return c in cls(e)

def inline(e):
    """Text of an element with its math as LaTeX; notes and pictures dropped."""
    if not isinstance(e.tag, str): return e.tail or ""
    c = cls(e)
    if e.tag == "math":
        a = e.get("alttext", "").strip()
        return (" × " if a == "\\times" else f" $ {a} $ ") + (e.tail or "")
    if e.tag in ("img", "svg", "button", "nav") or "ltx_note" in c or "ltx_pagination" in c:
        return e.tail or ""
    t = e.text or ""
    if e.tag == "br": t = "\n"
    for ch in e: t += inline(ch)
    if e.tag in ("sup",) and t.strip(): t = t
    return t + (e.tail or "")

def flat(e): return re.sub(r"\s+", " ", inline(e)[: None if e.tail is None else -len(e.tail) or None]).strip()

def table(t):
    rows = []
    for tr in t.xpath(".//tr"):
        cells = []
        for td in tr.xpath("./td|./th"):
            a = "".join(f' {k}="{td.get(k)}"' for k in ("rowspan", "colspan") if td.get(k) and td.get(k) != "1")
            cells.append(f"<td{a}>{flat(td)}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return "<table>" + "".join(rows) + "</table>"

def block(e):
    if not isinstance(e.tag, str): return
    c = cls(e)
    if e.tag in ("h1", "h2", "h3", "h4", "h5", "h6") and "ltx_title" in c:
        par = cls(e.getparent())
        level = 1 if "ltx_title_document" in c else 4 if "ltx_subsubsection" in par else 3 if "ltx_subsection" in par else 2
        if "ltx_title_bibliography" in c: raise StopIteration   # the list of references is typeset differently in the PDF
        tag = e.xpath('./span[contains(@class,"ltx_tag")]')
        t = flat(e)
        if tag:   # the PDF prints "3.1. Problem Setup"
            n = flat(tag[0]); t = n + ". " + t[len(n):].strip()
        out.append("#" * level + " " + t); return
    if "ltx_authors" in c: out.append(flat(e)); return
    if "ltx_abstract" in c:
        for ch in e: block(ch)
        return
    if e.tag == "table" and ("ltx_equation" in c or "ltx_equationgroup" in c):
        for row in e.xpath('.//tr[contains(@class,"ltx_eqn_row")]') or [e]:
            m = row.xpath(".//math")
            if m: out.append("$$ " + " ".join(x.get("alttext", "").strip() for x in m) + " $$")
            tag = row.xpath('.//span[contains(@class,"ltx_tag_equation")]')
            if tag: out.append(flat(tag[0]))
        return
    if e.tag == "figure":
        cap = e.xpath('./figcaption')
        tabs = e.xpath('.//table[contains(@class,"ltx_tabular")]')
        lst = e.xpath('.//div[contains(@class,"ltx_listing")]')
        if ("ltx_table" in c or lst) and cap: out.append(flat(cap[0]))          # the caption of a table or an algorithm stands above it
        for t in tabs: out.append(table(t))
        for l in lst:
            for ln in l.xpath('.//div[contains(@class,"ltx_listingline")]'): out.append(flat(ln))
        if "ltx_table" not in c and not lst and cap: out.append(flat(cap[0]))
        return
    if e.tag == "table" and "ltx_tabular" in c: out.append(table(e)); return
    if e.tag == "p": 
        t = flat(e)
        if t: out.append(t)
        return
    if "ltx_bibitem" in c: out.append(flat(e)); return
    if e.tag == "li" and "ltx_item" in c:
        out.append(flat(e)); return
    if e.tag in ("nav", "footer", "button") or "ltx_pagination" in c or "ltx_note" in c or "ltx_page_footer" in c: return
    if e.tag in ("div", "section", "ul", "ol", "blockquote", "article", "span") or True:
        kids = [ch for ch in e if isinstance(ch.tag, str)]
        if not kids:
            t = flat(e)
            if t and e.tag in ("div", "span", "blockquote"): out.append(t)
            return
        for ch in kids: block(ch)

try: block(art)
except StopIteration: pass
out = [x for x in out if x.strip() not in ('\\reportnumber', '001')]
out = [re.sub(r"^((?:Figure|Table) \d+): ", r"\1 | ", x) for x in out]   # the PDF's caption separator
# The label lines of the sub-figures are part of the pictures, so not in the HTML: from the PDF's text layer, in
# reading order, before the caption. Legends and axes stay out.
LABELS = {"Figure 1 | ": ["(a) R-SWA", "Visual token cost overload", "(b) SR-SWA", "Human-like selection of visual tokens"],
          "Figure 6 | ": ["(a) Parsing accuracy", "(b) Decoding latency"]}
for cap, lines in LABELS.items():
    i = next(k for k, x in enumerate(out) if x.startswith(cap))
    out[i:i] = lines
# the contents page (page 2 of the PDF) is not in the HTML: its lines come from the PDF's text layer
if len(sys.argv) > 3:
    toc = [l.strip() for l in re.sub(r"(\. )+\.?", "\n", open(sys.argv[3]).read()).split("\n") if l.strip()]
    assert toc[0] == "Contents" and len(toc[1:-1]) % 3 == 0, toc[:8]
    lines = [" ".join(toc[i:i + 3]) for i in range(1, len(toc) - 1, 3)]
    i = next(k for k, x in enumerate(out) if x.startswith("## 1. "))
    out[i:i] = ["## Contents", "\n".join(lines)]
cut = {"1-2": "## 1. ", "1-3": "## 2. "}
for name, stop in cut.items():
    i = next(k for k, x in enumerate(out) if x.startswith(stop))
    open(sys.argv[2].replace("1-15", name), "w").write("\n\n".join(re.sub(r" +", " ", x).strip() for x in out[:i]) + "\n")
text = "\n\n".join(re.sub(r" +", " ", x).strip() for x in out if x.strip())
open(sys.argv[2], "w").write(text + "\n")
print(len(out), "blocks,", len(text), "chars")
