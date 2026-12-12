"""零依赖 DOCX 生成器（直接写 OOXML）。

不依赖 python-docx，使用 lxml + zipfile 生成标准 Word 文档，支持：
- 标题/正文/摘要段落（中文宋体、Times New Roman）；
- 三线表；
- PNG 图片（自动缩放、居中、图题）；
- 公式图片自动编号；
- 页码页脚、分页符。

生成的文件可由 Microsoft Word / WPS / LibreOffice 正常打开。
"""
from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Iterable, Sequence

from lxml import etree
from PIL import Image

NS = {
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "wp": "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "pic": "http://schemas.openxmlformats.org/drawingml/2006/picture",
    "rel": "http://schemas.openxmlformats.org/package/2006/relationships",
    "ct": "http://schemas.openxmlformats.org/package/2006/content-types",
}
for _p, _u in NS.items():
    etree.register_namespace(_p, _u)

W = NS["w"]
R = NS["r"]
WP = NS["wp"]
A = NS["a"]
PIC = NS["pic"]
REL = NS["rel"]
CT = NS["ct"]

EMU_PER_CM = 360000


def _q(ns: str, tag: str) -> str:
    return f"{{{ns}}}{tag}"


class DocxBuilder:
    def __init__(self, default_font: str = "宋体", latin_font: str = "Times New Roman"):
        self.default_font = default_font
        self.latin_font = latin_font
        self.body = etree.Element(_q(W, "body"))
        self.media: list[tuple[str, bytes]] = []
        self.media_rels: list[tuple[str, str]] = []  # rId, target
        self.next_rid = 2  # rId1 = styles
        self.next_pic = 1
        self.next_eq = 1
        self._rel_map: dict[str, str] = {}

    # ------------------------------------------------------------------
    # 基础 XML 构造
    # ------------------------------------------------------------------
    def _rpr(self, bold: bool = False, italic: bool = False, size: float | None = None,
             color: str | None = None, eastasia: str | None = None) -> etree._Element:
        rpr = etree.Element(_q(W, "rPr"))
        fonts = etree.SubElement(rpr, _q(W, "rFonts"))
        fonts.set(_q(W, "ascii"), self.latin_font)
        fonts.set(_q(W, "hAnsi"), self.latin_font)
        fonts.set(_q(W, "eastAsia"), eastasia or self.default_font)
        if bold:
            etree.SubElement(rpr, _q(W, "b"))
        if italic:
            etree.SubElement(rpr, _q(W, "i"))
        if color:
            c = etree.SubElement(rpr, _q(W, "color"))
            c.set(_q(W, "val"), color)
        if size:
            sz = etree.SubElement(rpr, _q(W, "sz"))
            sz.set(_q(W, "val"), str(int(round(size * 2))))
            szcs = etree.SubElement(rpr, _q(W, "szCs"))
            szcs.set(_q(W, "val"), str(int(round(size * 2))))
        return rpr

    def _run(self, text: str, bold: bool = False, italic: bool = False,
             size: float | None = None, color: str | None = None,
             eastasia: str | None = None) -> etree._Element:
        r = etree.Element(_q(W, "r"))
        r.append(self._rpr(bold, italic, size, color, eastasia))
        t = etree.SubElement(r, _q(W, "t"))
        t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        t.text = text
        return r

    def _ppr(self, align: str | None = None, first_indent: bool = True,
             before: float = 0, after: float = 0, line: float = 1.5,
             keep_next: bool = False, style: str | None = None) -> etree._Element:
        ppr = etree.Element(_q(W, "pPr"))
        if style:
            ps = etree.SubElement(ppr, _q(W, "pStyle"))
            ps.set(_q(W, "val"), style)
        if keep_next:
            etree.SubElement(ppr, _q(W, "keepNext"))
        spacing = etree.SubElement(ppr, _q(W, "spacing"))
        spacing.set(_q(W, "before"), str(int(before * 20)))
        spacing.set(_q(W, "after"), str(int(after * 20)))
        spacing.set(_q(W, "line"), str(int(line * 240)))
        spacing.set(_q(W, "lineRule"), "auto")
        if first_indent:
            ind = etree.SubElement(ppr, _q(W, "ind"))
            ind.set(_q(W, "firstLine"), "480")
            ind.set(_q(W, "firstLineChars"), "200")
        if align:
            jc = etree.SubElement(ppr, _q(W, "jc"))
            jc.set(_q(W, "val"), align)
        return ppr

    def _paragraph(self, runs: Iterable[etree._Element], **ppr_kwargs) -> etree._Element:
        p = etree.Element(_q(W, "p"))
        p.append(self._ppr(**ppr_kwargs))
        for r in runs:
            p.append(r)
        self.body.append(p)
        return p

    # ------------------------------------------------------------------
    # 公共 API
    # ------------------------------------------------------------------
    def add_heading(self, text: str, level: int = 1) -> None:
        size = {1: 16, 2: 14, 3: 12.5, 4: 12}[level]
        align = "center" if level == 1 else "left"
        self._paragraph(
            [self._run(text, bold=True, size=size, eastasia="黑体")],
            style=f"Heading{level}", align=align, first_indent=False,
            before=14 if level == 1 else 10, after=8 if level == 1 else 5,
            line=1.25, keep_next=True,
        )

    def add_paragraph(self, text: str, indent: bool = True, align: str = "both",
                      size: float = 12, bold: bool = False, color: str | None = None,
                      before: float = 0, after: float = 0) -> None:
        self._paragraph([self._run(text, bold=bold, size=size, color=color)],
                        align=align, first_indent=indent, before=before, after=after)

    def add_rich(self, parts: Sequence[tuple[str, dict]], indent: bool = True,
                 align: str = "both", before: float = 0, after: float = 0) -> None:
        runs = [self._run(text, **kw) for text, kw in parts]
        self._paragraph(runs, align=align, first_indent=indent, before=before, after=after)

    def add_caption(self, text: str) -> None:
        self._paragraph([self._run(text, size=10.5)], align="center",
                        first_indent=False, before=3, after=8, line=1.15)

    def add_list_item(self, text: str, level: int = 0) -> None:
        prefix = "• " if level == 0 else "– "
        self._paragraph([self._run(prefix + text, size=12)], align="left",
                        first_indent=False, before=1, after=1, line=1.4)

    def add_page_break(self) -> None:
        p = etree.Element(_q(W, "p"))
        r = etree.SubElement(p, _q(W, "r"))
        br = etree.SubElement(r, _q(W, "br"))
        br.set(_q(W, "type"), "page")
        self.body.append(p)

    def add_spacer(self, points: float = 6) -> None:
        self._paragraph([self._run("", size=6)], first_indent=False,
                        before=0, after=points, line=1.0)

    # ------------------------------------------------------------------
    # 图片
    # ------------------------------------------------------------------
    def _add_image_rel(self, path: Path) -> str:
        data = path.read_bytes()
        ext = path.suffix.lower().replace(".", "") or "png"
        name = f"image{len(self.media) + 1}.{ext}"
        self.media.append((name, data))
        rid = f"rId{self.next_rid}"
        self.next_rid += 1
        self.media_rels.append((rid, f"media/{name}"))
        return rid

    def add_image(self, path: str | Path, width_cm: float = 14.5,
                  caption: str | None = None) -> None:
        path = Path(path)
        with Image.open(path) as im:
            w_px, h_px = im.size
        width_cm = min(width_cm, 14.6)
        height_cm = width_cm * h_px / max(1, w_px)
        with Image.open(path) as im:
            if h_px / max(1, w_px) > 1.05 and height_cm > 19.5:  # 过高时按高度缩放
                height_cm = 19.5
                width_cm = height_cm * w_px / max(1, h_px)

        rid = self._add_image_rel(path)
        pic_id = self.next_pic
        self.next_pic += 1

        p = etree.Element(_q(W, "p"))
        p.append(self._ppr(align="center", first_indent=False, before=4, after=2, line=1.0))
        r = etree.SubElement(p, _q(W, "r"))
        drawing = etree.SubElement(r, _q(W, "drawing"))
        inline = etree.SubElement(drawing, _q(WP, "inline"))
        inline.set("distT", "0"); inline.set("distB", "0")
        inline.set("distL", "0"); inline.set("distR", "0")
        extent = etree.SubElement(inline, _q(WP, "extent"))
        cx = int(width_cm * EMU_PER_CM); cy = int(height_cm * EMU_PER_CM)
        extent.set("cx", str(cx)); extent.set("cy", str(cy))
        etree.SubElement(inline, _q(WP, "effectExtent")).set("l", "0")
        ee = inline.find(_q(WP, "effectExtent"))
        ee.set("t", "0"); ee.set("r", "0"); ee.set("b", "0")
        docpr = etree.SubElement(inline, _q(WP, "docPr"))
        docpr.set("id", str(pic_id)); docpr.set("name", f"Picture {pic_id}")
        graphic = etree.SubElement(inline, _q(A, "graphic"))
        gd = etree.SubElement(graphic, _q(A, "graphicData"))
        gd.set("uri", "http://schemas.openxmlformats.org/drawingml/2006/picture")
        pic = etree.SubElement(gd, _q(PIC, "pic"))
        nv = etree.SubElement(pic, _q(PIC, "nvPicPr"))
        cnv = etree.SubElement(nv, _q(PIC, "cNvPr"))
        cnv.set("id", str(pic_id)); cnv.set("name", f"Picture {pic_id}")
        etree.SubElement(nv, _q(PIC, "cNvPicPr"))
        bf = etree.SubElement(pic, _q(PIC, "blipFill"))
        blip = etree.SubElement(bf, _q(A, "blip"))
        blip.set(_q(R, "embed"), rid)
        stretch = etree.SubElement(bf, _q(A, "stretch"))
        etree.SubElement(stretch, _q(A, "fillRect"))
        sppr = etree.SubElement(pic, _q(PIC, "spPr"))
        xfrm = etree.SubElement(sppr, _q(A, "xfrm"))
        off = etree.SubElement(xfrm, _q(A, "off"))
        off.set("x", "0"); off.set("y", "0")
        ext = etree.SubElement(xfrm, _q(A, "ext"))
        ext.set("cx", str(cx)); ext.set("cy", str(cy))
        geom = etree.SubElement(sppr, _q(A, "prstGeom"))
        geom.set("prst", "rect")
        etree.SubElement(geom, _q(A, "avLst"))
        self.body.append(p)
        if caption:
            self.add_caption(caption)

    # ------------------------------------------------------------------
    # 表格（三线表）
    # ------------------------------------------------------------------
    def add_table(self, rows: Sequence[Sequence[str]], header: bool = True,
                  widths_cm: Sequence[float] | None = None,
                  font_size: float = 9.5, align: str = "center") -> None:
        n_cols = max(len(r) for r in rows)
        table = etree.Element(_q(W, "tbl"))
        tblpr = etree.SubElement(table, _q(W, "tblPr"))
        tblw = etree.SubElement(tblpr, _q(W, "tblW"))
        tblw.set(_q(W, "w"), "5000"); tblw.set(_q(W, "type"), "pct")
        jc = etree.SubElement(tblpr, _q(W, "jc"))
        jc.set(_q(W, "val"), "center")
        borders = etree.SubElement(tblpr, _q(W, "tblBorders"))
        for side, sz in (("top", 12), ("bottom", 12), ("left", 0),
                         ("right", 0), ("insideH", 0), ("insideV", 0)):
            b = etree.SubElement(borders, _q(W, f"{side}"))
            b.set(_q(W, "val"), "single" if sz else "nil")
            b.set(_q(W, "sz"), str(sz))
            b.set(_q(W, "space"), "0")
            b.set(_q(W, "color"), "000000")
        layout = etree.SubElement(tblpr, _q(W, "tblLayout"))
        layout.set(_q(W, "type"), "fixed")

        grid = etree.SubElement(table, _q(W, "tblGrid"))
        if widths_cm is None:
            widths_cm = [14.5 / n_cols] * n_cols
        for w in widths_cm:
            gc = etree.SubElement(grid, _q(W, "gridCol"))
            gc.set(_q(W, "w"), str(int(w * 567)))

        for ri, row in enumerate(rows):
            tr = etree.SubElement(table, _q(W, "tr"))
            if ri == 0 and header:
                trpr = etree.SubElement(tr, _q(W, "trPr"))
                etree.SubElement(trpr, _q(W, "tblHeader"))
            for ci in range(n_cols):
                text = str(row[ci]) if ci < len(row) else ""
                tc = etree.SubElement(tr, _q(W, "tc"))
                tcpr = etree.SubElement(tc, _q(W, "tcPr"))
                tcw = etree.SubElement(tcpr, _q(W, "tcW"))
                tcw.set(_q(W, "w"), str(int(widths_cm[ci] * 567)))
                tcw.set(_q(W, "type"), "dxa")
                if ri == 0 and header:
                    tcb = etree.SubElement(tcpr, _q(W, "tcBorders"))
                    bb = etree.SubElement(tcb, _q(W, "bottom"))
                    bb.set(_q(W, "val"), "single"); bb.set(_q(W, "sz"), "6")
                    bb.set(_q(W, "space"), "0"); bb.set(_q(W, "color"), "000000")
                valign = etree.SubElement(tcpr, _q(W, "vAlign"))
                valign.set(_q(W, "val"), "center")
                p = etree.SubElement(tc, _q(W, "p"))
                ppr = etree.SubElement(p, _q(W, "pPr"))
                sp = etree.SubElement(ppr, _q(W, "spacing"))
                sp.set(_q(W, "before"), "20"); sp.set(_q(W, "after"), "20")
                sp.set(_q(W, "line"), "240"); sp.set(_q(W, "lineRule"), "auto")
                j = etree.SubElement(ppr, _q(W, "jc"))
                j.set(_q(W, "val"), align if ci > 0 else "left")
                r = etree.SubElement(p, _q(W, "r"))
                r.append(self._rpr(bold=(ri == 0 and header), size=font_size))
                for k, line in enumerate(text.split("\n")):
                    if k > 0:
                        etree.SubElement(r, _q(W, "br"))
                    t = etree.SubElement(r, _q(W, "t"))
                    t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
                    t.text = line
        self.body.append(table)
        self._paragraph([self._run("", size=4)], first_indent=False, before=0, after=6, line=1.0)

    # ------------------------------------------------------------------
    # 公式图片
    # ------------------------------------------------------------------
    def add_equation(self, latex: str, number: int, fontsize: float = 14,
                     eq_dir: str | Path | None = None) -> None:
        import re
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # mathtext 使用 \leq/\geq；避免误伤 \left/\ge 之类
        latex = re.sub(r"\\le(?![A-Za-z])", r"\\leq", latex)
        latex = re.sub(r"\\ge(?![A-Za-z])", r"\\geq", latex)

        eq_dir = Path(eq_dir) if eq_dir else Path("report/equations")
        eq_dir.mkdir(parents=True, exist_ok=True)
        path = eq_dir / f"eq_{number:02d}.png"
        fig = plt.figure(figsize=(10, 1.2), dpi=300)
        fig.patch.set_alpha(0.0)
        try:
            fig.text(0.01, 0.5, f"${latex}$", fontsize=fontsize, va="center",
                     ha="left", color="black")
            fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.03,
                        transparent=True)
        except Exception:
            # 兜底：把常见 LaTeX 命令替换为 Unicode，保证报告不中断
            plt.close(fig)
            plain = latex
            for a, b in [(r"\leq", "≤"), (r"\geq", "≥"), (r"\in", "∈"),
                         (r"\forall", "∀"), (r"\sum", "Σ"), (r"\Delta", "Δ"),
                         (r"\lambda", "λ"), (r"\quad", "  "), (r"\cdot", "·"),
                         (r"\lfloor", "⌊"), (r"\rfloor", "⌋"), (r"\succ", "≻"),
                         (r"\rightarrow", "→"), (r"\to", "→"), (r"\le", "≤"),
                         (r"\ge", "≥")]:
                plain = plain.replace(a, b)
            plain = plain.replace("\\", "").replace("{", "").replace("}", "")
            fig = plt.figure(figsize=(10, 1.2), dpi=300)
            fig.patch.set_alpha(0.0)
            fig.text(0.01, 0.5, plain, fontsize=fontsize, va="center",
                     ha="left", color="black", family="DejaVu Sans")
            fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.03,
                        transparent=True)
        plt.close(fig)

        # 用无边框 2 列表格实现“公式居中 + 编号右对齐”
        table = etree.Element(_q(W, "tbl"))
        tblpr = etree.SubElement(table, _q(W, "tblPr"))
        tblw = etree.SubElement(tblpr, _q(W, "tblW"))
        tblw.set(_q(W, "w"), "5000"); tblw.set(_q(W, "type"), "pct")
        borders = etree.SubElement(tblpr, _q(W, "tblBorders"))
        for side in ("top", "bottom", "left", "right", "insideH", "insideV"):
            b = etree.SubElement(borders, _q(W, f"{side}"))
            b.set(_q(W, "val"), "nil")
        grid = etree.SubElement(table, _q(W, "tblGrid"))
        for wcm in (13.6, 1.4):
            gc = etree.SubElement(grid, _q(W, "gridCol"))
            gc.set(_q(W, "w"), str(int(wcm * 567)))
        tr = etree.SubElement(table, _q(W, "tr"))
        # 公式单元格
        tc = etree.SubElement(tr, _q(W, "tc"))
        tcpr = etree.SubElement(tc, _q(W, "tcPr"))
        tcw = etree.SubElement(tcpr, _q(W, "tcW"))
        tcw.set(_q(W, "w"), str(int(13.6 * 567))); tcw.set(_q(W, "type"), "dxa")
        p = etree.SubElement(tc, _q(W, "p"))
        p.append(self._ppr(align="center", first_indent=False, before=2, after=2, line=1.0))
        self._append_image_run(p, path, width_cm=min(13.0, 14.5 * 0.9))
        # 编号单元格
        tc = etree.SubElement(tr, _q(W, "tc"))
        tcpr = etree.SubElement(tc, _q(W, "tcPr"))
        tcw = etree.SubElement(tcpr, _q(W, "tcW"))
        tcw.set(_q(W, "w"), str(int(1.4 * 567))); tcw.set(_q(W, "type"), "dxa")
        p = etree.SubElement(tc, _q(W, "p"))
        p.append(self._ppr(align="right", first_indent=False, before=2, after=2, line=1.0))
        r = etree.SubElement(p, _q(W, "r"))
        r.append(self._rpr(size=11))
        t = etree.SubElement(r, _q(W, "t"))
        t.text = f"({number})"
        self.body.append(table)

    def _append_image_run(self, p: etree._Element, path: Path, width_cm: float) -> None:
        with Image.open(path) as im:
            w_px, h_px = im.size
        height_cm = width_cm * h_px / max(1, w_px)
        rid = self._add_image_rel(path)
        pic_id = self.next_pic
        self.next_pic += 1
        r = etree.SubElement(p, _q(W, "r"))
        drawing = etree.SubElement(r, _q(W, "drawing"))
        inline = etree.SubElement(drawing, _q(WP, "inline"))
        extent = etree.SubElement(inline, _q(WP, "extent"))
        cx = int(width_cm * EMU_PER_CM); cy = int(height_cm * EMU_PER_CM)
        extent.set("cx", str(cx)); extent.set("cy", str(cy))
        docpr = etree.SubElement(inline, _q(WP, "docPr"))
        docpr.set("id", str(pic_id)); docpr.set("name", f"Equation {pic_id}")
        graphic = etree.SubElement(inline, _q(A, "graphic"))
        gd = etree.SubElement(graphic, _q(A, "graphicData"))
        gd.set("uri", "http://schemas.openxmlformats.org/drawingml/2006/picture")
        pic = etree.SubElement(gd, _q(PIC, "pic"))
        nv = etree.SubElement(pic, _q(PIC, "nvPicPr"))
        cnv = etree.SubElement(nv, _q(PIC, "cNvPr"))
        cnv.set("id", str(pic_id)); cnv.set("name", f"Equation {pic_id}")
        etree.SubElement(nv, _q(PIC, "cNvPicPr"))
        bf = etree.SubElement(pic, _q(PIC, "blipFill"))
        blip = etree.SubElement(bf, _q(A, "blip"))
        blip.set(_q(R, "embed"), rid)
        stretch = etree.SubElement(bf, _q(A, "stretch"))
        etree.SubElement(stretch, _q(A, "fillRect"))
        sppr = etree.SubElement(pic, _q(PIC, "spPr"))
        xfrm = etree.SubElement(sppr, _q(A, "xfrm"))
        off = etree.SubElement(xfrm, _q(A, "off"))
        off.set("x", "0"); off.set("y", "0")
        ext = etree.SubElement(xfrm, _q(A, "ext"))
        ext.set("cx", str(cx)); ext.set("cy", str(cy))
        geom = etree.SubElement(sppr, _q(A, "prstGeom"))
        geom.set("prst", "rect")
        etree.SubElement(geom, _q(A, "avLst"))

    # ------------------------------------------------------------------
    # 保存
    # ------------------------------------------------------------------
    def _styles_xml(self) -> bytes:
        s = etree.Element(_q(W, "styles"))
        docdefaults = etree.SubElement(s, _q(W, "docDefaults"))
        rdef = etree.SubElement(docdefaults, _q(W, "rPrDefault"))
        rpr = etree.SubElement(rdef, _q(W, "rPr"))
        fonts = etree.SubElement(rpr, _q(W, "rFonts"))
        fonts.set(_q(W, "ascii"), self.latin_font)
        fonts.set(_q(W, "hAnsi"), self.latin_font)
        fonts.set(_q(W, "eastAsia"), self.default_font)
        sz = etree.SubElement(rpr, _q(W, "sz")); sz.set(_q(W, "val"), "24")
        szcs = etree.SubElement(rpr, _q(W, "szCs")); szcs.set(_q(W, "val"), "24")
        pdef = etree.SubElement(docdefaults, _q(W, "pPrDefault"))
        ppr = etree.SubElement(pdef, _q(W, "pPr"))
        sp = etree.SubElement(ppr, _q(W, "spacing"))
        sp.set(_q(W, "line"), "360"); sp.set(_q(W, "lineRule"), "auto")

        def style(sid: str, name: str, size: float, bold: bool, eastasia: str,
                  align: str = "left", before: float = 0, after: float = 0,
                  outline: int | None = None):
            st = etree.SubElement(s, _q(W, "style"))
            st.set(_q(W, "type"), "paragraph")
            st.set(_q(W, "styleId"), sid)
            nm = etree.SubElement(st, _q(W, "name")); nm.set(_q(W, "val"), name)
            pp = etree.SubElement(st, _q(W, "pPr"))
            sp = etree.SubElement(pp, _q(W, "spacing"))
            sp.set(_q(W, "before"), str(int(before * 20)))
            sp.set(_q(W, "after"), str(int(after * 20)))
            sp.set(_q(W, "line"), "300"); sp.set(_q(W, "lineRule"), "auto")
            j = etree.SubElement(pp, _q(W, "jc")); j.set(_q(W, "val"), align)
            if outline is not None:
                o = etree.SubElement(pp, _q(W, "outlineLvl")); o.set(_q(W, "val"), str(outline))
            rp = etree.SubElement(st, _q(W, "rPr"))
            f = etree.SubElement(rp, _q(W, "rFonts"))
            f.set(_q(W, "ascii"), self.latin_font); f.set(_q(W, "hAnsi"), self.latin_font)
            f.set(_q(W, "eastAsia"), eastasia)
            if bold:
                etree.SubElement(rp, _q(W, "b"))
            z = etree.SubElement(rp, _q(W, "sz")); z.set(_q(W, "val"), str(int(size * 2)))
            zc = etree.SubElement(rp, _q(W, "szCs")); zc.set(_q(W, "val"), str(int(size * 2)))

        style("Normal", "Normal", 12, False, self.default_font)
        style("Heading1", "heading 1", 16, True, "黑体", "center", 14, 8, 0)
        style("Heading2", "heading 2", 14, True, "黑体", "left", 10, 5, 1)
        style("Heading3", "heading 3", 12.5, True, "黑体", "left", 8, 4, 2)
        style("Heading4", "heading 4", 12, True, "黑体", "left", 6, 3, 3)
        return etree.tostring(s, xml_declaration=True, encoding="UTF-8", standalone=True)

    def _footer_xml(self) -> bytes:
        ftr = etree.Element(_q(W, "ftr"))
        p = etree.SubElement(ftr, _q(W, "p"))
        ppr = etree.SubElement(p, _q(W, "pPr"))
        j = etree.SubElement(ppr, _q(W, "jc")); j.set(_q(W, "val"), "center")
        r = etree.SubElement(p, _q(W, "r"))
        r.append(self._rpr(size=9, color="666666"))
        fc = etree.SubElement(r, _q(W, "fldChar")); fc.set(_q(W, "fldCharType"), "begin")
        r = etree.SubElement(p, _q(W, "r"))
        it = etree.SubElement(r, _q(W, "instrText"))
        it.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        it.text = " PAGE "
        r = etree.SubElement(p, _q(W, "r"))
        etree.SubElement(r, _q(W, "fldChar")).set(_q(W, "fldCharType"), "separate")
        r = etree.SubElement(p, _q(W, "r"))
        t = etree.SubElement(r, _q(W, "t")); t.text = "1"
        r = etree.SubElement(p, _q(W, "r"))
        etree.SubElement(r, _q(W, "fldChar")).set(_q(W, "fldCharType"), "end")
        return etree.tostring(ftr, xml_declaration=True, encoding="UTF-8", standalone=True)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        footer_rid = f"rId{self.next_rid}"
        self.next_rid += 1

        # sectPr
        sect = etree.SubElement(self.body, _q(W, "sectPr"))
        fr = etree.SubElement(sect, _q(W, "footerReference"))
        fr.set(_q(W, "type"), "default"); fr.set(_q(R, "id"), footer_rid)
        pg = etree.SubElement(sect, _q(W, "pgSz"))
        pg.set(_q(W, "w"), "11906"); pg.set(_q(W, "h"), "16838")
        mg = etree.SubElement(sect, _q(W, "pgMar"))
        for k, v in (("top", "1440"), ("right", "1440"), ("bottom", "1440"),
                     ("left", "1440"), ("header", "851"), ("footer", "992"), ("gutter", "0")):
            mg.set(_q(W, k), v)

        doc = etree.Element(_q(W, "document"))
        doc.append(self.body)
        document_xml = etree.tostring(doc, xml_declaration=True, encoding="UTF-8", standalone=True)

        content_types = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="{CT}">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Default Extension="png" ContentType="image/png"/>
  <Default Extension="jpeg" ContentType="image/jpeg"/>
  <Default Extension="jpg" ContentType="image/jpeg"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
  <Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>
  <Override PartName="/word/footer1.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"/>
  <Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>
  <Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>
</Types>"""
        root_rels = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="{REL}">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>
  <Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/>
</Relationships>"""
        doc_rels = [(
            "rId1",
            "http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles",
            "styles.xml",
        )]
        for rid, target in self.media_rels:
            doc_rels.append((rid, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image", target))
        doc_rels.append((footer_rid, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer", "footer1.xml"))
        doc_rels_xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="{REL}">
""" + "\n".join(
            f'  <Relationship Id="{rid}" Type="{typ}" Target="{target}"/>' for rid, typ, target in doc_rels
        ) + "\n</Relationships>"
        core = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
  <dc:title>智算中心训练任务算力调度建模报告</dc:title>
  <dc:creator>建模项目</dc:creator>
  <cp:lastModifiedBy>建模项目</cp:lastModifiedBy>
  <dcterms:created xsi:type="dcterms:W3CDTF">2026-01-01T00:00:00Z</dcterms:created>
</cp:coreProperties>"""
        app = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties" xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes">
  <Application>Microsoft Office Word</Application>
</Properties>"""
        settings = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:settings xmlns:w="{W}"><w:zoom w:percent="100"/><w:defaultTabStop w:val="420"/></w:settings>"""

        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("[Content_Types].xml", content_types)
            z.writestr("_rels/.rels", root_rels)
            z.writestr("word/document.xml", document_xml)
            z.writestr("word/styles.xml", self._styles_xml())
            z.writestr("word/footer1.xml", self._footer_xml())
            z.writestr("word/settings.xml", settings)
            z.writestr("word/_rels/document.xml.rels", doc_rels_xml)
            z.writestr("docProps/core.xml", core)
            z.writestr("docProps/app.xml", app)
            for name, data in self.media:
                z.writestr(f"word/media/{name}", data)
        return path
