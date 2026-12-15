"""도면 하나의 BOM 추출·검수 결과를 그림으로 만든다 (보고서·제안서용, 2026-12-15).

정답지를 쓰지 않는다. 표의 모든 값은 프로그램이 계산한 결과다 (손으로 쓴 값 없음).

실행 (C:\\draw_code 에서):
  uv run python -m explore.tools.report_img               # 테스트 도면 6개 전부
  uv run python -m explore.tools.report_img 88500         # 도면 하나 (번호, case_0702, 또는 PDF 경로)

출력 (C:\\draw_code_test_data\\review_img\\, 고객 도면이라 git 밖. {시각} = 실행 시각 20261215_143000)
  {도면}_검수결과_한장_{시각}.png : 3840×2160 (16:9 슬라이드 한 장). 왼쪽 BOM 도면 + 오른쪽 요약 카드·결과 표
  {도면}_BOM_{시각}.png           : 왼쪽 BOM 도면만
  {도면}_결과표_{시각}.png        : 오른쪽 요약 카드·결과 표만 (행 전부)
  한 장짜리는 표가 넘치면 우선순위(검수 필요 → 신뢰도 → 교체 → 삭제) 앞 행만 넣고 "외 N건"을 적는다

데이터 출처
  검수 필요 (빨강)  : review_img.find_errors (규칙 위반)
  신뢰도 확인 (노랑): review_img.find_low_scores (신뢰도 90점 이하, bom/confidence/score.py)
  교체 (파랑)       : 상위 품번에 취소선 + 새 품번 (run.parents) / 하위 품번 칸에 취소선 + 취소 안 된 새 품번
  삭제 (회색)       : 상위 품번에 취소선만 (run.parents, 하위 수량 열에 세로 취소선) / 하위 행 품번 칸이 전부 취소 (review_img._is_struck, 삭제된 상위에만 쓰인 행은 뺌)
  리비전            : run.revs (행에 붙은 삼각형 숫자)
  신뢰도            : bom.confidence.score.score_of (칸 신호). 감점 이유는 내부용이라 표시하지 않는다
로고: C:\\draw_code_test_data\\report_assets\\logo.png (git 밖)
"""
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw, ImageFont

from bom.confidence.score import CHECK, score_of
from bom.dictionary.glyphs import load_glyph_dict, strokes_by_cell, text_height
from bom.read_text.ocr import Ocr
from bom.strikes.revisions import rev_text
from bom.strikes.rules import STRUCK
from explore.tools.demo_common import INO_COL, PART_NO_COL, Run, cell_value, find_pdf, label, run_pipeline
from explore.tools.demo_compare import TEST_KEYS
from explore.tools.review_img import (OUT_DIR, YELLOW, _bom_rect, _cell_rect, _hide_outside, _is_struck,
                                      _parent_no, _parent_rect, find_errors, find_low_scores, is_deleted_parent,
                                      parent_where)

LOGO = Path(r"C:\draw_code_test_data\report_assets\logo.png")
FONT_R, FONT_B = r"C:\Windows\Fonts\malgun.ttf", r"C:\Windows\Fonts\malgunbd.ttf"
W, H = 3840, 2160                       # 한 장짜리 크기 (16:9)
MAX_ROWS = 10                           # 한 장짜리 표에 넣을 최대 행 수
HI_ZOOM_PX = 5000                       # 도면을 그릴 때 긴 변 px (잘라낸 칸이 선명하도록 크게)

# 색 (RGB)
NAVY, TEXT, GREY_T, LINE = (32, 48, 77), (31, 45, 61), (90, 107, 125), (208, 219, 229)
RED, RED_BG, RED_T = (224, 20, 20), (255, 241, 240), (176, 13, 13)
AMBER, AMBER_BG, AMBER_T = (240, 170, 0), (255, 248, 225), (150, 100, 0)
BLUE, BLUE_BG, BLUE_T = (29, 95, 190), (238, 245, 253), (23, 79, 159)
GREY, GREY_BG, GREY_TAG = (90, 98, 110), (245, 246, 248), (68, 76, 87)
PURPLE, GREEN = (125, 60, 190), (44, 154, 91)

# 상태 → (표시 글자, 진한 색, 행 배경, 배지 글자색)
KINDS = {
    "error": ("검수 필요", RED, RED_BG, RED_T),
    "low": ("신뢰도 확인", AMBER, AMBER_BG, AMBER_T),
    "replace": ("교체", BLUE, BLUE_BG, BLUE_T),
    "delete": ("삭제", GREY, GREY_BG, GREY_TAG),
}

# 규칙 위반 이유 → (내용 문장, 확인 문장). {v} = 읽은 값
ERROR_TEXT = {
    "수량이 숫자나 '-'가 아님": ("수량 형식 오류", ""),
    "수량이 비어 있음 (다른 빈칸은 '-'로 표시됨)": ("수량 미기재", ""),
    "품번 형식이 다름": ("품번 형식 불일치 ({v})", "품번 확인 요망"),
    "같은 품번이 또 있음": ("품번 중복 ({v})", "중복 등록 여부 확인 요망"),
    "I/NO가 비어 있음": ("I/NO 미기재", "누락 여부 확인 요망"),
    "품명이 비어 있음": ("품명 미기재", "누락 여부 확인 요망"),
    "리비전 숫자를 못 읽음": ("리비전 번호 판독 불가", "리비전 번호 확인 요망"),
}
LOW_CHECK = "판독값 확인 요망"


@dataclass
class Item:
    """결과 표 한 행 = 도면에 번호를 붙일 것 하나"""
    kind: str                 # error / low / replace / delete
    where: str                # 위치 (줄바꿈 \n 가능)
    rects: list               # 칠할 네모들 (PDF 좌표). [0]이 대표 (잘라낸 그림·번호 위치)
    content: list             # [(글자, 모양)] 모양: "" 보통 / "b" 굵게 / "s" 취소선
    check: str = ""           # 확인 문장 (빨강)
    rev: str = ""             # 리비전 숫자 ("08,07")
    score: int | None = None  # 신뢰도 (없으면 -)
    wide: bool = False        # 잘라낸 그림을 옆 칸까지 넓게 (수량 칸)
    no: int = 0
    strike: list = field(default_factory=list)  # 세로 취소선을 그을 네모 (삭제된 상위의 하위 수량 열)


# ── ① 표에 넣을 행 모으기 ─────────────────────────────────────────────

def _key(rect) -> tuple:
    return tuple(round(v, 1) for v in rect)


def _locate(run: Run) -> dict:
    """네모 → 칸 위치 ("cell", 행, 열) / ("parent", j). 오류 칸의 신뢰도·리비전·위치를 찾을 때 씀"""
    where = {}
    for c in run.grid.cells:
        if c.row > 0:
            where.setdefault(_key((c.x_min, c.y_min, c.x_max, c.y_max)), ("cell", c.row, c.col))
    for j in range(len(run.links)):
        where.setdefault(_key(_parent_rect(run, j)), ("parent", j))
    return where


def _parent_rev(run: Run, j: int) -> str:
    ln = run.links[j]
    return rev_text(run.revs.get((run.areas[ln.connector.box_side].box_side, ln.box_row), []))


def _child_where(run: Run, row: int, col: int) -> str:
    no = cell_value(run, row, INO_COL) or f"{row}행"
    for j, ln in enumerate(run.links):
        if ln.col == col:
            return f"하위 {no}\n상위 {_parent_no(run, j) or '?'}"
    return f"하위 {no}"


def _info(run: Run, loc) -> tuple[str, str, int | None, bool]:
    """칸 위치 → (위치 글자, 리비전, 신뢰도, 수량 칸인가)"""
    if loc is None:
        return "", "", None, False
    if loc[0] == "parent":
        j = loc[1]
        return parent_where(run, j), _parent_rev(run, j), score_of(run.parent_signals[j])[0], False
    _, r, c = loc
    is_qty = any(ln.col == c for ln in run.links)
    return (_child_where(run, r, c), rev_text(run.revs.get((None, r), [])),
            score_of(run.signals.get((r, c), {}))[0], is_qty)


def collect_items(run: Run) -> list[Item]:
    """결과 표 행 전부 (검수 필요 → 신뢰도 확인 → 교체 → 삭제 순)"""
    loc_of = _locate(run)
    errors = find_errors(run)
    items = []
    for e in errors + find_low_scores(run, errors):
        loc = loc_of.get(_key(e.rect))
        where, rev, score, is_qty = _info(run, loc)
        rects = [e.rect] + list(e.extra)
        if e.color == YELLOW:
            items.append(Item("low", where or e.where, rects, [("판독값 ", ""), (e.value or "(빈칸)", "b")],
                              LOW_CHECK, rev, score, is_qty))
        else:
            text, check = ERROR_TEXT.get(e.reason, (e.reason, ""))
            items.append(Item("error", where or e.where, rects, [(text.format(v=e.value or "(빈칸)"), "")],
                              check, rev, score, is_qty))

    replaced, deleted = [], []
    for j, ln in enumerate(run.links):
        part_no, _, dead = run.parents[j]
        if not dead:
            continue
        area = run.areas[ln.connector.box_side]
        row = pymupdf.Rect(area.col_xs[0], area.row_ys[ln.box_row], area.col_xs[-1], area.row_ys[ln.box_row + 1])
        info = (parent_where(run, j), [_parent_rect(run, j), row])
        score = score_of(run.parent_signals[j])[0]
        if part_no:
            replaced.append(Item("replace", *info, [(", ".join(dead), "s"), ("  →  ", ""), (part_no, "b")],
                                 rev=_parent_rev(run, j), score=score))
        else:
            g = run.grid                            # 하위 수량 열 전체 (머리행 제외)
            col = pymupdf.Rect(g.col_xs[ln.col], g.row_ys[1], g.col_xs[ln.col + 1], g.row_ys[run.n_rows])
            deleted.append(Item("delete", *info, [("상위 BOM 삭제  ", ""), (", ".join(dead), "s")],
                                "하위 수량 열 일괄 취소", rev=_parent_rev(run, j), score=score, strike=[col]))
    last_col = min(len(run.grid.col_xs) - 1, 4)
    for r in range(1, run.n_rows):
        full, alive, statuses = run.cells.get((r, PART_NO_COL), ("", "", set()))
        row = pymupdf.Rect(run.grid.col_xs[0], run.grid.row_ys[r], run.grid.col_xs[last_col], run.grid.row_ys[r + 1])
        if STRUCK in statuses and alive.strip():        # 하위 품번 교체: 취소선 + 새 품번 (취소 안 된 줄)
            old = full.replace(alive, "").strip() or full
            replaced.append(Item("replace", f"하위 {cell_value(run, r, INO_COL) or f'{r}행'}",
                                 [_cell_rect(run, r, PART_NO_COL), row],
                                 [(old, "s"), ("  →  ", ""), (alive.strip(), "b")],
                                 rev=rev_text(run.revs.get((None, r), [])),
                                 score=score_of(run.signals.get((r, PART_NO_COL), {}))[0]))
            continue
        if not _is_struck(run, r, PART_NO_COL):
            continue
        used = [j for j, ln in enumerate(run.links) if run.cells.get((r, ln.col), ("",))[0].strip() not in ("", "-")]
        if used and all(is_deleted_parent(run, j) for j in used):
            continue                                # 삭제된 상위에만 쓰인 행: 상위 삭제에 딸린 것이라 따로 적지 않음
        deleted.append(Item("delete", f"하위 {cell_value(run, r, INO_COL) or f'{r}행'}",
                            [_cell_rect(run, r, PART_NO_COL), row], [("부품 행 삭제  ", ""), (full, "s")],
                            rev=rev_text(run.revs.get((None, r), [])),
                            score=score_of(run.signals.get((r, PART_NO_COL), {}))[0]))
    items += replaced + deleted
    for i, it in enumerate(items, 1):
        it.no = i
    return items


# ── ② 그리기 도구 ─────────────────────────────────────────────────────

_fonts = {}


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    key = (size, bold)
    if key not in _fonts:
        _fonts[key] = ImageFont.truetype(FONT_B if bold else FONT_R, size)
    return _fonts[key]


def text_w(s: str, f) -> float:
    return f.getlength(s)


def draw_runs(d: ImageDraw.ImageDraw, x: float, y: float, runs: list, size: int, max_w: float,
              color=TEXT) -> float:
    """[(글자, 모양)]을 한 줄로 그림. 넘치면 글자를 줄여 맞춤. 그린 끝 x"""
    while size > 18 and sum(text_w(t, font(size, m == "b")) for t, m in runs) > max_w:
        size -= 2
    for t, m in runs:
        f = font(size, m == "b")
        col = (122, 132, 144) if m == "s" else color
        d.text((x, y), t, font=f, fill=col, anchor="lm")
        w = text_w(t, f)
        if m == "s" and t.strip():
            d.line([(x, y + 2), (x + w, y + 2)], fill=col, width=max(2, size // 14))
        x += w
    return x


def triangle(d: ImageDraw.ImageDraw, cx: float, cy: float, s: float, t: str) -> None:
    pts = [(cx, cy - s * 0.55), (cx + s * 0.55, cy + s * 0.45), (cx - s * 0.55, cy + s * 0.45)]
    d.polygon(pts, fill=(243, 235, 251), outline=PURPLE, width=max(2, int(s / 18)))
    d.text((cx, cy + s * 0.14), t, font=font(int(s * 0.42), True), fill=(95, 42, 150), anchor="mm")


def badge(d: ImageDraw.ImageDraw, x: float, cy: float, t: str, fg, bg, size: int) -> None:
    f = font(size, True)
    w = text_w(t, f)
    d.rounded_rectangle([x, cy - size * 0.95, x + w + size * 1.4, cy + size * 0.95], radius=size, fill=bg)
    d.text((x + size * 0.7, cy), t, font=f, fill=fg, anchor="lm")


def circle_no(d: ImageDraw.ImageDraw, cx: float, cy: float, r: float, n: int, color) -> None:
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color, outline=(255, 255, 255), width=max(2, int(r / 9)))
    d.text((cx, cy), str(n), font=font(int(r * 1.15), True), fill=(255, 255, 255), anchor="mm")


# ── ③ 왼쪽: BOM 도면 ──────────────────────────────────────────────────

@dataclass
class Drawing:
    """도면 BOM 부분을 크게 그린 그림 + PDF 좌표 → 그림 px 변환"""
    image: Image.Image
    clip: pymupdf.Rect
    zoom: float

    def px(self, r) -> list[float]:
        r = pymupdf.Rect(r)
        z = self.zoom
        return [(r.x0 - self.clip.x0) * z, (r.y0 - self.clip.y0) * z, (r.x1 - self.clip.x0) * z,
                (r.y1 - self.clip.y0) * z]


def render_bom(pdf: Path, run: Run) -> Drawing:
    """review_img.save_image와 같은 방식으로 BOM 부분만 잘라 그림 (BOM 밖은 흰색으로 가림)"""
    src = pymupdf.open(str(pdf))
    height = text_height(strokes_by_cell(run.grid, run.lines))
    clip = (_bom_rect(run) + (-height, -height, height, height)) & src[0].rect
    doc = pymupdf.open()
    page = doc.new_page(width=clip.width, height=clip.height)
    page.show_pdf_page(page.rect, src, 0, clip=clip)
    _hide_outside(page, run, clip, height)
    zoom = HI_ZOOM_PX / max(clip.width, clip.height)
    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom))
    image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    doc.close()
    src.close()
    return Drawing(image, clip, zoom)


def marked_bom(drawing: Drawing, items: list[Item]) -> Image.Image:
    """도면 위에 상태별 색 네모와 번호를 그림"""
    base = drawing.image.convert("RGBA")
    over = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    lw = max(3, int(base.width / 900))
    for it in reversed(items):                      # 앞 번호(검수 필요)가 위에 오도록 뒤에서부터
        color = KINDS[it.kind][1]
        boxes = it.rects[1:] if it.kind in ("replace", "delete") else it.rects
        for r in boxes:
            d.rectangle(drawing.px(r), fill=color + (55,), outline=color + (255,), width=lw * (2 if it.kind == "error" else 1))
    out = Image.alpha_composite(base, over)
    d = ImageDraw.Draw(out)
    for it in items:                                # 삭제된 상위의 하위 수량 열: 세로로 한 줄 취소선
        for r in it.strike:
            x0, y0, x1, y1 = drawing.px(r)
            d.line([((x0 + x1) / 2, y0), ((x0 + x1) / 2, y1)], fill=GREY, width=lw * 2)
    rad = base.width / 75
    placed = []                                     # 이미 그린 번호 중심 (겹치면 왼쪽으로 비켜 그림)
    for it in items:
        x0, y0, x1, y1 = drawing.px(it.rects[0])
        if it.kind in ("replace", "delete"):        # 행 오른쪽 끝 바깥
            x0, y0, x1, y1 = drawing.px(it.rects[-1])
            cx, cy = x1 + rad * 1.1, (y0 + y1) / 2
        else:                                       # 칸 왼쪽 위
            cx, cy = x0 - rad * 0.9, y0 - rad * 0.6
        cx = min(max(cx, rad), base.width - rad)
        cy = min(max(cy, rad), base.height - rad)
        while any((cx - px) ** 2 + (cy - py) ** 2 < (rad * 2.1) ** 2 for px, py in placed) and cx > rad * 3:
            cx -= rad * 2.2
        placed.append((cx, cy))
        circle_no(d, cx, cy, rad, it.no, KINDS[it.kind][1])
    return out.convert("RGB")


def crop_cell(drawing: Drawing, it: Item) -> Image.Image:
    """결과 표의 '도면 원본' 칸: 대표 칸을 잘라냄. 수량 칸은 양옆 칸까지 넓게 + 빨간 테두리"""
    img = drawing.image
    x0, y0, x1, y1 = drawing.px(it.rects[0])
    cw, ch = x1 - x0, y1 - y0
    if it.wide:
        img = img.copy()
        ImageDraw.Draw(img).rectangle([x0, y0, x1, y1], outline=KINDS[it.kind][1], width=max(3, int(ch / 12)))
        x0, x1 = x0 - cw * 2.5, x1 + cw * 2.5
    box = [max(0, int(x0)), max(0, int(y0 - ch * 0.08)), min(img.width, int(x1)), min(img.height, int(y1 + ch * 0.08))]
    return img.crop(box)


# ── ④ 오른쪽: 요약 카드 + 결과 표 ─────────────────────────────────────

COLS = [("No", 110), ("상태", 260), ("위치", 300), ("도면 원본", 440), ("리비전", 170), ("내용", 0), ("신뢰도", 230)]


def _row_h(it: Item) -> int:
    return 190 if it.kind in ("error", "low") else 150


def table_height(items: list[Item]) -> int:
    return 90 + sum(_row_h(it) for it in items)


def draw_cards(d: ImageDraw.ImageDraw, x: int, y: int, w: int, items: list[Item], run: Run, name: str) -> int:
    """제목 + 요약 카드 4개. 다 그린 아래 y"""
    d.text((x, y), name, font=font(80, True), fill=(23, 69, 106), anchor="lt")
    tw = text_w(name, font(80, True))
    n_rows = run.n_rows - 1
    d.text((x + tw + 40, y + 52), f"상위 BOM {len(run.links)}개 · 하위 부품 {n_rows}행", font=font(48),
           fill=GREY_T, anchor="ls")
    y += 140
    n_rev = sum(len(ms) for ms in run.revs.values())
    count = lambda k: sum(it.kind == k for it in items)
    cards = [("검수 필요", count("error"), RED), ("신뢰도 확인", count("low"), AMBER), ("삭제", count("delete"), GREY),
             ("교체", count("replace"), BLUE), ("리비전 표시", n_rev, PURPLE)]
    gap = 24
    cw = (w - gap * (len(cards) - 1)) / len(cards)
    for i, (t, n, c) in enumerate(cards):
        cx = x + i * (cw + gap)
        d.rectangle([cx, y, cx + cw, y + 150], outline=(213, 222, 231), width=3)
        d.rectangle([cx, y, cx + 12, y + 150], fill=c)
        nw = text_w(str(n), font(76, True))
        draw_runs(d, cx + 44, y + 75, [(t, "")], 42, cw - nw - 100, (68, 84, 106))
        d.text((cx + cw - 36, y + 75), str(n), font=font(76, True), fill=RED_T if c == RED and n else TEXT, anchor="rm")
    return y + 190


def draw_table(canvas: Image.Image, x: int, y: int, w: int, items: list[Item], drawing: Drawing) -> int:
    d = ImageDraw.Draw(canvas)
    flex = w - sum(cw for _, cw in COLS)
    widths = [cw or flex for _, cw in COLS]
    xs = [x]
    for cw in widths:
        xs.append(xs[-1] + cw)
    d.rectangle([x, y, x + w, y + 90], fill=(23, 69, 106))
    for (t, _), cx in zip(COLS, xs):
        d.text((cx + 24, y + 45), t, font=font(44, True), fill=(255, 255, 255), anchor="lm")
    y += 90
    for it in items:
        rh = _row_h(it)
        label_t, color, bg, fg = KINDS[it.kind]
        d.rectangle([x, y, x + w, y + rh], fill=bg)
        d.line([(x, y + rh), (x + w, y + rh)], fill=LINE, width=3)
        cy = y + rh / 2
        circle_no(d, xs[0] + 55, cy, 38, it.no, color)
        badge(d, xs[1] + 16, cy, label_t, fg, (255, 255, 255) if it.kind == "delete" else
              {"error": (255, 213, 210), "low": (255, 233, 170), "replace": (220, 234, 250)}[it.kind], 38)
        lines = it.where.split("\n")
        for k, line in enumerate(lines):
            draw_runs(d, xs[2] + 24, cy + (k - (len(lines) - 1) / 2) * 58, [(line, "")], 44, widths[2] - 40)
        # 도면 원본 (잘라낸 칸)
        crop = crop_cell(drawing, it)
        bw, bh = widths[3] - 48, rh - 50
        s = min(bw / crop.width, bh / crop.height)
        crop = crop.resize((max(1, int(crop.width * s)), max(1, int(crop.height * s))), Image.LANCZOS)
        px, py = int(xs[3] + 24), int(cy - crop.height / 2)
        canvas.paste(crop, (px, py))
        d.rectangle([px - 2, py - 2, px + crop.width + 2, py + crop.height + 2], outline=(213, 222, 231), width=2)
        # 리비전
        revs = [t for t in it.rev.split(",") if t][:2]
        if revs:
            step = 90
            for k, t in enumerate(revs):
                triangle(d, xs[4] + widths[4] / 2 + (k - (len(revs) - 1) / 2) * step, cy, 80, t)
        else:
            d.text((xs[4] + widths[4] / 2, cy), "없음", font=font(38), fill=(149, 160, 171), anchor="mm")
        # 내용 + 확인 문장
        if it.check:
            draw_runs(d, xs[5] + 24, cy - 32, it.content, 46, widths[5] - 48)
            draw_runs(d, xs[5] + 24, cy + 36, [(it.check, "b")], 46, widths[5] - 48,
                      RED_T if it.kind in ("error", "low") else GREY_T)
        else:
            draw_runs(d, xs[5] + 24, cy, it.content, 46, widths[5] - 48)
        # 신뢰도 (숫자 + 막대, 90점 이하 노랑)
        if it.score is None:
            d.text((xs[6] + 24, cy), "-", font=font(52, True), fill=GREY_T, anchor="lm")
        else:
            bar = AMBER if it.score <= CHECK else GREEN
            d.text((xs[6] + 24, cy - 14), str(it.score), font=font(64, True), fill=AMBER_T if it.score <= CHECK else (28, 122, 69),
                   anchor="ls")
            bx0, bx1 = xs[6] + 24, xs[6] + widths[6] - 30
            d.rounded_rectangle([bx0, cy + 8, bx1, cy + 24], radius=8, fill=(223, 229, 234))
            d.rounded_rectangle([bx0, cy + 8, bx0 + (bx1 - bx0) * it.score / 100, cy + 24], radius=8, fill=bar)
        y += rh
    return y


def draw_legend(d: ImageDraw.ImageDraw, x: int, y: int) -> None:
    for t, c in (("검수 필요", RED), ("신뢰도 90점 이하", AMBER), ("삭제", GREY), ("교체", BLUE)):
        d.rectangle([x, y - 20, x + 40, y + 20], outline=c, width=6, fill=tuple(min(255, v + 170) for v in c))
        d.text((x + 56, y), t, font=font(42), fill=(68, 84, 106), anchor="lm")
        x += 56 + text_w(t, font(42)) + 60


def draw_header(canvas: Image.Image) -> None:
    d = ImageDraw.Draw(canvas)
    d.polygon([(0, 0), (3120, 0), (2930, 200), (0, 200)], fill=NAVY)
    d.text((96, 100), "BOM 추출 및 검수 결과", font=font(84, True), fill=(255, 255, 255), anchor="lm")
    for i in range(760):                            # 오른쪽 위 띠 (파랑 → 청록)
        t = i / 760
        d.line([(W - 760 + i, 0), (W - 760 + i, 30)], fill=(int(74 + 37 * t), int(108 + 87 * t), int(179 + 10 * t)))
    if LOGO.exists():
        logo = Image.open(LOGO).convert("RGBA")
        logo = logo.resize((int(logo.width * 124 / logo.height), 124), Image.LANCZOS)
        canvas.paste(logo, (W - logo.width - 100, 54), logo)


# ── ⑤ 세 그림 만들기 ──────────────────────────────────────────────────

def make_images(pdf: Path, run: Run, stamp: str) -> list[Path]:
    name = label(pdf)
    items = collect_items(run)
    drawing = render_bom(pdf, run)
    bom = marked_bom(drawing, items)
    outs = []

    # 1) 한 장짜리
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    draw_header(canvas)
    d = ImageDraw.Draw(canvas)
    lx, ly, lw, lh = 96, 250, 1500, H - 250 - 140
    s = min(lw / bom.width, lh / bom.height)
    left = bom.resize((int(bom.width * s), int(bom.height * s)), Image.LANCZOS)
    canvas.paste(left, (lx, ly))
    d.rectangle([lx - 2, ly - 2, lx + left.width + 2, ly + left.height + 2], outline=(204, 214, 224), width=3)
    draw_legend(d, lx, ly + left.height + 60)
    rx = lx + lw + 70
    rw = W - rx - 96
    y = draw_cards(d, rx, 250, rw, items, run, name)
    room = H - 80 - y
    shown = []
    for it in items:
        if len(shown) >= MAX_ROWS or table_height(shown + [it]) > room - (70 if len(items) > len(shown) + 1 else 0):
            break
        shown.append(it)
    y = draw_table(canvas, rx, y, rw, shown, drawing)
    if len(shown) < len(items):
        d.text((rx + 24, y + 45), f"외 {len(items) - len(shown)}건: 결과표 별첨 참조", font=font(42), fill=GREY_T, anchor="lm")
    outs.append(OUT_DIR / f"{name}_검수결과_한장_{stamp}.png")
    canvas.save(outs[-1])

    # 2) BOM 도면만
    pad = 60
    s = min(1.0, 4000 / max(bom.width, bom.height))
    only = bom.resize((int(bom.width * s), int(bom.height * s)), Image.LANCZOS)
    canvas = Image.new("RGB", (only.width + pad * 2, only.height + pad * 2 + 100), (255, 255, 255))
    canvas.paste(only, (pad, pad))
    draw_legend(ImageDraw.Draw(canvas), pad, pad + only.height + 60)
    outs.append(OUT_DIR / f"{name}_BOM_{stamp}.png")
    canvas.save(outs[-1])

    # 3) 결과표만 (행 전부)
    tw = 2400
    canvas = Image.new("RGB", (tw + 192, 120 + 330 + table_height(items) + 80), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    y = draw_cards(d, 96, 80, tw, items, run, name)
    draw_table(canvas, 96, y, tw, items, drawing)
    outs.append(OUT_DIR / f"{name}_결과표_{stamp}.png")
    canvas.save(outs[-1])
    return outs


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")   # Windows 터미널(cp949)에서 ✓ 등 글자 오류 방지
    glyphs, ocr = load_glyph_dict(), Ocr("en")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
    for key in sys.argv[1:] or TEST_KEYS:
        pdf = find_pdf(key)
        run = run_pipeline(pdf, glyphs, ocr)
        if run is None:
            print(f"✗ {label(pdf)}: BOM 표를 못 찾음")
            continue
        items = collect_items(run)
        counts = {k: sum(it.kind == k for it in items) for k in KINDS}
        print(f"{label(pdf)}: 검수 필요 {counts['error']} · 신뢰도 확인 {counts['low']} · 교체 {counts['replace']}"
              f" · 삭제 {counts['delete']} · 리비전 {sum(len(ms) for ms in run.revs.values())}")
        for out in make_images(pdf, run, stamp):
            print(f"  → {out}")


if __name__ == "__main__":
    main()
