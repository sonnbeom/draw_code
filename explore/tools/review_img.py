"""도면에서 BOM(상위 + 하위)만 잘라, 오류 칸을 빨갛게 표시한 이미지를 만든다 (2026-12-10).

정답지를 쓰지 않는다. 도면에 그려진 값이 아래 규칙에 어긋나는 칸만 표시하고, 이유를 이미지 아래에 적는다.
오류 칸이 없는 도면은 이미지를 만들지 않는다.

실행 (C:\\draw_code 에서):
  uv run python -m explore.tools.review_img               # 테스트 도면 6개 전부
  uv run python -m explore.tools.review_img 88500         # 도면 하나 (번호, case_0702, 또는 PDF 경로)
저장: C:\\draw_code_test_data\\review_img\\{도면}_확인필요_{실행 시각 20261215_143000}.png (고객 도면이라 git 밖)

빨강 = 규칙 위반 (아래 오류 규칙) / 노랑 = 신뢰도 90점 이하 (bom/confidence/score.py, 점수를 함께 표시)

오류 규칙 (find_errors)
  - 수량   : 숫자나 '-'가 아님 / 다른 빈칸은 '-'인데 이 칸만 비어 있음
  - 품번   : 형식이 다름 (상위·하위). 중복 검사는 보류
  - 품명, I/NO : 비어 있음
  - 리비전 : 삼각형 안 숫자를 못 읽음
  - 삭제된 상위의 하위 수량 열은 검사하지 않음 (상위 삭제 = 그 열 전체 취소로 봄)
  취소된 행·취소된 수량은 검사하지 않는다
"""
import re
import sys
from datetime import datetime
# from collections import Counter   # 품번 중복 규칙 보류
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

from bom.confidence.score import CHECK, score_of
from bom.dictionary.glyphs import load_glyph_dict, strokes_by_cell, text_height
from bom.read_text.ocr import Ocr
from bom.strikes.revisions import REVIEW
from bom.strikes.rules import STRUCK
from explore.tools.demo_common import INO_COL, NAME_COL, PART_NO_COL, Run, cell_value, find_pdf, label, run_pipeline
from explore.tools.demo_compare import TEST_KEYS

OUT_DIR = Path(r"C:\draw_code_test_data\review_img")
FONT = {"fontname": "malgun", "fontfile": r"C:\Windows\Fonts\malgun.ttf"}   # 한글 글꼴
PART_NO_FORM = re.compile(r"[0-9A-Z]{5}-?[0-9A-Z]{5,}")                     # 88500-NR050
QTY_FORM = re.compile(r"\d+|-")
RED, YELLOW, WHITE, BLACK = (1, 0, 0), (1, 0.75, 0), (1, 1, 1), (0, 0, 0)
MAX_PX, MAX_ZOOM = 6000, 4    # 이미지 긴 변의 최대 px, PDF 1pt를 최대 몇 px로


@dataclass
class ErrorCell:
    """빨갛게 칠할 칸 하나"""
    rect: pymupdf.Rect   # 칠할 네모 (PDF 좌표)
    where: str           # 위치 설명 (예: 하위 I/NO 23 수량)
    value: str           # 읽은 값
    reason: str          # 오류 이유
    color: tuple = RED   # 빨강 = 규칙 위반, 노랑 = 신뢰도 90점 이하
    extra: list = field(default_factory=list)   # 같은 번호로 함께 칠할 칸들


# ── ① 오류 칸 찾기 ─────────────────────────────────────────────────────

def _cell_rect(run: Run, row: int, col: int) -> pymupdf.Rect:
    cell = next(c for c in run.grid.cells if c.row == row and c.col <= col < c.col + c.col_span)
    return pymupdf.Rect(cell.x_min, cell.y_min, cell.x_max, cell.y_max)


def _is_struck(run: Run, row: int, col: int) -> bool:
    """칸의 글자가 전부 취소됐는가 (취소 후 새 값이 있으면 False)"""
    _, alive, statuses = run.cells.get((row, col), ("", "", set()))
    return STRUCK in statuses and not alive.strip()


def _parent_no(run: Run, j: int) -> str:
    """j번째 상위의 품번 (삭제된 상위면 옛 품번)"""
    part_no, _, dead = run.parents[j]
    return part_no or (dead[0] if dead else "")


def parent_where(run: Run, j: int) -> str:
    """상위 위치 글자: I/NO가 있으면 상위 I/NO 번호, 없으면(1열 박스) 위에서 센 행 순번"""
    ino = run.parent_inos[j] if j < len(run.parent_inos) else ""
    return f"상위 I/NO {ino}" if ino else f"상위 {run.links[j].box_row + 1}번째 행"


def is_deleted_parent(run: Run, j: int) -> bool:
    """상위가 삭제됨 (취소선만 있고 새 품번 없음). 이 상위의 하위 수량 열은 통째로 취소 처리하고 검사하지 않음"""
    part_no, _, dead = run.parents[j]
    return bool(dead) and not part_no


def _quantity_errors(run: Run, rows: list[int]) -> list[ErrorCell]:
    values = {(r, j): cell_value(run, r, ln.col) for r in rows for j, ln in enumerate(run.links)
              if not _is_struck(run, r, ln.col) and not is_deleted_parent(run, j)}
    uses_dash = "-" in values.values()      # 빈칸을 '-'로 적는 도면인가
    errors = []
    for (r, j), value in values.items():
        if not value:
            reason = "수량이 비어 있음 (다른 빈칸은 '-'로 표시됨)" if uses_dash else ""
        else:
            reason = "" if QTY_FORM.fullmatch(value) else "수량이 숫자나 '-'가 아님"
        if reason:
            where = f"하위 I/NO {cell_value(run, r, INO_COL)} · 상위 {_parent_no(run, j)}의 수량"
            errors.append(ErrorCell(_cell_rect(run, r, run.links[j].col), where, value, reason))
    return errors


def _row_errors(run: Run, rows: list[int]) -> list[ErrorCell]:
    """하위 행의 I/NO · 품번 · 품명"""
    part_nos = {r: cell_value(run, r, PART_NO_COL).upper() for r in rows}
    # counts = Counter(part_nos.values())   # 품번 중복 규칙 보류
    errors = []

    def add(row: int, col: int, name: str, value: str, reason: str) -> None:
        where = f"하위 I/NO {cell_value(run, row, INO_COL) or '?'} {name}"
        errors.append(ErrorCell(_cell_rect(run, row, col), where, value, reason))

    for r, part_no in part_nos.items():
        if not cell_value(run, r, INO_COL):
            add(r, INO_COL, "I/NO", "", "I/NO가 비어 있음")
        if not PART_NO_FORM.fullmatch(part_no):
            add(r, PART_NO_COL, "품번", part_no, "품번 형식이 다름")
        # 품번 중복 규칙은 공식 규칙이 아니라 보류 (2026-12-15)
        # elif counts[part_no] > 1:
        #     add(r, PART_NO_COL, "품번", part_no, "같은 품번이 또 있음")
        if not cell_value(run, r, NAME_COL):
            add(r, NAME_COL, "품명", "", "품명이 비어 있음")
    return errors


def _parent_rect(run: Run, j: int) -> pymupdf.Rect:
    ln = run.links[j]
    area = run.areas[ln.connector.box_side]
    col = 1 if len(area.col_xs) >= 3 else 0     # demo_common.read_parent와 같은 규칙 (2열 이상이면 둘째 열이 품번)
    return pymupdf.Rect(area.col_xs[col], area.row_ys[ln.box_row], area.col_xs[col + 1], area.row_ys[ln.box_row + 1])


def _parent_errors(run: Run) -> list[ErrorCell]:
    """상위 품번"""
    errors = []
    for j, ln in enumerate(run.links):
        part_no = _parent_no(run, j)
        if PART_NO_FORM.fullmatch(part_no):
            continue
        errors.append(ErrorCell(_parent_rect(run, j), f"{parent_where(run, j)} 품번", part_no, "품번 형식이 다름"))
    return errors


def find_low_scores(run: Run, errors: list[ErrorCell]) -> list[ErrorCell]:
    """신뢰도 90점 이하 칸 (노랑). 이미 빨강인 칸은 뺌. 이유는 내부용이라 쓰지 않고 점수만 씀"""
    red = {tuple(e.rect) for e in errors}
    low = []

    def add(rect, where, value, sig):
        score = score_of(sig)[0]
        if score <= CHECK and tuple(rect) not in red:
            low.append(ErrorCell(rect, where, value, f"신뢰도 {score}점 (90점 이하)", YELLOW))

    for r in range(1, run.n_rows):
        if _is_struck(run, r, PART_NO_COL):
            continue
        head = f"하위 I/NO {cell_value(run, r, INO_COL) or '?'}"
        for col, name in ((INO_COL, "I/NO"), (PART_NO_COL, "품번"), (NAME_COL, "품명")):
            add(_cell_rect(run, r, col), f"{head} {name}", cell_value(run, r, col), run.signals.get((r, col), {}))
        for j, ln in enumerate(run.links):
            if not _is_struck(run, r, ln.col) and not is_deleted_parent(run, j):
                add(_cell_rect(run, r, ln.col), f"{head} · 상위 {_parent_no(run, j)}의 수량",
                    cell_value(run, r, ln.col), run.signals.get((r, ln.col), {}))
    for j, ln in enumerate(run.links):
        add(_parent_rect(run, j), f"{parent_where(run, j)} 품번", _parent_no(run, j), run.parent_signals[j])
    return low


def _triangle_rect(mark) -> pymupdf.Rect:
    t = mark.triangle
    return pymupdf.Rect(t.x_min, t.y_min, t.x_max, t.y_max)


def _revision_errors(run: Run) -> list[ErrorCell]:
    errors = []
    for (box_side, row), marks in run.revs.items():
        js = [j for j, ln in enumerate(run.links)
              if run.areas[ln.connector.box_side].box_side == box_side and ln.box_row == row]
        if box_side is None:
            where = f"하위 {row}번째 행 리비전"
        else:
            where = f"{parent_where(run, js[0])} 리비전" if js else f"상위 {row + 1}번째 행 리비전"
        errors += [ErrorCell(_triangle_rect(m), where, m.text, "리비전 숫자를 못 읽음")
                   for m in marks if m.status == REVIEW]
    return errors


def find_errors(run: Run) -> list[ErrorCell]:
    """오류 칸 목록 (위 → 아래, 왼쪽 → 오른쪽)"""
    rows = [r for r in range(1, run.n_rows) if not _is_struck(run, r, PART_NO_COL)]   # 취소된 행은 뺌
    errors = (_quantity_errors(run, rows) + _row_errors(run, rows) + _parent_errors(run)
              + _revision_errors(run))
    return sorted(errors, key=lambda e: (e.rect.y0, e.rect.x0))


# ── ② 이미지로 그리기 ──────────────────────────────────────────────────

def _bom_rect(run: Run) -> pymupdf.Rect:
    """하위 표 + 상위 영역 + 연결선 + 리비전 삼각형을 모두 감싸는 네모"""
    grid = run.grid
    rect = pymupdf.Rect(grid.col_xs[0], grid.row_ys[0], grid.col_xs[-1], grid.row_ys[-1])
    for a in run.areas.values():
        rect |= pymupdf.Rect(a.col_xs[0], a.row_ys[0], a.col_xs[-1], a.row_ys[-1])
    for ln in run.links:
        for s in (ln.connector.leg, ln.connector.drop):
            rect |= pymupdf.Rect(min(s.x1, s.x2), min(s.y1, s.y2), max(s.x1, s.x2), max(s.y1, s.y2))
    for marks in run.revs.values():
        for m in marks:
            rect |= _triangle_rect(m)
    return rect


def _hide_outside(page, run: Run, clip: pymupdf.Rect, height: float) -> None:
    """하위 표의 왼쪽·오른쪽에 걸쳐 찍힌 BOM 밖 그림을 흰색으로 가림 (리비전 삼각형은 남김)"""
    grid = run.grid
    triangles = [m.triangle.x_min for (side, _), marks in run.revs.items() if side is None for m in marks]
    left = min([grid.col_xs[0]] + triangles) - 2 - clip.x0
    right = grid.col_xs[-1] + 2 - clip.x0
    top = grid.row_ys[0] - clip.y0
    for x0, x1 in ((0, left), (right, clip.width)):
        if x1 > x0:
            page.draw_rect(pymupdf.Rect(x0, top, x1, clip.height), color=WHITE, fill=WHITE)


def save_image(pdf: Path, run: Run, errors: list[ErrorCell], out: Path) -> None:
    src = pymupdf.open(str(pdf))
    height = text_height(strokes_by_cell(run.grid, run.lines))            # 도면 글자 높이 = 선 굵기·번호 크기의 기준
    clip = (_bom_rect(run) + (-height, -height, height, height)) & src[0].rect
    font_size = max(height * 1.3, clip.width / 85)
    line_gap = font_size * 1.5

    # 새 페이지 = 위: BOM을 그대로 옮긴 것, 아래: 오류 설명
    doc = pymupdf.open()
    page = doc.new_page(width=clip.width, height=clip.height + line_gap * (len(errors) + 2))
    page.show_pdf_page(pymupdf.Rect(0, 0, clip.width, clip.height), src, 0, clip=clip)
    _hide_outside(page, run, clip, height)

    page.insert_text((height, clip.height + line_gap), f"확인 필요 {len(errors)}칸", fontsize=font_size, color=RED, **FONT)
    for i, e in enumerate(errors, 1):
        rect = e.rect + (-clip.x0, -clip.y0, -clip.x0, -clip.y0)          # 도면 좌표 → 새 페이지 좌표
        page.draw_rect(rect, color=e.color, fill=e.color, fill_opacity=0.18, width=height * 0.16)
        for x in e.extra:
            page.draw_rect(x + (-clip.x0, -clip.y0, -clip.x0, -clip.y0), color=e.color, fill=e.color,
                           fill_opacity=0.18, width=height * 0.16)
        tag_w = pymupdf.get_text_length(str(i), "helv", height) + height * 0.4
        page.draw_rect(pymupdf.Rect(rect.x1 - tag_w, rect.y0, rect.x1, rect.y0 + height * 1.1), color=e.color, fill=e.color)
        page.insert_text((rect.x1 - tag_w + height * 0.2, rect.y0 + height * 0.9), str(i),
                         fontname="helv", fontsize=height, color=WHITE)
        page.insert_text((height, clip.height + line_gap * (i + 1)),
                         f"{i}. {e.where}: {e.value or '(빈칸)'}  →  {e.reason}", fontsize=font_size, color=BLACK, **FONT)

    zoom = min(MAX_ZOOM, MAX_PX / max(page.rect.width, page.rect.height))
    out.parent.mkdir(parents=True, exist_ok=True)
    page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom)).save(str(out))
    doc.close()
    src.close()


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")   # Windows 터미널(cp949)에서 ✓ 등 글자 오류 방지
    glyphs, ocr = load_glyph_dict(), Ocr("en")
    for key in sys.argv[1:] or TEST_KEYS:
        pdf = find_pdf(key)
        run = run_pipeline(pdf, glyphs, ocr)
        if run is None:
            print(f"✗ {label(pdf)}: BOM 표를 못 찾음")
            continue
        errors = find_errors(run)
        errors = sorted(errors + find_low_scores(run, errors), key=lambda e: (e.rect.y0, e.rect.x0))
        if not errors:
            print(f"{label(pdf)}: 확인 필요 칸 없음 (이미지 안 만듦)")
            continue
        out = OUT_DIR / f"{label(pdf)}_확인필요_{datetime.now():%Y%m%d_%H%M%S}.png"
        save_image(pdf, run, errors, out)
        print(f"{label(pdf)}: 확인 필요 칸 {len(errors)}개 → {out}")
        for i, e in enumerate(errors, 1):
            print(f"  {i}. {e.where}: {e.value or '(빈칸)'} → {e.reason}")


if __name__ == "__main__":
    main()
