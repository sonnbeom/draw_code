"""시연: 테스트 도면 하나 → 상위 품번마다 하위 부품 목록 (품번 · 품명 · Rev · 수량)을 터미널에 출력 (학습 전, 임시 조립).

실행 (C:\\draw_code 에서):
  uv run python -m explore.tools.demo_pdf 22000           # 도면 번호 (파일 이름 앞 5자리)
  uv run python -m explore.tools.demo_pdf 22000 --table   # 표 칸 그대로 (확인용)
  uv run python -m explore.tools.demo_pdf "<pdf 경로>"     # 다른 PDF

임시 조립 규칙 (6단계에서 정식으로 정함):
- 상위 = 연결선이 출발하는 박스(또는 상위 표)의 행. 품번은 그 칸 OCR, 순서는 수량 열 왼쪽 → 오른쪽
- 하위 = 그 상위의 수량 열에 숫자가 있는 행 (빈칸·`-`은 뺌). 취소된 줄은 빼고 남은 줄만 씀
- Rev = 그 행에 붙은 리비전 삼각형 숫자 (여러 개면 큰 숫자부터)
- 상위 품명: 상위가 표일 때만 (박스 옆 품명 읽기는 아직 없음)
"""
import sys
import time
import unicodedata
from collections import defaultdict
from pathlib import Path

from bom.cells.parent_cells import find_parent_areas, strokes_by_parent_cell
from bom.cells.split_cells import split_cells
from bom.dictionary.glyphs import load_glyph_dict, split_text_lines, strokes_by_cell, text_height
from bom.find_table.select_bom import select_bom
from bom.find_table.table_candidates import find_table_candidates
from bom.links.connect import link_parents
from bom.pdf_lines.extract_lines import extract_lines
from bom.read_text.cell_image import line_images
from bom.read_text.dash_split import read_line_text
from bom.read_text.ocr import Ocr
from bom.strikes.revisions import find_revisions, rev_text
from bom.strikes.rules import OK, STRUCK, _is_long_strike, mark_cells
from explore.measure_ocr.compare_readers import fix_part_no, join_lines

TEST_DIR = Path(r"C:\draw_code_test_data\draw")
INO_COL, PART_NO_COL, NAME_COL = 0, 1, 2


def width(text: str) -> int:
    """터미널 표시 폭: 한글 같은 넓은 글자는 2칸"""
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)


def pad(text: str, w: int) -> str:
    return text + " " * (w - width(text))


def find_pdf(arg: str) -> Path:
    """도면 번호("22000")면 테스트 폴더에서 찾고, 아니면 경로로 봄"""
    found = sorted(TEST_DIR.glob(f"{arg}*.pdf"))
    return found[0] if found else Path(arg)


def read_bom_cells(grid, lines, height, marks, ocr):
    """표 칸마다 (전체 글자, 취소 안 된 줄 글자, 상태들). 취소된 줄은 '남은 글자'에서 뺌"""
    by_cell = defaultdict(list)
    for m in marks:
        by_cell[(m.row, m.col)].append(m)
    strikes = [s for m in marks for s in m.strikes]
    images = defaultdict(list)
    for im in line_images(grid, lines, height, strikes):
        images[(im.row, im.col)].append(im)

    cells = {}
    for (row, col), ims in images.items():
        texts = [read_line_text(im.strokes, height, ocr).text.strip() for im in ims]
        ms = sorted(by_cell.get((row, col), []), key=lambda m: m.line)
        statuses = {m.status for m in ms}
        if any(m.status == STRUCK for m in ms) and len(ms) == len(texts):
            alive = [t for t, m in zip(texts, ms) if m.status != STRUCK]    # 줄 수가 같을 때만 줄별로 뺌
        elif any(m.status == STRUCK for m in ms):
            alive = []                                                       # 줄 수가 달라 어느 줄인지 모름 → 취소로 봄
        else:
            alive = texts
        cells[(row, col)] = (join_lines(texts), join_lines(alive), statuses)
    return cells


def read_parent(area, row, lines, ocr) -> tuple[str, str, list[str]]:
    """상위 행 하나 → (지금 품번, 품명, 취소된 옛 품번들)"""
    by_cell = strokes_by_parent_cell(area, lines)
    height = text_height(by_cell)
    n_cols = len(area.col_xs) - 1
    part_col = 1 if n_cols >= 3 else 0          # 상위 표(88500)는 I/NO | PART NO | PART NAME | NOTE, 박스는 1열
    name_col = 2 if n_cols >= 3 else None

    def read(col):
        alive, dead = [], []
        for t in split_text_lines(by_cell.get((row, col), []), height):
            strike = [s for s in t if _is_long_strike(s, t)]
            text = read_line_text([s for s in t if s not in strike], height, ocr).text.strip().upper()
            (dead if strike else alive).append(text)
        return alive, dead

    alive, dead = read(part_col)
    name = " ".join(read(name_col)[0]) if name_col is not None else ""
    return fix_part_no(" ".join(alive)), name, [fix_part_no(d) for d in dead]


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        print("사용법: uv run python -m explore.tools.demo_pdf 22000   (도면 번호 또는 PDF 경로)")
        sys.exit(1)
    pdf = find_pdf(args[0])
    start = time.perf_counter()
    lines = extract_lines(str(pdf))
    match = select_bom(find_table_candidates(lines))
    if match is None:
        print(f"✗ {pdf.name}: BOM 표를 못 찾음")
        return
    grid = split_cells(match, lines)
    height = text_height(strokes_by_cell(grid, lines))
    glyphs = load_glyph_dict()
    links = sorted((ln for ln in link_parents(match, grid) if ln.col is not None), key=lambda ln: ln.col)
    marks = mark_cells(grid, lines, glyphs, {INO_COL} | {ln.col for ln in links})
    areas = {a.box_side: a for a in find_parent_areas(match)}
    revs = defaultdict(list)
    for m in find_revisions(grid, list(areas.values()), lines, glyphs, height):
        revs[(m.box_side, m.row)].append(m)
    ocr = Ocr("en")
    cells = read_bom_cells(grid, lines, height, marks, ocr)
    n_rows = len(grid.row_ys) - 1

    if "--table" in sys.argv:              # 표 칸 그대로
        cols = sorted({c.col for c in grid.cells})
        table = []
        for r in range(n_rows):
            row = [str(r)]
            for c in cols:
                text, _, st = cells.get((r, c), ("", "", set()))
                text = fix_part_no(text) if c == PART_NO_COL and r > 0 else text
                flags = st - {OK}
                row.append(f"{text} [{'/'.join(sorted(flags))}]" if flags else text)
            table.append(row)
        widths = [max(width(row[i]) for row in table) for i in range(len(table[0]))]
        for row in table:
            print(" | ".join(pad(t, w) for t, w in zip(row, widths)))
        return

    print(f"── {pdf.name[:5]}: 상위 {len(links)}개, 표 {n_rows - 1}행 ({time.perf_counter() - start:.1f}초, 학습 전 OCR · 임시 조립)")
    for link in links:
        area = areas[link.connector.box_side]
        part_no, name, dead = read_parent(area, link.box_row, lines, ocr)
        rev = rev_text(revs.get((area.box_side, link.box_row), []))
        children = []
        for r in range(1, n_rows):
            qty = cells.get((r, link.col), ("", "", set()))[1].strip()
            if qty in ("", "-"):
                continue
            child_no = fix_part_no(cells.get((r, PART_NO_COL), ("", "", set()))[1])
            child_name = cells.get((r, NAME_COL), ("", "", set()))[1]
            if not child_no:
                continue                       # 품번이 취소된 행
            children.append((child_no, child_name, rev_text(revs.get((None, r), [])) or "-", qty))

        print()
        if part_no:
            head = f"▼ {part_no}"
        elif dead:
            head = f"▼ {', '.join(dead)} [삭제된 상위]"    # 취소선만 있고 새 품번이 없음
        else:
            head = "▼ (품번 못 읽음)"
        head += f"  {name}" if name else ""
        head += f"  △{rev}" if rev else ""
        head += f"  (교체 전: {', '.join(dead)})" if part_no and dead else ""
        print(head)
        rows = [("품번", "품명", "△", "수량")] + children
        widths = [max(width(row[i]) for row in rows) for i in range(4)]
        for i, row in enumerate(rows):
            print("    " + "  ".join(pad(t, w) for t, w in zip(row, widths)))
            if i == 0:
                print("    " + "  ".join("-" * w for w in widths))
        if not children:
            print("    (하위 없음)")


if __name__ == "__main__":
    main()
