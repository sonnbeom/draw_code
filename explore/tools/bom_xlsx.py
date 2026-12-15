"""도면 BOM 추출 결과를 xlsx로 저장한다. 칸마다 신뢰도 점수 포함 (2026-12-15).

상위마다 시트 하나 (정합성 양식, reference-image/quantity-check-csv.png와 같은 배치. 시트 이름 = 상위 품번):
  Level 0~11 | 이미지 | 품번 | 수량(도면) | 수량(PDM) | 일치 | 신뢰도
  - Level 0 = 상위, Level 1 = 그 상위에 수량이 있는 하위 부품 ('-'인 행·삭제된 행은 뺌)
  - 수량이 규칙에 어긋나면(빈칸·형식) 수량 칸 빨강, 신뢰도 90점 이하면 신뢰도 칸 노랑
  - 수량(PDM)·일치는 PDM 데이터가 들어오면 채움 (지금은 빈칸). 일치가 False면 빨강
  - --pdm-demo: 시연용 임의 PDM 수량으로 채움 (demo_pdm, 시트에 "시연용 임의 값" 표시, 파일 이름에 _PDM예시)
  - 삭제된 상위는 시트를 만들지 않음 (하위 수량 열 전체 취소로 봄)
  - 왼쪽 위 로고: C:\\draw_code_test_data\\report_assets\\logo.png

뒤에 전체 시트 두 개, 같은 모양 (샘플 xlsx PartList와 같은 열 구성):
  PartList : 추출한 값.  I/NO | P/NO | P/NAME | [1] 상위 품번 (리비전) | [2] ...  / 2행 = 상위 품명
  신뢰도   : PartList와 같은 위치에 그 칸의 신뢰도 점수 (0~100). 90점 이하는 노랑 배경
  - I/NO 칸은 "번호 (리비전)", 삭제된 행은 뒤에 [DEL] (샘플 정답지 표기와 같음)
  - 상위 품명 칸은 신뢰도 신호가 없어 비워 둔다
  - 감점 이유는 내부용이라 넣지 않는다

실행 (C:\\draw_code 에서, openpyxl은 프로젝트에 설치하지 않고 실행할 때만 씀):
  uv run --with openpyxl python -m explore.tools.bom_xlsx               # 테스트 도면 6개 전부
  uv run --with openpyxl python -m explore.tools.bom_xlsx 88500         # 도면 하나 (번호, case_0702, 또는 PDF 경로)
  uv run --with openpyxl python -m explore.tools.bom_xlsx 88500 --pdm-demo   # 시연용 임의 PDM 수량으로 일치 열까지

저장: C:\\draw_code_test_data\\xlsx\\{도면}_BOM_{실행 시각 20261215_143000}.xlsx (고객 도면이라 git 밖)
"""
import sys
from datetime import datetime
from pathlib import Path

from openpyxl import Workbook
from openpyxl.drawing.image import Image as XlImage
from openpyxl.drawing.spreadsheet_drawing import AnchorMarker, OneCellAnchor
from openpyxl.drawing.xdr import XDRPositiveSize2D
from openpyxl.utils.units import pixels_to_EMU
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from bom.confidence.score import CHECK, score_of
from bom.dictionary.glyphs import load_glyph_dict
from bom.read_text.ocr import Ocr
from bom.strikes.revisions import rev_text
from explore.tools.demo_common import (INO_COL, NAME_COL, PART_NO_COL, Run, find_pdf, label, parent_text,
                                       run_pipeline, to_bom)
from explore.tools.demo_compare import TEST_KEYS
from explore.tools.review_img import _cell_rect, find_errors, is_deleted_parent

OUT_DIR = Path(r"C:\draw_code_test_data\xlsx")
HEAD_FILL = PatternFill("solid", fgColor="DCE6F1")
LOW_FILL = PatternFill("solid", fgColor="FFF2CC")       # 신뢰도 90점 이하
RED_FILL = PatternFill("solid", fgColor="FF0000")       # 규칙 위반
GREY_FILL = PatternFill("solid", fgColor="F2F2F2")
LOGO = Path(r"C:\draw_code_test_data\report_assets\logo.png")
DOT = Side(style="dotted")
THIN = Side(style="thin")
THICK = Side(style="medium")
LEVELS = 12                                              # Level 0~11 (B~M열)
C_IMG, C_PART, C_QTY, C_PDM, C_OK, C_SCORE = 14, 15, 16, 17, 18, 19   # N~S열 (비교 열 셋을 붙이고 신뢰도는 맨 오른쪽)
C_LAST = C_SCORE


def _score(sig: dict) -> int:
    return score_of(sig)[0]


def _sheet_name(name: str, used: set) -> str:
    base = "".join(ch for ch in name if ch not in "[]:*?/\\")[:28] or "상위"
    out, k = base, 2
    while out in used:
        out, k = f"{base}({k})", k + 1
    used.add(out)
    return out


def demo_pdm(j: int, i: int, qty: str) -> str:
    """시연용 임의 PDM 수량 (실제 PDM 데이터 아님). 도면 수량과 같게 두되, 일부만 일부러 다르게 해 False를 보여 줌
    - 도면 수량이 규칙 위반(빈칸·'-1' 등)이면 PDM은 1
    - 상위 5개 중 하나(j % 5 == 1)는 둘째 하위의 수량을 +1"""
    if not qty.isdigit():
        return "1"
    if j % 5 == 1 and i == 2:
        return str(int(qty) + 1)
    return qty


def check_sheet(wb: Workbook, run: Run, j: int, bom, bad_qty: set, used: set, pdm_demo: bool = False) -> None:
    """상위 j 하나의 정합성 시트"""
    ln = run.links[j]
    part_no = run.parents[j][0]
    ws = wb.create_sheet(_sheet_name(part_no, used))
    ws.sheet_view.showGridLines = False
    ws.column_dimensions["A"].width = 2
    for c in range(2, 2 + LEVELS):
        ws.column_dimensions[get_column_letter(c)].width = 3.2
    for c, w in ((C_IMG, 14), (C_PART, 18), (C_QTY, 11), (C_SCORE, 11), (C_PDM, 11), (C_OK, 11)):
        ws.column_dimensions[get_column_letter(c)].width = w
    center = Alignment(horizontal="center", vertical="center", wrap_text=True)

    # 2~4행: 로고 + 제목 + 상위 품번
    ws.merge_cells(start_row=2, start_column=2, end_row=4, end_column=C_IMG)
    ws.merge_cells(start_row=2, start_column=C_PART, end_row=3, end_column=C_LAST)
    ws.cell(2, C_PART, f"{part_no} 정합성").font = Font(size=18)
    ws.cell(2, C_PART).alignment = center
    ws.cell(4, C_PART, part_no).alignment = center
    if pdm_demo:
        ws.merge_cells(start_row=4, start_column=C_QTY, end_row=4, end_column=C_LAST)
        ws.cell(4, C_QTY, "※ 수량(PDM)은 시연용 임의 값").font = Font(size=9, color="C00000")
        ws.cell(4, C_QTY).alignment = center
    ws.row_dimensions[2].height = ws.row_dimensions[3].height = 24
    if LOGO.exists():
        logo = XlImage(str(LOGO))
        logo.height, logo.width = 50, int(logo.width * 50 / logo.height)
        # 칸 위 끝에 붙이면 그림이 위쪽 굵은 테두리를 가림 → 칸 안쪽으로 조금 띄움 (EMU = px × 9525)
        logo.anchor = OneCellAnchor(_from=AnchorMarker(col=2, colOff=4 * 9525, row=1, rowOff=10 * 9525),
                                    ext=XDRPositiveSize2D(pixels_to_EMU(logo.width), pixels_to_EMU(logo.height)))
        ws.add_image(logo)

    # 5~6행: 머리
    ws.merge_cells(start_row=5, start_column=2, end_row=5, end_column=1 + LEVELS)
    ws.cell(5, 2, "Level")
    for k in range(LEVELS):
        ws.cell(6, 2 + k, k)
    for c, t in ((C_IMG, "이미지"), (C_PART, "품번"), (C_QTY, "수량(도면)"), (C_SCORE, "신뢰도"),
                 (C_PDM, "수량(PDM)"), (C_OK, "일치")):
        ws.merge_cells(start_row=5, start_column=c, end_row=6, end_column=c)
        ws.cell(5, c, t)
    for r in (5, 6):
        for c in range(2, C_LAST + 1):
            cell = ws.cell(r, c)
            cell.font, cell.alignment, cell.fill = Font(bold=True, size=9), center, GREY_FILL
            cell.border = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)

    # 7행~: Level 0 = 상위, Level 1 = 하위
    rows = [(0, part_no, "", _score(run.parent_signals[j]), False)]
    for r, row in enumerate(bom.rows, 1):
        qty = row["qty"][j]
        if row["deleted"] or j in row["struck"] or (qty == "-" and (r, ln.col) not in bad_qty):
            continue
        if not qty and (r, ln.col) not in bad_qty:
            continue
        rows.append((1, row["part_no"], qty, _score(run.signals.get((r, ln.col), {})), (r, ln.col) in bad_qty))
    for i, (level, pn, qty, score, bad) in enumerate(rows):
        y = 7 + i
        ws.row_dimensions[y].height = 40
        ws.cell(y, 2 + level, level)
        ws.cell(y, C_PART, pn)
        ws.cell(y, C_QTY, int(qty) if qty.isdigit() else qty)   # 숫자는 숫자 칸으로 (엑셀 계산용)
        ws.cell(y, C_SCORE, score)
        if pdm_demo and level == 1:
            pdm = demo_pdm(j, i, qty)
            same = pdm == qty
            ws.cell(y, C_PDM, int(pdm))
            ws.cell(y, C_OK, "True" if same else "False")
            if not same:
                ws.cell(y, C_OK).fill = RED_FILL
        if bad:
            ws.cell(y, C_QTY).fill = RED_FILL
        if score <= CHECK:
            ws.cell(y, C_SCORE).fill = LOW_FILL
        for c in range(2, C_LAST + 1):
            cell = ws.cell(y, c)
            cell.alignment = center
            cell.border = Border(left=THICK if c == 2 else DOT, right=THICK if c == C_LAST else DOT,
                                 top=DOT, bottom=THICK if i == len(rows) - 1 else DOT)
    # 바깥 굵은 테두리: 병합 칸은 안의 칸마다 테두리를 줘야 끊기지 않음 (2행 ~ 마지막 행)
    last = 6 + len(rows)
    for y in range(2, last + 1):
        for c in range(2, C_LAST + 1):
            cell = ws.cell(y, c)
            b = cell.border
            cell.border = Border(left=THICK if c == 2 else b.left, right=THICK if c == C_LAST else b.right,
                                 top=THICK if y == 2 else (THIN if y == 5 else b.top),
                                 bottom=THICK if y == last else (THIN if y == 4 else b.bottom))


def write_xlsx(run: Run, out: Path, pdm_demo: bool = False) -> None:
    bom = to_bom(run)
    wb = Workbook()
    wb.remove(wb.active)
    used = set()
    bad_qty = set()                                      # 규칙 위반 수량 칸 (행, 열)
    rect_of = {tuple(_cell_rect(run, r, ln.col)): (r, ln.col) for r in range(1, run.n_rows) for ln in run.links}
    for e in find_errors(run):
        if tuple(e.rect) in rect_of:
            bad_qty.add(rect_of[tuple(e.rect)])
    for j in range(len(run.links)):
        if not is_deleted_parent(run, j):
            check_sheet(wb, run, j, bom, bad_qty, used, pdm_demo)
    values = wb.create_sheet("PartList")
    scores = wb.create_sheet("신뢰도")

    # 1행: 머리 / 2행: 상위 품명
    head = ["I/NO", "P/NO", "P/NAME"]
    head_score = ["", "", ""]
    names = ["", "", "PARENT PART NAME"]
    for j, ln in enumerate(run.links):
        part_no, name, dead = run.parents[j]
        area = run.areas[ln.connector.box_side]
        rev = rev_text(run.revs.get((area.box_side, ln.box_row), [])) or "-"
        text = parent_text(part_no, dead[0] if dead else None, bool(dead) and not part_no)
        head.append(f"[{j + 1}] {text} ({rev})")
        head_score.append(_score(run.parent_signals[j]))
        names.append(name)
    values.append(head)
    values.append(names)
    scores.append(head)
    scores.append(["", "", "", *[f"[{j + 1}] {s}" for j, s in enumerate(head_score[3:])]])   # 2행: 상위 품번 점수

    # 3행~: 하위 부품
    for r, row in enumerate(bom.rows, 1):
        no = row["no"] + (f" ({row['rev']})" if row["rev"] else "") + (" [DEL]" if row["deleted"] else "")
        values.append([no, row["part_no"], row["name"], *row["qty"]])
        sig = lambda c: run.signals.get((r, c), {})
        scores.append([_score(sig(INO_COL)), _score(sig(PART_NO_COL)), _score(sig(NAME_COL)),
                       *[_score(sig(ln.col)) for ln in run.links]])

    for ws in (values, scores):
        for cell in ws[1]:
            cell.fill, cell.font = HEAD_FILL, Font(bold=True)
            cell.alignment = Alignment(wrap_text=True, vertical="center")
        ws.freeze_panes = "D3"
        ws.column_dimensions["A"].width = 12
        ws.column_dimensions["B"].width = 16
        ws.column_dimensions["C"].width = 50
    for row in scores.iter_rows(min_row=3):
        for cell in row:
            if isinstance(cell.value, int) and cell.value <= CHECK:
                cell.fill = LOW_FILL
    out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")   # Windows 터미널(cp949)에서 글자 오류 방지
    glyphs, ocr = load_glyph_dict(), Ocr("en")
    stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
    args = [a for a in sys.argv[1:] if a != "--pdm-demo"]
    pdm_demo = "--pdm-demo" in sys.argv          # 시연용 임의 PDM 수량으로 일치 열을 채움
    for key in args or TEST_KEYS:
        pdf = find_pdf(key)
        run = run_pipeline(pdf, glyphs, ocr)
        if run is None:
            print(f"✗ {label(pdf)}: BOM 표를 못 찾음")
            continue
        out = OUT_DIR / f"{label(pdf)}_BOM{'_PDM예시' if pdm_demo else ''}_{stamp}.xlsx"
        write_xlsx(run, out, pdm_demo)
        print(f"{label(pdf)}: 하위 {run.n_rows - 1}행 · 상위 {len(run.links)}개 → {out}")


if __name__ == "__main__":
    main()
