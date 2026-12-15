"""도면 BOM 추출 결과를 xlsx로 저장한다. 칸마다 신뢰도 점수 포함 (2026-12-15).

시트 두 개, 같은 모양 (샘플 xlsx PartList와 같은 열 구성):
  PartList : 추출한 값.  I/NO | P/NO | P/NAME | [1] 상위 품번 (리비전) | [2] ...  / 2행 = 상위 품명
  신뢰도   : PartList와 같은 위치에 그 칸의 신뢰도 점수 (0~100). 90점 이하는 노랑 배경
  - I/NO 칸은 "번호 (리비전)", 삭제된 행은 뒤에 [DEL] (샘플 정답지 표기와 같음)
  - 상위 품명 칸은 신뢰도 신호가 없어 비워 둔다
  - 감점 이유는 내부용이라 넣지 않는다

실행 (C:\\draw_code 에서, openpyxl은 프로젝트에 설치하지 않고 실행할 때만 씀):
  uv run --with openpyxl python -m explore.tools.bom_xlsx               # 테스트 도면 6개 전부
  uv run --with openpyxl python -m explore.tools.bom_xlsx 88500         # 도면 하나 (번호, case_0702, 또는 PDF 경로)

저장: C:\\draw_code_test_data\\xlsx\\{도면}_BOM_{실행 시각 20261215_143000}.xlsx (고객 도면이라 git 밖)
"""
import sys
from datetime import datetime
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

from bom.confidence.score import CHECK, score_of
from bom.dictionary.glyphs import load_glyph_dict
from bom.read_text.ocr import Ocr
from bom.strikes.revisions import rev_text
from explore.tools.demo_common import (INO_COL, NAME_COL, PART_NO_COL, Run, find_pdf, label, parent_text,
                                       run_pipeline, to_bom)
from explore.tools.demo_compare import TEST_KEYS

OUT_DIR = Path(r"C:\draw_code_test_data\xlsx")
HEAD_FILL = PatternFill("solid", fgColor="DCE6F1")
LOW_FILL = PatternFill("solid", fgColor="FFF2CC")       # 신뢰도 90점 이하


def _score(sig: dict) -> int:
    return score_of(sig)[0]


def write_xlsx(run: Run, out: Path) -> None:
    bom = to_bom(run)
    wb = Workbook()
    values = wb.active
    values.title = "PartList"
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
    for key in sys.argv[1:] or TEST_KEYS:
        pdf = find_pdf(key)
        run = run_pipeline(pdf, glyphs, ocr)
        if run is None:
            print(f"✗ {label(pdf)}: BOM 표를 못 찾음")
            continue
        out = OUT_DIR / f"{label(pdf)}_BOM_{stamp}.xlsx"
        write_xlsx(run, out)
        print(f"{label(pdf)}: 하위 {run.n_rows - 1}행 · 상위 {len(run.links)}개 → {out}")


if __name__ == "__main__":
    main()
