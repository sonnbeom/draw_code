"""칸 신뢰도 결과표 (docs/OCR/41). 정답지를 쓰지 않는다.

실행 (C:\\draw_code 에서):
  uv run python -m explore.tools.confidence_report            # 테스트 도면 6개 전부
  uv run python -m explore.tools.confidence_report 88500      # 도면 하나 (번호, case_0702, 또는 PDF 경로)

도면마다 요약 (칸 수 / 100점 / 91~99점 / 90점 이하 / 규칙 위반) + 확인 필요 칸 목록 (점수 낮은 순)
점수 규칙: bom/confidence/score.py (합의 점수 + 상한). 이유 열은 내부용이라 주석 처리
"""
import sys

from bom.confidence.score import CHECK, CellScore, score_of
from bom.dictionary.glyphs import load_glyph_dict
from bom.read_text.ocr import Ocr
from bom.strikes.rules import REVIEW, STRUCK
from explore.tools.demo_common import (INO_COL, NAME_COL, PART_NO_COL, Run, cell_value, find_pdf, label, pct,
                                       print_table, run_pipeline)
from explore.tools.demo_compare import TEST_KEYS
from explore.tools.review_img import _is_struck, _parent_no, find_errors, parent_where

def _same(a: str, b: str) -> bool:
    """사전 vs OCR 비교: 0과 O는 같은 글자로, 띄어쓰기는 무시 (docs/OCR/41 3절 2)"""
    norm = lambda t: t.upper().replace("O", "0").replace(" ", "")
    return norm(a) == norm(b)


def _dict_item(run: Run, row: int, col: int) -> str | None:
    """I/NO·수량 칸: 사전 읽기와 OCR 읽기를 비교해 걸린 항목 (없으면 None)"""
    marks = sorted((m for m in run.marks if m.row == row and m.col == col and m.status != STRUCK),
                   key=lambda m: m.line)
    if not marks:
        return None                                   # 빈칸이거나 모두 취소 → 비교할 것 없음
    if any(m.status == REVIEW for m in marks):
        return "사전 실패 (남는 선), OCR만"
    dict_text = "".join(m.text for m in marks)
    return None if _same(dict_text, cell_value(run, row, col)) else "사전과 OCR이 다름"


def score_cells(name: str, run: Run) -> list[CellScore]:
    """점수 매긴 칸 전부 (bom/confidence/score.py). 규칙 위반은 점수와 따로 is_error"""
    scores: dict[str, CellScore] = {}

    def cell(where: str, value: str, sig: dict | None = None) -> CellScore:
        c = scores.setdefault(where, CellScore(name, where, value))
        if sig is not None:
            c.score, c.reasons = score_of(sig)
        return c

    # 취소 안 된 하위 행 (find_errors와 같은 범위)
    for r in range(1, run.n_rows):
        if _is_struck(run, r, PART_NO_COL):
            continue
        no = cell_value(run, r, INO_COL)
        head = f"하위 I/NO {no or '?'}"
        cell(f"{head} I/NO", no, run.signals.get((r, INO_COL), {}))
        for col, kind in ((PART_NO_COL, "품번"), (NAME_COL, "품명")):
            cell(f"{head} {kind}", cell_value(run, r, col), run.signals.get((r, col), {}))
        for j, ln in enumerate(run.links):
            if _is_struck(run, r, ln.col):
                continue
            cell(f"하위 I/NO {no} · 상위 {_parent_no(run, j)}의 수량", cell_value(run, r, ln.col),
                 run.signals.get((r, ln.col), {}))

    for j, ln in enumerate(run.links):
        cell(f"{parent_where(run, j)} 품번", _parent_no(run, j), run.parent_signals[j])

    # 규칙 위반 (find_errors) → 확인 필요 (빨강). 점수는 그대로 둠
    for e in find_errors(run):
        c = cell(e.where, e.value)
        c.is_error = True
        c.reasons.append(e.reason)
    return list(scores.values())


def _rows(cells: list[CellScore]) -> list[list[str]]:
    rows = [["도면", "위치", "값", "신뢰도", "확인 필요"]]
    # rows[0].append("이유")   # 내부용: 공식 공유 전까지 클라이언트에게 보이지 않음 (CellScore.reasons)
    for c in sorted(cells, key=lambda c: (c.score, c.where)):
        rows.append([c.drawing, c.where, c.value or "(빈칸)", str(c.score),
                     "규칙 위반" if c.is_error else "신뢰도 90점 이하" if c.low else "-"])
        # rows[-1].append(" · ".join(c.reasons))   # 내부용 (위와 같음)
    return rows


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")   # Windows 터미널(cp949)에서 ✓ 등 글자 오류 방지
    glyphs, ocr = load_glyph_dict(), Ocr("en")
    total = []
    for key in sys.argv[1:] or TEST_KEYS:
        pdf = find_pdf(key)
        run = run_pipeline(pdf, glyphs, ocr)
        if run is None:
            print(f"✗ {label(pdf)}: BOM 표를 못 찾음")
            continue
        total += score_cells(label(pdf), run)

    print("\n[요약] 신뢰도 점수")
    summary = [["도면", "칸 수", "100점", "91~99점", "90점 이하", "규칙 위반"]]
    for name in dict.fromkeys(c.drawing for c in total):
        cs = [c for c in total if c.drawing == name]
        n = len(cs)
        counts = [sum(c.score == 100 for c in cs), sum(CHECK < c.score < 100 for c in cs),
                  sum(c.low for c in cs), sum(c.is_error for c in cs)]
        summary.append([name, str(n)] + [f"{k} ({pct(k, n)})" for k in counts])
    print_table(summary)

    check = [c for c in total if c.is_error or c.low]
    print(f"\n확인 필요 칸 {len(check)}개 (규칙 위반 또는 신뢰도 90점 이하)")
    if check:
        print_table(_rows(check))


if __name__ == "__main__":
    main()
