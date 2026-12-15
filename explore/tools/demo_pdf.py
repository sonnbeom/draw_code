"""시연: 도면 하나 → 상위 품번마다 하위 부품 목록 (품번 · 품명 · Rev · 수량)을 터미널에 출력 (학습 전, 임시 조립).
정답지가 있는 도면(테스트 6개, 샘플)은 행마다 정답과 같은지 ✓/✗, 틀리면 정답을 아래에, 끝에 칸 정답률 요약.

실행 (C:\\draw_code 에서):
  uv run python -m explore.tools.demo_pdf 22000           # 도면 번호 (파일 이름 앞 5자리)
  uv run python -m explore.tools.demo_pdf 22000 --table   # 표 칸 그대로 (확인용)
  uv run python -m explore.tools.demo_pdf 22000 --truth   # 정답지와 비교 (✓/✗, 정답 열). 기본은 비교 없음
  uv run python -m explore.tools.demo_pdf case_0702       # 샘플 (C:\\sample_data)
  uv run python -m explore.tools.demo_pdf "<pdf 경로>"     # 다른 PDF

임시 조립 규칙 (6단계에서 정식으로 정함):
- 상위 = 연결선이 출발하는 박스(또는 상위 표)의 행. 품번은 그 칸 OCR, 순서는 수량 열 왼쪽 → 오른쪽
- 하위 = 그 상위의 수량 열에 숫자가 있는 행 (빈칸·`-`은 뺌). 취소된 줄은 빼고 남은 줄만 씀
- Rev = 그 행에 붙은 리비전 삼각형 숫자 (여러 개면 큰 숫자부터)
- 상위 품명: 상위가 표일 때만 (박스 옆 품명 읽기는 아직 없음)
"""
import sys
import time

from bom.confidence.score import score_of
from bom.dictionary.glyphs import load_glyph_dict
from bom.read_text.ocr import Ocr
from bom.strikes.revisions import rev_text
from bom.strikes.rules import OK
from explore.tools.demo_common import (PART_NO_COL, NAME_COL, compare, find_pdf, label, load_truth, pad, pct,
                                       print_wrong, run_pipeline, same_loose, to_bom, width)

OK_MARK, NG_MARK = "✓", "✗"


def print_table_cells(run) -> None:
    """--table: 표 칸 그대로 (취소·검수 상태는 [ ] 안에)"""
    cols = sorted({c.col for c in run.grid.cells})
    table = []
    for r in range(run.n_rows):
        row = [str(r)]
        for c in cols:
            text, _, st = run.cells.get((r, c), ("", "", set()))
            text = text.upper() if c == PART_NO_COL and r > 0 else text
            flags = st - {OK}
            row.append(f"{text} [{'/'.join(sorted(flags))}]" if flags else text)
        table.append(row)
    widths = [max(width(row[i]) for row in table) for i in range(len(table[0]))]
    for row in table:
        print(" | ".join(pad(t, w) for t, w in zip(row, widths)))


def children_of(run, j: int) -> list[tuple]:
    """상위 j의 하위: (표 행, 품번, 품명, Rev, 수량). 취소된 줄은 빼고 남은 값만"""
    col = run.links[j].col
    result = []
    for r in range(1, run.n_rows):
        qty = run.cells.get((r, col), ("", "", set()))[1].strip()
        if qty in ("", "-"):
            continue
        part_no = run.cells.get((r, PART_NO_COL), ("", "", set()))[1].upper()
        if not part_no:
            continue                       # 품번이 취소된 행
        name = run.cells.get((r, NAME_COL), ("", "", set()))[1]
        result.append((r, part_no, name, rev_text(run.revs.get((None, r), [])), qty))
    return result


def is_child(row: dict, j: int) -> bool:
    """정답지에서 이 행이 상위 j의 하위인가 (수량 있음, 줄 삭제 아님, 그 수량이 취소 아님)"""
    qty = row["qty"][j] if j < len(row["qty"]) else ""
    return qty not in ("", "-") and not row["deleted"] and j not in row["struck"]


def diff_text(got: dict, want: dict) -> str:
    """틀린 칸만: 항목 '정답'"""
    names = {"part_no": "품번", "name": "품명", "rev": "△", "qty": "수량"}
    return ", ".join(f"{names[k]} '{want[k] or '(빈칸)'}'" for k in names if got[k] != want[k])


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")   # Windows 터미널(cp949)에서 ✓ 등 글자 오류 방지
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        print("사용법: uv run python -m explore.tools.demo_pdf 22000   (도면 번호, case_0702, 또는 PDF 경로)")
        sys.exit(1)
    pdf = find_pdf(args[0])
    start = time.perf_counter()
    ocr = Ocr("en")
    run = run_pipeline(pdf, load_glyph_dict(), ocr)
    if run is None:
        print(f"✗ {pdf.name}: BOM 표를 못 찾음")
        return
    if "--table" in sys.argv:
        print_table_cells(run)
        return

    truth = load_truth(pdf) if "--truth" in sys.argv else None   # 기본은 정답 비교 없음 (실제 도면은 정답을 모름)
    got_bom = to_bom(run)
    want, parent_rev, truth_name = truth if truth else (None, None, "")
    print(f"── {label(pdf)}: 상위 {len(run.links)}개, 표 {run.n_rows - 1}행 "
          f"({time.perf_counter() - start:.1f}초, 학습 전 OCR · 임시 조립)")
    print(f"   정답지: {truth_name} → 행마다 {OK_MARK} 정답과 같음 / {NG_MARK} 다름 (행 아래 └에 정답)" if truth
          else "   정답지 없음 (정답 비교 안 함)")

    for j, link in enumerate(run.links):
        part_no, name, dead = run.parents[j]
        rev = got_bom.parents[j]["rev"]
        if part_no:
            head = f"▼ {part_no}"
        elif dead:
            head = f"▼ {', '.join(dead)} [삭제된 상위]"    # 취소선만 있고 새 품번이 없음
        else:
            head = "▼ (품번 못 읽음)"
        head += f" [점수 {score_of(run.parent_signals[j])[0]}]" if part_no else ""
        head += f"  {name}" if name else ""
        head += f"  △{rev}" if rev else ""
        head += f"  (교체 전: {', '.join(dead)})" if part_no and dead else ""
        if want:
            w = want.parents[j] if j < len(want.parents) else {"part_no": "(없음)", "rev": ""}
            w_rev = w["rev"] if parent_rev is None else parent_rev.get(link.box_row, "")
            ok = got_bom.parents[j]["part_no"] == w["part_no"] and rev == w_rev
            head += f"  {OK_MARK}" if ok else f"  {NG_MARK} 정답: {w['part_no']}" + (f" △{w_rev}" if w_rev else "")
        print()
        print(head)

        rows = [["품번", "점수", "품명", "점수", "△", "수량", "점수"] + (["정답"] if want else [])]
        sc = lambda r, col: str(score_of(run.signals.get((r, col), {}))[0])   # 칸 신뢰도 점수 (bom/confidence/score.py)
        notes = {}                                   # 출력 줄 번호 → 정답 설명
        shown = set()
        for r, c_no, c_name, c_rev, qty in children_of(run, j):
            shown.add(r)
            line = [c_no, sc(r, PART_NO_COL), c_name, sc(r, NAME_COL), c_rev or "-", qty, sc(r, link.col)]
            if want:
                w = want.rows[r - 1] if r - 1 < len(want.rows) else None
                if w is None or not is_child(w, j):
                    line.append(NG_MARK)
                    notes[len(rows)] = "정답지에는 이 상위의 하위가 아님"
                else:
                    got = {"part_no": c_no, "name": c_name, "rev": c_rev, "qty": qty}
                    wv = {"part_no": w["part_no"], "name": w["name"], "rev": w["rev"], "qty": w["qty"][j]}
                    if got == wv:
                        line.append(OK_MARK)
                    else:
                        loose = all(same_loose(got[k], wv[k]) for k in got)
                        line.append(NG_MARK + (" (띄어쓰기만 다름)" if loose else ""))
                        notes[len(rows)] = "정답: " + diff_text(got, wv)
            rows.append(line)
        if want:                                     # 정답지에는 하위인데 출력에 없는 행
            for i, w in enumerate(want.rows):
                if is_child(w, j) and i + 1 not in shown:
                    notes[len(rows)] = f"빠짐: 정답지 표 {i + 1}행"
                    rows.append([w["part_no"], "", w["name"], "", w["rev"] or "-", w["qty"][j], "", NG_MARK])

        widths = [max(width(row[i]) for row in rows) for i in range(len(rows[0]))]
        for k, row in enumerate(rows):
            print("    " + "  ".join(pad(t, w) for t, w in zip(row, widths)).rstrip())
            if k == 0:
                print("    " + "  ".join("-" * w for w in widths))
            if k in notes:
                print("    " + " " * (width("  ".join(pad(t, w) for t, w in zip(row[:1], widths)))) + f"  └ {notes[k]}")
        if len(rows) == 1:
            print("    (하위 없음)")

    if want:                                         # 표 전체 칸 단위 요약 (출력 목록에 안 나오는 칸 포함)
        s = compare(label(pdf), got_bom, want, parent_rev)
        n, exact, loose = s.cells()
        n_par, n_row = len(want.parents), len(want.rows)
        print()
        print("■ 정답지와 비교 (위 목록 + 목록에서 빠진 삭제 행까지, 표 전체)")
        summary = [
            ("비교한 칸", f"{n}칸 = 상위 {n_par}개 × 2칸(품번·리비전)"
                         f" + 표 {n_row}행 × {5 + n_par}칸(I/NO·품번·품명·삭제 여부·리비전·수량 {n_par}칸)"),
            ("맞은 칸 (정답률)", f"{exact}/{n} ({pct(exact, n)})"),
            ("틀린 칸", f"{n - exact}개"),
            ("  └ 띄어쓰기만 틀린 칸", f"{loose - exact}개"),
            ("  └ 글자가 틀린 칸", f"{n - loose}개"),
            ("모든 칸이 맞은 행 (부품 단위)", f"{s.rows_ok}/{s.rows}"),
        ]
        label_w = max(width(k) for k, _ in summary)
        for k, v in summary:
            print(f"  {pad(k, label_w)} : {v}")      # 한글 폭에 맞춰 ':' 줄 맞춤
        if s.wrong:
            print_wrong(s.wrong, with_drawing=False)


if __name__ == "__main__":
    main()
