"""시연: 여러 도면의 파이프라인 출력 vs 정답지 칸 단위 정답률 (Claude 작성, 2026-12-07).

실행 (C:\\draw_code 에서):
  uv run python -m explore.tools.demo_compare                    # 테스트 도면 6개 전부
  uv run python -m explore.tools.demo_compare 28440              # 테스트 도면 하나
  uv run python -m explore.tools.demo_compare sample 698 702     # 샘플 case_0698 ~ case_0702

정답지·비교 칸 정의는 demo_common 머리말. 도면 하나의 목록 + 행별 ✓/✗는 demo_pdf
"""
import sys
import time

from bom.dictionary.glyphs import load_glyph_dict
from bom.read_text.ocr import Ocr
from explore.tools.demo_common import (ITEMS, SAMPLE_DIR, Score, compare, find_pdf, load_truth, pct, print_table,
                                       print_wrong, run_pipeline, to_bom)

TEST_KEYS = ["28440", "88300", "22000", "88361", "88400", "88500"]   # 시연 순서


def report(title: str, per_drawing: list[tuple[str, Score, float]]) -> None:
    total = Score()
    for _, s, _ in per_drawing:
        total.add(s)

    print(f"\n■ {title}")
    print("  비교한 칸 = 상위마다 품번·리비전 2칸 + 표 행마다 I/NO·품번·품명·삭제 여부·리비전 5칸 + 수량(행 × 상위 수)")
    print("  맞은 칸 = 칸 안의 글자·띄어쓰기가 정답과 완전히 같은 칸 / 정답률 = 맞은 칸 ÷ 비교한 칸")
    print("  틀린 칸 = 띄어쓰기만 틀린 칸 (글자는 모두 같음) + 글자가 틀린 칸")
    print("  모든 칸이 맞은 행 = 한 행(부품 하나)의 칸이 하나도 안 틀린 행 수")
    print("\n■ 도면별")
    table = [["도면", "비교한 칸", "맞은 칸", "정답률", "띄어쓰기만 틀린 칸", "글자가 틀린 칸", "모든 칸이 맞은 행", "시간"]]
    for name, s, sec in per_drawing:
        n, e, l = s.cells()
        table.append([name, str(n), str(e), pct(e, n), str(l - e), str(n - l), f"{s.rows_ok}/{s.rows}", f"{sec:.1f}초"])
    n, e, l = total.cells()
    table.append(["합계", str(n), str(e), pct(e, n), str(l - e), str(n - l), f"{total.rows_ok}/{total.rows}",
                  f"{sum(sec for *_, sec in per_drawing):.1f}초"])
    print_table(table)

    print("\n■ 항목별")
    table = [["항목", "맞은 칸 / 비교한 칸", "정답률", "띄어쓰기만 틀린 칸", "글자가 틀린 칸"]]
    for item in ITEMS:
        if total.total[item]:
            t, e, l = total.total[item], total.exact[item], total.loose[item]
            table.append([item, f"{e} / {t}", pct(e, t), str(l - e), str(t - l)])
    print_table(table)

    print(f"\n■ 틀린 칸 {len(total.wrong)}개")
    print_wrong(total.wrong)


def main() -> None:
    args = sys.argv[1:]
    glyphs = load_glyph_dict()
    ocr = Ocr("en")
    if args and args[0] == "sample":
        lo = int(args[1])
        hi = int(args[2]) if len(args) > 2 else lo
        pdfs = [SAMPLE_DIR / f"case_{i:04d}.pdf" for i in range(lo, hi + 1)]
        title = f"샘플 case_{lo:04d} ~ case_{hi:04d} (정답지 = ground_truth_1000.json)"
    else:
        keys = args or TEST_KEYS
        pdfs = [find_pdf(k) for k in keys]
        title = f"테스트 도면 {len(keys)}개 (정답지 = 그림을 읽어 만든 json)"

    results = []
    for pdf in pdfs:
        name = pdf.stem[5:9] if pdf.stem.startswith("case_") else pdf.name[:5]
        start = time.perf_counter()
        run = run_pipeline(pdf, glyphs, ocr)
        truth = load_truth(pdf)
        if run is None or truth is None:
            print(f"✗ {name}: {'BOM 표를 못 찾음' if run is None else '정답지 없음'}")
            continue
        want, parent_rev, _ = truth
        results.append((name, compare(name, to_bom(run), want, parent_rev), time.perf_counter() - start))
        print(f"  {name} 끝 ({results[-1][2]:.1f}초)", flush=True)
    report(title, results)


if __name__ == "__main__":
    main()
