"""칸 신뢰도 보정: 열마다 신호가 걸린 칸이 실제로 몇 % 맞았는지 잰다 (docs/OCR/41).

실행 (C:\\draw_code 에서):
  uv run python -m explore.tools.confidence_measure run          # 샘플 0601~0820 + 테스트 6개를 돌려 기록 저장
  uv run python -m explore.tools.confidence_measure run 601 605  # 샘플 일부만 (빠른 확인)
  uv run python -m explore.tools.confidence_measure              # 저장한 기록으로 표만 다시 출력

기록은 git 밖 (고객 도면 결과 포함): C:\\draw_code_test_data\\confidence_records.json
맞음 = 칸 글자가 정답과 완전히 같음 (띄어쓰기 포함). 정답률 = (맞은 칸 + 1) / (걸린 칸 + 2)
  → 칸이 적으면 50% 쪽으로 당겨짐 (0칸 걸린 신호를 100%로 믿지 않게)
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

from bom.dictionary.glyphs import load_glyph_dict
from bom.read_text.ocr import Ocr
from bom.strikes.rules import STRUCK
from explore.tools.confidence_report import _dict_item
from explore.tools.demo_common import (INO_COL, NAME_COL, PART_NO_COL, SAMPLE_DIR, find_pdf, load_truth, pct,
                                       print_table, run_pipeline, to_bom)
from explore.tools.demo_compare import TEST_KEYS

RECORDS = Path(r"C:\draw_code_test_data\confidence_records.json")

# 열마다 쓰는 신호 (확실히 영향이 있는 것만, 2026-12-14 결정)
SIGNALS = {
    "I/NO": ["OCR 세 설정이 다름", "'-' 다시 읽음", "취소선 있는 칸", "사전과 OCR이 다름", "사전 실패"],
    "품번": ["OCR 세 설정이 다름", "'-' 다시 읽음", "취소선 있는 칸", "0/O 판정 못 함"],
    "품명": ["OCR 세 설정이 다름", "'-' 다시 읽음", "취소선 있는 칸", "0/O 판정 못 함", "여러 줄로 자름"],
    "수량": ["OCR 세 설정이 다름", "'-' 다시 읽음", "취소선 있는 칸", "사전과 OCR이 다름", "사전 실패"],
    "상위 품번": ["OCR 세 설정이 다름", "'-' 다시 읽음", "0/O 판정 못 함"],
}


def fired(sig: dict, struck: bool, dict_item: str | None) -> list[str]:
    """칸 신호 dict → 걸린 신호 이름들"""
    names = []
    if sig.get("agree", 1) > 1:
        names.append("OCR 세 설정이 다름")
    if sig.get("retried"):
        names.append("'-' 다시 읽음")
    if struck:
        names.append("취소선 있는 칸")
    if sig.get("zero_o"):
        names.append("0/O 판정 못 함")
    if sig.get("multi_line"):
        names.append("여러 줄로 자름")
    if dict_item == "사전과 OCR이 다름":
        names.append("사전과 OCR이 다름")
    elif dict_item:
        names.append("사전 실패")
    return names


def records_of(name: str, group: str, pdf: Path, glyphs, ocr) -> list[dict]:
    """도면 하나 → 칸마다 {도면, 묶음, 열, 맞음, 걸린 신호}"""
    run = run_pipeline(pdf, glyphs, ocr)
    truth = load_truth(pdf)
    if run is None or truth is None:
        print(f"✗ {name}: {'BOM 표를 못 찾음' if run is None else '정답지 없음'}")
        return []
    got, want = to_bom(run), truth[0]
    out = []

    def add(item, row, col, g, w, sig=None):
        sig = sig if sig is not None else run.signals.get((row, col), {})
        struck = STRUCK in run.cells.get((row, col), ("", "", set()))[2]
        d = _dict_item(run, row, col) if item in ("I/NO", "수량") else None
        out.append({"drawing": name, "group": group, "item": item, "ok": g == w,
                    "signals": [s for s in fired(sig, struck, d) if s in SIGNALS[item]]})

    for j, (g, w) in enumerate(zip(got.parents, want.parents)):
        add("상위 품번", None, None, g["part_no"], w["part_no"], run.parent_signals[j])
    for i, (g, w) in enumerate(zip(got.rows, want.rows)):
        r = i + 1                                         # 표 행 번호 (0 = 머리글)
        add("I/NO", r, INO_COL, g["no"], w["no"])
        add("품번", r, PART_NO_COL, g["part_no"], w["part_no"])
        add("품명", r, NAME_COL, g["name"], w["name"])
        for j, ln in enumerate(run.links[:len(w["qty"])]):
            add("수량", r, ln.col, g["qty"][j] if j < len(g["qty"]) else "", w["qty"][j])
    return out


def rate(ok: int, n: int) -> float:
    return (ok + 1) / (n + 2)


def report(records: list[dict]) -> None:
    for group in ["전체", "샘플", "테스트"]:
        recs = [r for r in records if group == "전체" or r["group"] == group]
        print(f"\n■ {group} ({len({r['drawing'] for r in recs})}장, {len(recs)}칸)")
        for item, names in SIGNALS.items():
            cells = [r for r in recs if r["item"] == item]
            if not cells:
                continue
            # 신호마다 칸을 둘로 나눔: 걸린 칸 / 안 걸린 칸. 두 정답률 차이가 클수록 쓸모 있는 신호
            rows = [["신호", "걸린 칸 (맞음/전체)", "정답률", "안 걸린 칸 (맞음/전체)", "정답률"]]
            for sig in names + ["신호 하나도 없음"]:
                if sig == "신호 하나도 없음":
                    hit = [c for c in cells if not c["signals"]]
                else:
                    hit = [c for c in cells if sig in c["signals"]]
                hit_ids = {id(c) for c in hit}
                miss = [c for c in cells if id(c) not in hit_ids]
                cols = []
                for group_cells in (hit, miss):
                    ok = sum(c["ok"] for c in group_cells)
                    cols += [f"{ok}/{len(group_cells)}", f"{rate(ok, len(group_cells)) * 100:.0f}%"]
                rows.append([sig] + cols)
            print(f"\n  [{item}]")
            print_table(rows, "    ")


def main() -> None:
    args = sys.argv[1:]
    if args and args[0] == "run":
        lo = int(args[1]) if len(args) > 1 else 601
        hi = int(args[2]) if len(args) > 2 else (lo if len(args) > 1 else 820)
        glyphs, ocr = load_glyph_dict(), Ocr("en")
        targets = [(f"{i:04d}", "샘플", SAMPLE_DIR / f"case_{i:04d}.pdf") for i in range(lo, hi + 1)]
        targets += [(k, "테스트", find_pdf(k)) for k in TEST_KEYS]
        records = []
        for name, group, pdf in targets:
            records += records_of(name, group, pdf, glyphs, ocr)
            print(f"  {name} 끝", flush=True)
        RECORDS.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    report(json.loads(RECORDS.read_text(encoding="utf-8")))


if __name__ == "__main__":
    main()
