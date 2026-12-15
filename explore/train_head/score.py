"""구현 순서 6번: 지금 FC 상수로 val을 읽어 맞힌 개수 세기 (docs/학습/36 1·2절, 37 7절).

학습 중 100 이터레이션마다 부른다. 개수만 세고, 저장할지·멈출지는 학습 코드가 정한다.
raw_chars.py(학습 전/후 측정)와 같은 방법이다: 보정 없는 원문, 칸 단위, 띄어쓰기는 양쪽에서 뺌.
실행: train\\.venv\\Scripts\\python.exe explore\\train_head\\score.py   (학습 전 모델을 채점해 이미 아는 값과 같은지 확인)
"""

import sys
from collections import Counter
from itertools import groupby
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))    # explore.measure_ocr를 찾게 함

from explore.measure_ocr.metrics import edit_ops
from measure_gradient import CHARS
from save_neck import load, load_onnx

WATCH = "W-([D"                     # 감시 글자 (36 1절)
SHAPES = ("-I011O", "-0S52O")       # O를 따로 보는 품번 모양 (36 1-1절)

# 학습 전 값 (37 7절): 이름 → (맞힌 수, 전체 수)
BEFORE = {
    "I/NO": (1439, 1439), "품번": (265, 1439), "품명": (1421, 1439), "수량": (6224, 6224),
    "품번 0": (1024, 3729), "품번 O": (104, 285),
    "W": (351, 359), "-": (4451, 4463), "(": (861, 861), "[": (126, 126), "D": (881, 881),
    "-I011O의 O": (0, 18), "-0S52O의 O": (1, 9),
}


def read_cells(feats, lines, weight, bias) -> list[tuple[str, str, str]]:
    """val 전체를 읽음 → 칸마다 (열, 정답, 읽음). 띄어쓰기는 뺌"""
    best = (feats @ weight + bias).argmax(axis=1)       # 띠마다 점수가 가장 높은 글자 번호
    cells = {}                                          # 칸 번호 → [열, 정답, 읽음]
    for ln in lines:
        strip = best[ln["시작"]:ln["시작"] + ln["띠"]]
        # CTC 규칙: 이어진 같은 번호는 하나로 묶고(groupby), blank(0)는 뺌
        text = "".join(CHARS[k] for k, _ in groupby(strip) if k != 0).replace(" ", "")
        cell = cells.setdefault(ln["칸"], [ln["열"], ln["정답"].replace(" ", ""), ""])
        cell[2] += text                                 # 두 줄 품명은 여기서 이어 붙음
    return [tuple(c) for c in cells.values()]


def score(feats, lines, weight, bias) -> dict[str, tuple[int, int]]:
    """→ {이름: (맞힌 수, 전체 수)}. 이름은 BEFORE와 같음"""
    ok, total = Counter(), Counter()
    for col, want, got in read_cells(feats, lines, weight, bias):
        total[col] += 1
        ok[col] += got == want

        count = Counter(want)                           # 정답에 글자마다 몇 개 있나
        # 정답 글자 중 틀리게 읽었거나 놓친 것. 칸이 맞았으면 없음
        wrong = Counter(w for w, _ in edit_ops(got, want)) if got != want else Counter()

        def add(name: str, ch: str) -> None:
            total[name] += count[ch]
            ok[name] += count[ch] - wrong[ch]

        for ch in WATCH:
            add(ch, ch)
        if col == "품번":
            add("품번 0", "0")
            add("품번 O", "O")
            for shape in SHAPES:
                if shape in want:
                    add(f"{shape}의 O", "O")
    return {name: (ok[name], total[name]) for name in BEFORE}


def zero_o_mean(result: dict[str, tuple[int, int]]) -> float:
    """최적화 지표 (36 2절): 품번 0 비율과 O 비율의 평균"""
    rates = [result[name][0] / result[name][1] for name in ("품번 0", "품번 O")]
    return sum(rates) / 2


def main():
    _, weight, bias = load_onnx()                       # 학습 전 FC 상수
    feats, lines = load("val")
    result = score(feats, lines, weight, bias)
    passed = 0
    for name, want in BEFORE.items():
        passed += result[name] == want
        print(f"{'✓' if result[name] == want else '✗'} {name}: 기대 {want[0]}/{want[1]}, "
              f"실제 {result[name][0]}/{result[name][1]}")
    print(f"통과 {passed}/{len(BEFORE)}")
    print(f"0/O 평균: {zero_o_mean(result):.2%} (학습 전 31.98%)")


if __name__ == "__main__":
    main()
