"""모양 val: 앞 글자로는 0/O를 알 수 없는 합성 줄 (docs/학습/트러블슈팅/44).

지름길 검사(모양을 보고 읽는지)에 쓴다. 학습에는 쓰지 않는다.
  - val 도면(case 0575~0697)의 품번 줄을 바탕으로 build_synth_lines와 같은 방법으로 그림
    (실제 바탕 줄과 완전 무작위 줄을 번갈아, 줄의 절반은 글자 폭·간격을 바꿈)
  - 학습 합성 줄과 다른 점: 바탕 도면이 val, 시드 1, 0/O 자리에 O를 50%로 넣음 (한쪽으로 찍으면 둘 다 맞힐 수 없음)
출력: train/data/eval/shape_val/img/*.png + labels.tsv (그림 이름, 정답, 종류, 바탕 도면 번호)
실행: .venv/Scripts/python.exe -m explore.train_data.build_shape_val
"""

import json
import random
import time
from collections import Counter
from multiprocessing import Pool

import cv2

import explore.train_data.build_synth_lines as synth
from bom.read_text.cell_image import render_strokes
from explore.train_data.squeeze import chosen, squeeze

OUT = synth.REAL.parent / "eval" / "shape_val"
TRUTH = synth.SAMPLE_DIR / "ground_truth_1000.json"
VAL_CASES = range(575, 698)   # case_0575~0697 (docs/학습/30 5절)
LINES = 2000
SEED = 1                      # 학습 합성 줄(시드 0)과 다른 무작위 값
O_RATE = 0.5


def val_jobs() -> dict[str, dict[int, str]]:
    """도면 번호 → {표 행: 정답 품번}. 정답은 json에서 (val에는 labels.tsv가 없음)"""
    truth = {d["pdf_file"]: d for d in json.loads(TRUTH.read_text(encoding="utf-8"))}
    return {f"{n:04d}": {r: row["part_no"] for r, row in enumerate(truth[f"case_{n:04d}.pdf"]["table_rows"], 1)}
            for n in VAL_CASES}


def main() -> None:
    start = time.perf_counter()
    synth.O_RATE = O_RATE                 # pick_zero_o가 읽는 값
    rng = random.Random(SEED)
    glyphs = synth.common_glyphs()
    bases, failed = [], 0
    with Pool(synth.WORKERS, synth.init_worker) as pool:
        for part, part_failed in pool.imap(synth.read_drawing, sorted(val_jobs().items())):
            bases += part
            failed += part_failed
    print(f"바탕으로 쓸 val 품번 줄 {len(bases)}, 글자를 못 나눈 줄 {failed}")

    items, pool_lines = [], []
    while len(items) < LINES:
        if len(items) % 2 == 0:
            if not pool_lines:
                pool_lines = rng.sample(bases, len(bases))
            case, want, used, height = pool_lines.pop()
            text, chars = synth.base_line(want, used, glyphs, rng)
            kind = "실제바탕"
        else:
            _, _, used, height = rng.choice(bases)
            text, chars = synth.random_line(synth.char_height(used), glyphs, rng)
            case, kind = "-", "무작위"
        file = f"shape_{len(items):05d}.png"
        rng_shape = chosen(f"synth_{len(items):05d}.png")   # 글자 폭·간격을 바꿀 줄 고르기 (학습 합성 줄과 같은 규칙)
        strokes = squeeze(chars, height, rng_shape) if rng_shape else [s for own in chars for s in own]
        items.append((file, text, kind, case, render_strokes(strokes, height)))

    img_dir = OUT / "img"
    img_dir.mkdir(parents=True, exist_ok=True)
    for old in img_dir.glob("*.png"):
        old.unlink()
    for file, *_, image in items:
        (img_dir / file).write_bytes(cv2.imencode(".png", image)[1].tobytes())
    table = ["그림\t정답\t종류\t도면"] + ["\t".join(x[:4]) for x in items]
    (OUT / "labels.tsv").write_text("\n".join(table) + "\n", encoding="utf-8")
    count = Counter(c for x in items for c in x[1] if c in "0O")
    print(f"{time.perf_counter() - start:.0f}초, 저장 {len(items)}줄 → {OUT}")
    print(f"숫자 영(0) {count['0']}개, 알파벳 오(O) {count['O']}개")
    print(f"확인: 숫자 영(0) 2764 / 알파벳 오(O) 2840 {'✓' if (count['0'], count['O']) == (2764, 2840) else '✗'}")


if __name__ == "__main__":
    main()
