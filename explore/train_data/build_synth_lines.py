"""학습 데이터: 0/O가 많이 든 합성 품번 줄을 그려서 저장 (docs/학습/30 3절, Claude 작성).

  - 실제 품번 바탕 줄: train 품번 줄에서 0/O 자리의 선분만 글자 사전의 0 또는 O로 바꿈. 나머지 선분은 그대로
  - 완전 무작위 줄: XXXXX-XXXXX의 글자를 모두 새로 뽑아 글자 사전 선분으로 그림
  - 둘을 번갈아 만들다가, 실제 품번 줄과 합친 0과 O의 개수가 같아지면 멈춤
  - 줄의 절반은 글자 폭과 간격을 바꿈 (30 4절)
  - 줄 그림은 운영과 같은 코드(render_strokes)로 그림
먼저 실행할 것: explore.train_data.build_real_lines (train/data/real/labels.tsv를 읽음)
출력: train/data/synth/img/*.png + train/data/synth/labels.tsv (그림 이름, 정답, 종류, 바탕 도면 번호)
실행: .venv/Scripts/python.exe -m explore.train_data.build_synth_lines
"""

import random
import string
import time
from collections import Counter, defaultdict
from multiprocessing import Pool

import cv2

from bom.cells.split_cells import split_cells
from bom.dictionary.glyphs import Glyph, line_center, load_glyph_dict, match_glyphs, strokes_by_cell, text_height
from bom.find_table.select_bom import select_bom
from bom.find_table.table_candidates import find_table_candidates
from bom.pdf_lines.extract_lines import Line, extract_lines
from bom.read_text.cell_image import render_strokes
from explore.measure_ocr.compare_readers import PART_NO_COL, SAMPLE_DIR
from explore.train_data.build_real_lines import OUT as REAL
from explore.train_data.squeeze import chosen, squeeze

OUT = REAL.parent / "synth"
WORKERS = 3
SEED = 0               # 같은 값이면 다시 실행해도 같은 줄이 나옴
O_RATE = 0.75          # 0/O 자리에 O를 넣을 확률 (30 3-5절)
ZERO_O_RATE = 0.28     # 완전 무작위 줄: 빈칸이 0/O 자리가 될 확률 (30 3-6절)
GAP = (0.21, 0.23)     # 완전 무작위 줄: 글자 사이 간격 / 글자 높이 (실제 품번 줄에서 잰 값)
PATTERN = "XXXXX-XXXXX"
OTHERS = [c for c in string.digits + string.ascii_uppercase if c not in "0O"]   # 34종


def common_glyphs() -> dict[str, Glyph]:
    """글자마다 샘플에서 가장 많이 나온 모양 하나 (드문 모양에는 품명의 눌린 글자가 섞여 있음)"""
    best = {}
    for g in load_glyph_dict():
        if g.char not in best or g.count > best[g.char].count:
            best[g.char] = g
    return best


def glyph_strokes(glyph: Glyph, x_left: float, y_center: float, height: float) -> list[Line]:
    """사전 글자를 실제 크기로 키워 (x_left, y_center)에 놓은 선분들"""
    return [Line(x_left + ax * height, y_center + ay * height, x_left + bx * height, y_center + by * height,
                 (0, 0, 0), 0, 0)       # 색·펜 굵기·path 번호는 그림에 쓰이지 않음
            for (ax, ay), (bx, by) in glyph.shape]


def pick_zero_o(rng: random.Random) -> str:
    return "O" if rng.random() < O_RATE else "0"


def char_height(used: list[list[Line]]) -> float:
    """글자의 실제 높이 = 글자들의 세로 길이의 중앙값
    text_height는 0.1 단위로 반올림된 값(6.58 → 6.6)이라, 그 값으로 그리면 이웃 글자보다 커져 그림이 1px 높아짐"""
    spans = sorted(max(ys) - min(ys) for ys in ([y for s in own for y in (s.y1, s.y2)] for own in used))
    return spans[len(spans) // 2]


def base_line(text: str, used: list[list[Line]], glyphs: dict[str, Glyph], rng: random.Random):
    """실제 품번 바탕 줄 → (새 정답, 글자마다 선분). used = 글자마다 쓰인 실제 선분"""
    new_text, chars = "", []
    for char, own in zip(text, used):
        if char not in "0O":
            new_text += char
            chars.append(own)
            continue
        new = pick_zero_o(rng)          # 뽑힌 글자가 원래와 같아도 사전 모양으로 다시 그림
        new_text += new
        ys = [y for s in own for y in (s.y1, s.y2)]
        x_left = min(min(s.x1, s.x2) for s in own)
        y_center, size = (min(ys) + max(ys)) / 2, max(ys) - min(ys)     # 원래 글자와 같은 높이
        chars.append(glyph_strokes(glyphs[new], x_left, y_center, size))
    return new_text, chars


def random_line(height: float, glyphs: dict[str, Glyph], rng: random.Random):
    """완전 무작위 줄 → (정답, 글자마다 선분). height = 글자의 실제 높이"""
    text = "".join(c if c != "X" else pick_zero_o(rng) if rng.random() < ZERO_O_RATE else rng.choice(OTHERS)
                   for c in PATTERN)
    chars, x = [], 0.0
    for char in text:
        chars.append(glyph_strokes(glyphs[char], x, 0.0, height))
        x += (glyphs[char].width + rng.uniform(*GAP)) * height
    return text, chars


def read_labels() -> list[list[str]]:
    rows = (REAL / "labels.tsv").read_text(encoding="utf-8").splitlines()[1:]
    return [row.split("\t") for row in rows]


def init_worker() -> None:
    global glyph_dict
    glyph_dict = load_glyph_dict()


def read_drawing(job):
    """도면 하나 → 바탕으로 쓸 품번 줄 [(도면 번호, 정답, 글자마다 선분, 글자 높이)], 못 쓴 줄 수"""
    case, wants = job                   # wants = {표 행: 정답}
    lines = extract_lines(str(SAMPLE_DIR / f"case_{case}.pdf"))
    grid = split_cells(select_bom(find_table_candidates(lines)), lines)
    cells = strokes_by_cell(grid, lines)
    height = text_height(cells)
    struck = set(map(id, grid.struck_lines))
    result, failed = [], 0
    for row, want in wants.items():
        strokes = [s for s in cells[(row, PART_NO_COL)] if id(s) not in struck]
        y = line_center(strokes, height, (grid.row_ys[row] + grid.row_ys[row + 1]) / 2, True)
        match = match_glyphs(strokes, glyph_dict, y, height)
        # 글자마다 선분을 제대로 나눴는지: 남은 선 없음 + 정답과 같음 (0/O는 모양이 비슷해 서로 바뀔 수 있어 무시)
        if match.leftover or match.text.replace("O", "0") != want.replace("O", "0"):
            failed += 1
        elif "0" in want or "O" in want:
            result.append((case, want, match.used, height))
    return result, failed


def main() -> None:
    start = time.perf_counter()
    rng = random.Random(SEED)
    glyphs = common_glyphs()
    real = [x for x in read_labels() if x[2] == "품번"]
    jobs = defaultdict(dict)
    for file, text, _, case in real:
        jobs[case][int(file.split("_")[1][1:])] = text      # 0001_r03_c01_l0.png → 3행
    bases, failed = [], 0
    with Pool(WORKERS, init_worker) as pool:
        for part, part_failed in pool.imap(read_drawing, sorted(jobs.items())):
            bases += part
            failed += part_failed
    print(f"바탕으로 쓸 품번 줄 {len(bases)}, 글자를 못 나눈 줄 {failed}")

    count = Counter(c for x in real for c in x[1] if c in "0O")
    print(f"실제 품번 줄: 0 {count['0']}개, O {count['O']}개")
    items, pool_lines, squeezed = [], [], 0
    while count["O"] < count["0"]:
        if len(items) % 2 == 0:
            if not pool_lines:          # 바탕 줄을 한 번씩 다 쓰면 다시 섞어 처음부터
                pool_lines = rng.sample(bases, len(bases))
            case, want, used, height = pool_lines.pop()
            text, chars = base_line(want, used, glyphs, rng)
            kind = "실제바탕"
        else:
            _, _, used, height = rng.choice(bases)      # 글자 높이만 실제 줄에서 빌림
            text, chars = random_line(char_height(used), glyphs, rng)
            case, kind = "-", "무작위"
        count.update(c for c in text if c in "0O")
        file = f"synth_{len(items):05d}.png"
        rng_shape = chosen(file)        # 글자를 뽑는 rng와 따로 씀 → 모양을 바꿔도 글자는 그대로
        strokes = squeeze(chars, height, rng_shape) if rng_shape else [s for own in chars for s in own]
        squeezed += rng_shape is not None
        items.append((file, text, kind, case, render_strokes(strokes, height)))

    img_dir = OUT / "img"
    img_dir.mkdir(parents=True, exist_ok=True)
    for old in img_dir.glob("*.png"):
        old.unlink()
    for file, *_, image in items:
        (img_dir / file).write_bytes(cv2.imencode(".png", image)[1].tobytes())
    table = ["그림\t정답\t종류\t도면"] + ["\t".join(x[:4]) for x in items]
    (OUT / "labels.tsv").write_text("\n".join(table) + "\n", encoding="utf-8")

    print(f"{time.perf_counter() - start:.0f}초, 저장 {len(items)}줄 {dict(Counter(x[2] for x in items))} → {OUT}")
    print(f"글자 폭과 간격을 바꾼 줄 {squeezed}")
    print(f"실제 + 합성: 0 {count['0']}개, O {count['O']}개")
    synth = Counter(c for x in items for c in x[1] if c in "0O")
    print(f"합성 줄만: 0 {synth['0']}개, O {synth['O']}개 (O {synth['O'] / synth.total():.1%}), 줄당 {synth.total() / len(items):.2f}개")


if __name__ == "__main__":
    main()
