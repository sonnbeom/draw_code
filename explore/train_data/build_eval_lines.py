"""평가 데이터: val·test 도면의 줄 그림과 글자 하나 그림을 저장 (docs/학습/35 5절 4번, 37 6절, Claude 작성).

  - val = case 0575~0697, test = 0698~0820. 실제 모양 그대로 (합성·폭 바꾸기·수량 줄이기 없음)
  - 칸마다 정답과 줄 그림 이름들을 저장. 줄 정답을 자르지 않고 칸 단위로 채점 (두 줄 품명도 빠짐없이 잼)
  - 글자 하나 그림: 품번의 0/O 덩어리 하나만 그린 그림 (이웃·자리 단서를 없앰, 37 2절)
    선분 판정의 0/O 순서가 정답과 다르면 그 칸에서는 만들지 않고 개수를 출력
그림을 한 번만 만들어 두면 모델을 바꿔도 같은 그림으로 다시 잴 수 있음 (재는 코드: explore/measure_ocr/raw_chars.py)
출력: train/data/eval/{val,test}/img/*.png, cells.json, glyphs.json
실행: .venv/Scripts/python.exe -m explore.train_data.build_eval_lines
"""

import json
import time
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import cv2

from bom.cells.split_cells import split_cells
from bom.dictionary.glyphs import load_glyph_dict, split_by_gap, strokes_by_cell, text_height
from bom.find_table.select_bom import select_bom
from bom.find_table.table_candidates import find_table_candidates
from bom.links.connect import link_parents
from bom.pdf_lines.extract_lines import extract_lines
from bom.read_text.cell_image import line_images, render_strokes
from bom.read_text.zero_o import _shape_of
from bom.strikes.rules import OK, mark_cells
from explore.measure_ocr.compare_readers import INO_COL, NAME_COL, PART_NO_COL, SAMPLE_DIR, TRUTH, truth_no

RANGES = {"val": range(575, 698), "test": range(698, 821)}
WORKERS = 4
OUT = Path(__file__).resolve().parents[2] / "train" / "data" / "eval"


def init_worker() -> None:
    global glyph_dict, truth
    glyph_dict = load_glyph_dict()
    truth = {d["pdf_file"]: d for d in json.loads(TRUTH.read_text(encoding="utf-8"))}


def read_drawing(job: tuple[str, int]):
    """도면 하나 → (나눈 이름, 칸 목록, 글자 하나 목록, 개수 세기). 그림은 여기서 바로 저장"""
    split, case = job
    cells, singles, count = [], [], Counter()
    img_dir = OUT / split / "img"
    pdf = SAMPLE_DIR / f"case_{case:04d}.pdf"
    lines = extract_lines(str(pdf))
    match = select_bom(find_table_candidates(lines))
    if match is None:
        return split, cells, singles, Counter({"도면: 표 없음": 1})
    grid = split_cells(match, lines)
    drawing = truth[pdf.name]
    rows = drawing["table_rows"]
    if len(rows) != len(grid.row_ys) - 2:
        return split, cells, singles, Counter({"도면: 행 수 다름": 1})

    height = text_height(strokes_by_cell(grid, lines))
    links = sorted((ln for ln in link_parents(match, grid) if ln.col is not None), key=lambda ln: ln.col)
    qty_cols = {ln.col: p["part_no"] for ln, p in zip(links, drawing["parents_order_left_to_right"])}
    marks = mark_cells(grid, lines, glyph_dict, {INO_COL} | set(qty_cols))
    excluded = {(m.row, m.col) for m in marks if m.status != OK}
    images = defaultdict(list)
    for im in line_images(grid, lines, height, [s for m in marks for s in m.strikes]):
        images[(im.row, im.col)].append(im)   # 위 → 아래

    count["도면"] += 1
    for r, row in enumerate(rows, start=1):   # 0행은 머리글
        wants = {INO_COL: ("I/NO", truth_no(row["no"])), PART_NO_COL: ("품번", row["part_no"]),
                 NAME_COL: ("품명", row["part_name"])}
        for col, part_no in qty_cols.items():
            wants[col] = ("수량", row["quantities"].get(part_no, ""))
        for col, (name, want) in wants.items():
            if (r, col) in excluded:
                count["칸: 취소·검수라 뺌"] += 1
                continue
            ims = images.get((r, col), [])
            if not want and not ims:
                continue
            files = []
            for im in ims:
                files.append(f"{case:04d}_r{r:02d}_c{col:02d}_l{im.line}.png")
                cv2.imwrite(str(img_dir / files[-1]), im.image)
            cells.append({"case": case, "row": r, "col": col, "열": name, "정답": want, "그림": files})
            if name != "품번":
                continue

            # 글자 하나 그림: 왼쪽부터 0/O 팔각형만 골라 정답의 0/O와 짝지음
            octagons = []
            for im in ims:
                groups = sorted(split_by_gap(im.strokes), key=lambda g: min(min(s.x1, s.x2) for s in g))
                octagons += [(g, shape) for g in groups if (shape := _shape_of(g, height))]
            if "".join(shape for _, shape in octagons) != "".join(c for c in want if c in "0O"):
                count["품번 칸: 글자 하나 그림 못 만듦"] += 1
                continue
            for i, (group, shape) in enumerate(octagons):
                file = f"one_{case:04d}_r{r:02d}_{i}.png"
                cv2.imwrite(str(img_dir / file), render_strokes(group, height))
                singles.append({"case": case, "row": r, "i": i, "정답": shape, "그림": file})
    return split, cells, singles, count


def main() -> None:
    start = time.perf_counter()
    cells, singles, counts = defaultdict(list), defaultdict(list), defaultdict(Counter)
    for split in RANGES:
        img_dir = OUT / split / "img"
        img_dir.mkdir(parents=True, exist_ok=True)
        for old in img_dir.glob("*.png"):
            old.unlink()
    jobs = [(split, case) for split, cases in RANGES.items() for case in cases]
    with Pool(WORKERS, init_worker) as pool:
        for split, part_cells, part_singles, count in pool.imap(read_drawing, jobs):
            cells[split] += part_cells
            singles[split] += part_singles
            counts[split] += count
    for split in RANGES:
        (OUT / split / "cells.json").write_text(json.dumps(cells[split], ensure_ascii=False), encoding="utf-8")
        (OUT / split / "glyphs.json").write_text(json.dumps(singles[split], ensure_ascii=False), encoding="utf-8")
        print(f"{split}: 칸 {len(cells[split])} {dict(Counter(c['열'] for c in cells[split]))}, "
              f"줄 그림 {sum(len(c['그림']) for c in cells[split])}, "
              f"글자 하나 그림 {dict(Counter(s['정답'] for s in singles[split]))}, {dict(counts[split])}")
    print(f"{time.perf_counter() - start:.0f}초 → {OUT}")


if __name__ == "__main__":
    main()
