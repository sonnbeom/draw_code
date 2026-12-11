"""학습 데이터: train 도면의 실제 줄을 [줄 그림, 줄 정답]으로 저장 (docs/학습/30, Claude 작성).

  - train = case 0001~0574 (30 5-2절). 네 열 모두, 취소·검수 칸은 뺌
  - 줄 그림은 운영과 같은 코드(line_images)로 그림
  - 두 줄 품명은 OCR이 읽은 윗줄 글자 수에서 정답을 자름. 자른 자리가 공백이나 '-' 뒤가 아니면 그 칸을 뺌 (30 1-1절)
    자른 정답이 OCR과 다르면(0/O 무시) 빼지 않고 화면에 출력 → 사람이 확인
  - 수량은 품번 줄 수만큼 무작위로 남김 (30 5-4절)
  - 줄의 절반은 글자 폭과 간격을 바꿈 (30 4절). 글자를 못 나눈 줄은 원래 모양 그대로
출력: train/data/real/img/*.png + train/data/real/labels.tsv (그림 이름, 정답, 열, 도면 번호)
실행: .venv/Scripts/python.exe -m explore.train_data.build_real_lines   (약 7분)
"""

import json
import random
import time
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import cv2

from bom.cells.split_cells import split_cells
from bom.dictionary.glyphs import load_glyph_dict, strokes_by_cell, text_height
from bom.find_table.select_bom import select_bom
from bom.find_table.table_candidates import find_table_candidates
from bom.links.connect import link_parents
from bom.pdf_lines.extract_lines import extract_lines
from bom.read_text.cell_image import line_images, render_strokes
from bom.read_text.dash_split import read_line_text
from bom.read_text.ocr import Ocr
from bom.strikes.rules import OK, mark_cells
from explore.measure_ocr.compare_readers import (INO_COL, NAME_COL, PART_NO_COL, SAMPLE_DIR, TRUTH, loose, truth_no)
from explore.train_data.squeeze import chosen, split_chars, squeeze

TRAIN_CASES = range(1, 575)   # 0001~0574
WORKERS = 3
SEED = 0                      # 수량을 무작위로 남길 때. 같은 값이면 다시 실행해도 같은 줄이 남음
OUT = Path(__file__).resolve().parents[2] / "train" / "data" / "real"


def cut_name(want: str, reads: list[str]) -> list[str] | None:
    """품명 정답을 줄마다 자른다. reads = 줄마다 OCR이 읽은 글자. 자를 자리가 맞지 않으면 None"""
    parts, pos = [], 0
    for read in reads[:-1]:
        need = len(read.replace(" ", ""))   # 공백은 OCR이 빠뜨리기도 해서 세지 않음
        end = pos
        while end < len(want) and need > 0:
            need -= want[end] != " "
            end += 1
        if want[end:end + 1] != " " and want[end - 1:end] != "-":
            return None
        parts.append(want[pos:end].strip())
        pos = end
    parts.append(want[pos:].strip())
    return parts if all(parts) else None


def init_worker() -> None:
    """프로세스마다 한 번: 무거운 것(글자 사전·OCR 모델·정답)을 올려 둠"""
    global glyphs, ocr, truth
    glyphs, ocr = load_glyph_dict(), Ocr("en")
    truth = {d["pdf_file"]: d for d in json.loads(TRUTH.read_text(encoding="utf-8"))}


def read_drawing(case: int):
    """도면 하나 → (줄 목록 [(그림 이름, 정답, 열, 도면 번호, 모양, png)], 뺀 이유별 칸 수, 확인할 칸 목록)"""
    items, skipped, check = [], Counter(), []
    pdf = SAMPLE_DIR / f"case_{case:04d}.pdf"
    lines = extract_lines(str(pdf))
    match = select_bom(find_table_candidates(lines))
    if match is None:
        return items, Counter({"도면: 표 없음": 1}), check
    grid = split_cells(match, lines)
    drawing = truth[pdf.name]
    rows = drawing["table_rows"]
    if len(rows) != len(grid.row_ys) - 2:
        return items, Counter({"도면: 행 수 다름": 1}), check

    height = text_height(strokes_by_cell(grid, lines))
    links = sorted((ln for ln in link_parents(match, grid) if ln.col is not None), key=lambda ln: ln.col)
    qty_cols = {ln.col: p["part_no"] for ln, p in zip(links, drawing["parents_order_left_to_right"])}
    marks = mark_cells(grid, lines, glyphs, {INO_COL} | set(qty_cols))
    excluded = {(m.row, m.col) for m in marks if m.status != OK}
    images = defaultdict(list)
    for im in line_images(grid, lines, height, [s for m in marks for s in m.strikes]):
        images[(im.row, im.col)].append(im)   # 위 → 아래

    for r, row in enumerate(rows, start=1):   # 0행은 머리글
        cells = {INO_COL: ("I/NO", truth_no(row["no"])), PART_NO_COL: ("품번", row["part_no"]),
                 NAME_COL: ("품명", row["part_name"])}
        for col, part_no in qty_cols.items():
            cells[col] = ("수량", row["quantities"].get(part_no, ""))
        for col, (name, want) in cells.items():
            ims = images.get((r, col), [])
            if (r, col) in excluded:
                skipped["칸: 취소·검수"] += 1
                continue
            if not want or not ims:
                skipped["칸: 둘 다 비어 있음" if not want and not ims else "칸: 그림·정답 중 하나만 있음"] += 1
                continue
            if len(ims) == 1:
                texts = [want]
            elif name == "품명":
                reads = [read_line_text(im.strokes, height, ocr).text for im in ims]
                texts = cut_name(want, reads)
                if texts and [loose(t.upper()) for t in reads] != [loose(t) for t in texts]:
                    check.append((case, r, reads, texts))
            else:
                texts = None
            if texts is None:
                skipped["칸: 줄 정답을 자를 수 없음"] += 1
                continue
            for im, text in zip(ims, texts):
                file, image, shape = f"{case:04d}_r{r:02d}_c{col:02d}_l{im.line}.png", im.image, "원래"
                if rng := chosen(file):
                    chars = split_chars(im.strokes, text, glyphs, height)
                    shape = "바꿈" if chars else "못 나눔"
                    if chars:
                        image = render_strokes(squeeze(chars, height, rng), height)
                png = cv2.imencode(".png", image)[1].tobytes()
                items.append((file, text, name, f"{case:04d}", shape, png))
    return items, skipped, check


def main() -> None:
    start = time.perf_counter()
    items, skipped, check = [], Counter(), []
    with Pool(WORKERS, init_worker) as pool:
        for part, part_skipped, part_check in pool.imap(read_drawing, TRAIN_CASES):
            items += part
            skipped += part_skipped
            check += part_check

    before = Counter(x[2] for x in items)
    qty = [x for x in items if x[2] == "수량"]
    qty = random.Random(SEED).sample(qty, min(before["품번"], len(qty)))
    items = sorted([x for x in items if x[2] != "수량"] + qty)

    img_dir = OUT / "img"
    img_dir.mkdir(parents=True, exist_ok=True)
    for old in img_dir.glob("*.png"):
        old.unlink()
    for file, *_, png in items:
        (img_dir / file).write_bytes(png)
    table = ["그림\t정답\t열\t도면"] + ["\t".join(x[:4]) for x in items]
    (OUT / "labels.tsv").write_text("\n".join(table) + "\n", encoding="utf-8")

    after = Counter(x[2] for x in items)
    print(f"{time.perf_counter() - start:.0f}초, 저장 {len(items)}줄 → {OUT}")
    for name in ("I/NO", "품번", "품명", "수량"):
        print(f"  {name}: {before[name]} → {after[name]}")
    for name in ("I/NO", "품번", "품명", "수량"):
        print(f"  {name} 모양:", dict(Counter(x[4] for x in items if x[2] == name)))
    print("뺀 것:", dict(skipped))
    print(f"사람이 확인할 두 줄 품명 {len(check)}칸")
    for x in check:
        print("  ", x)


if __name__ == "__main__":
    main()
