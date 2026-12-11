"""학습 전/후 모델의 원문 점수 재기 (docs/학습/35 5절 4번·8번, 36 1절, 37, Claude 작성).

보정을 모두 끈 OCR 원문을 칸 단위로 정답과 비교한다 (띄어쓰기는 양쪽에서 뺌, 34 2절과 같은 방법).
  - 네 열 칸 정답률, CER
  - 품번 0 / O 맞힘, O의 모양별 맞힘 (37 2절)
  - 감시 글자(W - ( [ D) 맞힘, 여유(1등 확률 − 2등 확률) 하위 1%
  - 글자 하나 그림 0 / O 맞힘
최종 품번(선분 판정까지 거친 결과)은 여기서 안 잼 → compare_readers 줄 모드
출력: train/data/eval/{이름}_{val|test}.json (칸·글자마다 읽은 것 = 학습 전/후 짝지은 비교에 씀)
실행: .venv/Scripts/python.exe -m explore.measure_ocr.raw_chars val [이름 [onnx 경로]]   (기본 before, 지금 모델)
"""

import json
import re
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import Pool

import cv2
import numpy as np

from bom.read_text.ocr import MODELS, Ocr
from explore.measure_ocr.metrics import _table
from explore.train_data.build_eval_lines import OUT

WORKERS = 4
COLS = ("I/NO", "품번", "품명", "수량")
WATCH = "W-([D"                                          # 감시 글자 (36 1절)
O_SHAPES = ("-OS5", "-OE100", "-I011O", "-0S52O", "-B8O01")   # 품번 속 O의 모양 (37 2절)


class RawReader:
    """인식 모델을 직접 돌려 위치마다 97종 확률을 받음 (그림 전처리는 RapidOCR 것 그대로)"""

    def __init__(self):
        self.engine = Ocr("en").engine
        self.rec = self.engine.text_rec
        session = self.rec.session
        self.session = getattr(session, "session", session)
        self.input_name = self.session.get_inputs()[0].name
        self.chars = self.rec.postprocess_op.character   # ['blank'] + 95 + [' ']

    def read(self, image: np.ndarray) -> list[tuple[str, float, float, str]]:
        """그림 → [(글자, 1등 확률, 2등 확률, 2등 글자)]. 공백은 뺌"""
        img, _, _ = self.engine.preprocess(self.engine.load_img(image))
        _, img_h, img_w = self.rec.rec_image_shape
        ratio = max(img_w / img_h, img.shape[1] / img.shape[0])
        norm = self.rec.resize_norm_img(img, ratio)[np.newaxis].astype(np.float32)
        return decode(self.session.run(None, {self.input_name: norm})[0][0], self.chars)


def decode(prob: np.ndarray, chars: list[str]) -> list[tuple[str, float, float, str]]:
    """위치마다 확률 [위치, 97] → CTC 규칙(이어진 같은 글자는 하나로, blank 뺌)으로 글자 목록"""
    best, out, t = prob.argmax(axis=1), [], 0
    while t < len(best):
        k, end = best[t], t
        while end + 1 < len(best) and best[end + 1] == k:
            end += 1
        if k != 0 and chars[k] != " ":
            peak = t + int(prob[t:end + 1, k].argmax())   # 이어진 구간에서 확률이 가장 큰 위치
            second = prob[peak].argsort()[-2]
            out.append((chars[k], float(prob[peak, k]), float(prob[peak, second]), chars[second]))
        t = end + 1
    return out


def align(got: str, want: str) -> list[tuple[int | None, int | None]]:
    """편집 거리 표를 거꾸로 따라가 (정답 위치, 읽은 위치)로 짝지음. 짝이 없으면 None"""
    dp, i, j, pairs = _table(got, want), len(got), len(want), []
    while i > 0 or j > 0:
        same = i > 0 and j > 0 and got[i - 1] == want[j - 1]
        if same or (i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1):
            i, j = i - 1, j - 1
            pairs.append((j, i))
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            i -= 1
            pairs.append((None, i))
        else:
            j -= 1
            pairs.append((j, None))
    return pairs[::-1]


def init_worker(split: str, model_path: str | None) -> None:
    global reader, img_dir
    cv2.setNumThreads(1)
    if model_path:
        MODELS["en"]["rec_model_path"] = model_path
    reader, img_dir = RawReader(), OUT / split / "img"


def read_files(files: list[str]) -> list:
    return [ch for f in files for ch in reader.read(cv2.imread(str(img_dir / f)))]


def cell_chars(cell: dict, chars: list) -> list[dict]:
    """칸 하나 → 글자마다 한 건 {정답(더 읽은 글자는 ""), 읽음(놓치면 ""), 여유, 2등, ...}"""
    want = cell["정답"].replace(" ", "")
    shape = next((s for s in O_SHAPES if s in want), "그 밖") if cell["열"] == "품번" else ""
    out = []
    for w, g in align("".join(c[0] for c in chars), want):
        got, p1, p2, second = chars[g] if g is not None else ("", 0.0, 0.0, "")
        out.append({"case": cell["case"], "row": cell["row"], "col": cell["col"], "열": cell["열"], "자리": w,
                    "정답": want[w] if w is not None else "", "읽음": got, "여유": p1 - p2, "2등": second,
                    "모양": shape})
    return out


def rate(ok: int, n: int) -> str:
    return f"{ok}/{n} ({ok / n:.2%})" if n else "없음"


def hit(records: list[dict]) -> str:
    return rate(sum(r["정답"] == r["읽음"] for r in records), len(records))


def report(result: dict) -> None:
    by_col = defaultdict(list)
    for r in result["글자"]:
        by_col[r["열"]].append(r)
    wrong_all = want_all = 0
    print("[열별] 칸 정답, CER, 틀린 것(정답→읽음)")
    for col in COLS:
        cells = [c for c in result["칸"] if c["열"] == col]
        wrong = [(r["정답"] or "(없음)") + "→" + (r["읽음"] or "(놓침)") for r in by_col[col] if r["정답"] != r["읽음"]]
        n = sum(r["정답"] != "" for r in by_col[col])
        wrong_all, want_all = wrong_all + len(wrong), want_all + n
        ok = sum(c["읽음"] == c["정답"].replace(" ", "") for c in cells)
        print(f"  {col}: {rate(ok, len(cells))}, CER {len(wrong) / n:.3%}, {dict(Counter(wrong).most_common(6))}")
    print(f"  네 열 CER {wrong_all / want_all:.3%} ({wrong_all}/{want_all})")

    part = [r for r in by_col["품번"] if r["정답"] in ("0", "O")]
    print("[품번 0/O]")
    rates = []
    for ch in "0O":
        rs = [r for r in part if r["정답"] == ch]
        rates.append(sum(r["읽음"] == ch for r in rs) / len(rs))
        print(f"  {ch}: {hit(rs)}")
    print(f"  0 비율과 O 비율의 평균: {sum(rates) / 2:.2%}")
    for shape in (*O_SHAPES, "그 밖"):
        rs = [r for r in part if r["모양"] == shape]
        print(f"  {shape:7s} O {hit([r for r in rs if r['정답'] == 'O'])}, 0 {hit([r for r in rs if r['정답'] == '0'])}")

    print("[감시 글자] 맞힘, 여유 하위 1% (맞힌 글자만)")
    for ch in WATCH:
        rs = [r for r in result["글자"] if r["정답"] == ch]
        margins = sorted(r["여유"] for r in rs if r["읽음"] == ch)
        print(f"  {ch}: {hit(rs)}, 여유 {margins[int(len(margins) * 0.01)]:.4f}")

    print("[글자 하나 그림]")
    for ch in "0O":
        gs = [g for g in result["글자하나"] if g["정답"] == ch]
        print(f"  {ch}: {hit(gs)}, 읽은 것 {dict(Counter(g['읽음'] for g in gs).most_common(5))}, "
              f"여유 중앙값 {np.median([g['여유'] for g in gs]):.3f}, 서로 다른 그림 {len({g['해시'] for g in gs})}종")


def main() -> None:
    split = sys.argv[1]
    name = sys.argv[2] if len(sys.argv) >= 3 else "before"
    model_path = sys.argv[3] if len(sys.argv) >= 4 else None
    start = time.perf_counter()
    cells = json.loads((OUT / split / "cells.json").read_text(encoding="utf-8"))
    glyphs = json.loads((OUT / split / "glyphs.json").read_text(encoding="utf-8"))
    with Pool(WORKERS, init_worker, (split, model_path)) as pool:
        reads = pool.map(read_files, [c["그림"] for c in cells] + [[g["그림"]] for g in glyphs], chunksize=50)

    chars = []
    for cell, read in zip(cells, reads):
        cell["읽음"] = "".join(c[0] for c in read)
        chars += cell_chars(cell, read)
    for g, read in zip(glyphs, reads[len(cells):]):
        g["읽음"] = "".join(c[0] for c in read)
        g["여유"] = read[0][1] - read[0][2] if read else 0.0
        g["해시"] = hash((OUT / split / "img" / g["그림"]).read_bytes())
    result = {"칸": cells, "글자": chars, "글자하나": glyphs}
    out = OUT / f"{name}_{split}.json"
    out.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    print(f"── {split}, {name}, 칸 {len(cells)}, {time.perf_counter() - start:.0f}초 → {out}")
    report(result)


if __name__ == "__main__":
    main()
