"""3단계 모델: 선형 프로브로 0/O 혼동 원인 위치 찾기 (docs/학습/31_3단계_모델.md 3~11절, Claude 작성).

질문: 0과 O의 차이가 모델 안 어디에서 사라지는가 → 첫 학습을 헤드만 / 전체 중 무엇으로 할지
  - 백본 끝(pool2d_2.tmp_0, 위치마다 480개)과 넥 끝(squeeze_0.tmp_0, 위치마다 120개)에서 글자마다 벡터를 꺼냄
  - 글자 벡터 = 가운데 위치 하나 / 걸친 위치 평균 (31 5절) → 4가지
  - 로지스틱 회귀가 그 벡터로 두 글자를 가르는지 본다 (train 0001~0574로 맞추고 val 0575~0697에서 점수)
검증 (31 11절): 결과를 믿으려면 먼저
  위치 확인 검사: 계산한 위치 범위의 최종 출력에 그 글자(0/O는 둘 중 하나)가 있는 비율 ≈ 100%
  도구 확인 검사: 모델이 확실히 구분하는 0 vs 1 프로브 ≈ 100%
  본 실험: 0 vs O 프로브
문맥 통제 (31 13절): 샘플의 O는 거의 늘 '-' 뒤·조각 맨 앞·오른쪽에 영문 → 분류기가 모양 대신 위치·이웃으로 가를 수 있음
  → 0/O 덩어리 하나만 그린 '글자 하나 그림'으로 같은 프로브를 한 번 더 (위치·이웃이 0과 O에서 같아짐)
읽는 법: 백본에서 안 갈림 → 백본 / 백본은 갈리고 넥에서 안 갈림 → 넥 / 둘 다 갈림 → 헤드
실행: uv run python -m explore.probe.zero_o_probe
"""

import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from bom.cells.split_cells import split_cells
from bom.dictionary.glyphs import split_by_gap, strokes_by_cell, text_height
from bom.find_table.select_bom import select_bom
from bom.find_table.table_candidates import find_table_candidates
from bom.pdf_lines.extract_lines import Line, extract_lines
from bom.read_text.cell_image import PAD_X, TEXT_PX, line_images, render_strokes
from bom.read_text.dash_split import split_at_loose_dashes
from bom.read_text.ocr import MODELS, Ocr
from bom.strikes.rules import OK, mark_cells

SAMPLE_DIR = Path(r"C:\sample_data")
TRUTH = Path(r"C:\sample_data\ground_truth_1000.json")
PART_NO_COL = 1
TRAIN = (0, 574)     # sorted 목록 index → case_0001~0574 (docs/학습/30 5절)
VAL = (574, 697)     # case_0575~0697. test(0698~0820)는 학습 후 비교용이라 여기서 안 씀
BACKBONE = "pool2d_2.tmp_0"   # 백본 끝 [1, 480, 1, 위치 수] (31 2절)
NECK = "squeeze_0.tmp_0"      # 넥 끝 [1, 120, 위치 수]
SEED = 0                      # 줄이기 난수 고정 (다시 돌려도 같은 결과)
TARGETS = "0O1"               # 벡터를 모을 글자 (0/O 본 실험 + 0/1 도구 확인)
# 위치 확인 검사: 최종 출력에서 이 글자 중 하나가 나오면 위치가 맞은 것 (0/O 혼동은 모델 탓이라 위치 확인에선 통과)
ACCEPT = {"0": "0O", "O": "0O", "1": "1"}
ALONE = "0O"                  # 글자 하나 그림도 만들 글자
MODES = ["조각", "글자 하나"]   # 조각: 실제 읽기와 같은 그림 / 글자 하나: 덩어리 하나만 그린 그림
# (그림 종류, 글자 쌍, 제목)
PAIRS = [("조각", ("0", "1"), "도구 확인 검사"), ("조각", ("0", "O"), "본 실험 (조각 그림)"),
         ("글자 하나", ("0", "O"), "문맥 통제 (글자 하나 그림)")]
EXPECT = 0.95                 # 위치 확인·도구 확인 검사 통과 기준 (제안값: "거의 100%"를 숫자로)


# ── 1. 도면 → 품번 칸 ────────────────────────────────────────────────
def part_no_cells(pdf: Path, truth: dict):
    """도면 하나 → 품번 칸마다 (줄 선분 목록[위 → 아래], 정답 품번). 그리고 글자 높이
    순서는 compare_readers 줄 모드와 같음. 취소·검수 줄이 있는 칸은 건너뜀"""
    lines = extract_lines(str(pdf))
    match = select_bom(find_table_candidates(lines))
    if match is None:
        return [], 0.0
    grid = split_cells(match, lines)
    rows = truth["table_rows"]
    if len(rows) != len(grid.row_ys) - 2:
        return [], 0.0                       # 칸 나누기 결함 샘플 (0475·0476)
    height = text_height(strokes_by_cell(grid, lines))
    # 품번 열은 사전이 아니라 긴 취소선으로 판정 → short_cols는 비워도 품번 판정은 같음
    marks = mark_cells(grid, lines, [], short_cols=set())
    bad = {(m.row, m.col) for m in marks if m.status != OK}
    strikes = [s for m in marks for s in m.strikes]
    by_row: dict[int, list[list[Line]]] = {}
    for im in line_images(grid, lines, height, strikes):   # 실제 줄 모드와 같은 줄 나누기
        if im.col == PART_NO_COL and (im.row, im.col) not in bad:
            by_row.setdefault(im.row, []).append(im.strokes)
    cells = [(by_row[r], rows[r - 1]["part_no"]) for r in sorted(by_row) if 1 <= r <= len(rows)]
    return cells, height


# ── 2. 덩어리 ↔ 정답 글자 짝짓기 ─────────────────────────────────────
def _left(group: list[Line]) -> float:
    return min(min(s.x1, s.x2) for s in group)


def label_clumps(cell_lines: list[list[Line]], answer: str):
    """칸 → [(줄 번호, 덩어리, 정답 글자)]. 개수가 다르면 None (31 8절)
    줄을 위 → 아래로, 줄 안은 왼쪽 → 오른쪽으로 덩어리를 이어 붙여 띄어쓰기 뺀 정답과 하나씩 짝지음"""
    clumps = [(i, g) for i, strokes in enumerate(cell_lines)
              for g in sorted(split_by_gap(strokes), key=_left)]
    chars = answer.replace(" ", "")
    if len(clumps) != len(chars):
        return None                          # 어느 글자가 어느 덩어리인지 모름 → 버림
    return [(i, g, ch) for (i, g), ch in zip(clumps, chars)]


# ── 3. 줄 → 조각 (실제 읽기와 같은 단위) ─────────────────────────────
def parts_of(strokes: list[Line], height: float):
    """줄 → [(조각 그림, 조각 왼쪽 끝 x, 조각 선분 id 집합)]. 떨어진 '-'는 조각이 아니라 빠짐 (31 9절)
    실제 읽기(read_line_text)는 OCR이 붙은 '-'를 놓치면 다시 자르지만(21496줄 중 2줄) 여기선 첫 자르기만 씀"""
    result = []
    for part in split_at_loose_dashes(strokes, height):
        if isinstance(part, str):
            continue                         # 우리가 넣는 '-' (그림 없음)
        result.append((render_strokes(part, height), _left(part), {id(s) for s in part}))
    return result


# ── 4. 모델 중간 층 + 최종 출력 꺼내기 ────────────────────────────────
class Probe:
    def __init__(self):
        self.ocr = Ocr("en")                 # 전처리·글자 목록을 RapidOCR 것 그대로 쓰려고
        model = onnx.load(MODELS["en"]["rec_model_path"])
        self.final_name = model.graph.output[0].name   # 원래 출력 (softmax_2.tmp_0, 위치마다 97가지 확률)
        for name in (BACKBONE, NECK):
            # 중간 층을 출력 목록에 추가한 사본을 메모리에서 만듦 (원본 파일은 그대로)
            model.graph.output.append(onnx.ValueInfoProto(name=name))
        self.session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        # 출력 번호 → 글자: ['blank'] + en_dict 95개 + [' '] (RapidOCR CTCLabelDecode와 같은 목록)
        self.chars = self.ocr.engine.text_rec.postprocess_op.character

    def features(self, image: np.ndarray):
        """조각 그림 → (백본 [480, 위치 수], 넥 [120, 위치 수], 위치마다 최종 답 글자 list,
                      모델 입력 폭 px(오른쪽 0 채움 포함), 가로 축소 비율)
        모델은 한 번만 돌림: 세 출력이 같이 나옴"""
        engine = self.ocr.engine
        img = engine.load_img(image)          # Ocr.read_line과 같은 길: 3채널 확인
        img, _, _ = engine.preprocess(img)    # 긴 변 2000 초과·짧은 변 30 미만일 때만 크기 바꿈 (우리 그림은 해당 없음)
        rec = engine.text_rec
        _, img_h, img_w = rec.rec_image_shape  # [3, 48, 320]
        h, w = img.shape[:2]
        max_wh_ratio = max(img_w / img_h, w / h)   # 그림 한 장일 때 text_rec.__call__이 쓰는 값
        # resize_norm_img는 높이를 48로 맞추고 폭도 같은 비율로 바꿈 (31 12절)
        #   그림 높이가 48보다 크면(아래로 내려간 획이 있는 줄) 폭도 줄어듦 → 위치 계산에 이 비율이 필요
        resized_w = min(int(img_h * max_wh_ratio), math.ceil(img_h * w / h))   # resize_norm_img와 같은 식
        x_scale = resized_w / w
        norm = rec.resize_norm_img(img, max_wh_ratio)[np.newaxis]   # [1, 3, 48, 폭], −1~1, 오른쪽 0 채움
        final, backbone, neck = self.session.run([self.final_name, BACKBONE, NECK], {self.input_name: norm})
        answers = [self.chars[i] for i in final[0].argmax(axis=1)]  # 위치마다 확률이 가장 큰 글자
        return backbone[0, :, 0, :], neck[0], answers, norm.shape[3], x_scale


# ── 5. 덩어리 → 위치 범위 → 벡터 4개 ─────────────────────────────────
def clump_positions(clump: list[Line], part_x0: float, height: float, n_pos: int, padded_w: int,
                    x_scale: float):
    """덩어리 x 범위 → 그림 px (cell_image._draw와 같은 식) → 모델 입력 px (× 가로 축소 비율)
    → 출력 위치 (첫, 가운데, 끝)"""
    scale = TEXT_PX / height
    xs = [v for s in clump for v in (s.x1, s.x2)]
    px_l = ((min(xs) - part_x0) * scale + PAD_X) * x_scale
    px_r = ((max(xs) - part_x0) * scale + PAD_X) * x_scale
    per_pos = padded_w / n_pos               # 위치 하나 = 몇 px (측정값 8)
    first = min(int(px_l // per_pos), n_pos - 1)
    last = min(int(px_r // per_pos), n_pos - 1)
    mid = min(int(((px_l + px_r) / 2) // per_pos), n_pos - 1)
    return first, mid, last


KINDS = [("백본", "가운데"), ("백본", "평균"), ("넥", "가운데"), ("넥", "평균")]


def clump_vectors(first: int, mid: int, last: int, backbone, neck):
    """위치 범위 → {(백본|넥, 가운데|평균): 벡터}"""
    out = {}
    for layer, feat in (("백본", backbone), ("넥", neck)):
        out[(layer, "가운데")] = feat[:, mid]
        out[(layer, "평균")] = feat[:, first:last + 1].mean(axis=1)
    return out


# ── 6. 모으기 → 검증 → 로지스틱 회귀 ─────────────────────────────────
def collect(pdfs: list[Path], truth: dict, probe: Probe):
    """도면들 → ({그림 종류: (벡터 {종류: [n, 차원]}, 정답 글자 [n])}, 집계)"""
    store = {mode: ({k: [] for k in KINDS}, []) for mode in MODES}
    stat = Counter()   # 칸, 버린 칸, 버린 글자별 개수, 위치 확인 (그림 종류·글자별 대상·통과)

    def add(mode, ch, first, mid, last, backbone, neck, answers):
        # 위치 확인 검사: 범위 안 최종 답에 받아 줄 글자가 하나라도 있나
        stat[f"위치 {mode} {ch}"] += 1
        stat[f"위치 통과 {mode} {ch}"] += any(a in ACCEPT[ch] for a in answers[first:last + 1])
        v = clump_vectors(first, mid, last, backbone, neck)
        vecs, labels = store[mode]
        for k in KINDS:
            vecs[k].append(v[k])
        labels.append(ch)

    for pdf in pdfs:
        cells, height = part_no_cells(pdf, truth[pdf.name])
        for cell_lines, answer in cells:
            stat["칸"] += 1
            paired = label_clumps(cell_lines, answer)
            if paired is None:
                stat["버린 칸"] += 1
                for ch in TARGETS:
                    stat[f"버린 {ch}"] += answer.count(ch)
                continue
            for line_no, strokes in enumerate(cell_lines):
                targets = [(g, ch) for i, g, ch in paired if i == line_no and ch in TARGETS]
                if not targets:
                    continue                 # 대상 글자가 없는 줄은 모델에 안 넣음
                for image, x0, ids in parts_of(strokes, height):
                    inside = [(g, ch) for g, ch in targets if id(g[0]) in ids]   # 이 조각에 든 덩어리
                    if not inside:
                        continue
                    backbone, neck, answers, padded_w, x_scale = probe.features(image)
                    for g, ch in inside:
                        first, mid, last = clump_positions(g, x0, height, backbone.shape[1], padded_w, x_scale)
                        add("조각", ch, first, mid, last, backbone, neck, answers)
                        if ch in ALONE:
                            # 글자 하나 그림: 이 덩어리 선분만 그림 → 옆 글자 없음, 0과 O 모두 그림 맨 앞
                            bb, nk, ans, pw, xs = probe.features(render_strokes(g, height))
                            f, m, l = clump_positions(g, _left(g), height, bb.shape[1], pw, xs)
                            add("글자 하나", ch, f, m, l, bb, nk, ans)
    data = {mode: ({k: np.array(v) for k, v in vecs.items()}, np.array(labels))
            for mode, (vecs, labels) in store.items()}
    return data, stat


def balance(labels: np.ndarray, pair: tuple[str, str], rng: np.random.Generator) -> np.ndarray:
    """두 글자 중 많은 쪽을 적은 쪽 개수만큼 무작위로 남긴 index (언더샘플링, 31 6절)"""
    a = np.flatnonzero(labels == pair[0])
    b = np.flatnonzero(labels == pair[1])
    n = min(len(a), len(b))
    keep_a = rng.choice(a, size=n, replace=False)
    keep_b = rng.choice(b, size=n, replace=False)
    return np.sort(np.concatenate([keep_a, keep_b]))


def mark(ok: bool) -> str:
    return "✓" if ok else "✗"


def main() -> None:
    start = time.perf_counter()
    truth = {d["pdf_file"]: d for d in json.loads(TRUTH.read_text(encoding="utf-8"))}
    pdfs = sorted(SAMPLE_DIR.glob("case_*.pdf"))
    probe = Probe()
    rng = np.random.default_rng(SEED)

    data = {}
    for name, (lo, hi) in (("train", TRAIN), ("val", VAL)):
        data[name], stat = collect(pdfs[lo:hi], truth, probe)
        labels = data[name]["조각"][1]
        counts = " / ".join(f"{ch} {int((labels == ch).sum())}" for ch in TARGETS)
        dropped = " / ".join(f"{ch} {stat[f'버린 {ch}']}" for ch in TARGETS)
        print(f"{name} (case {lo + 1:04d}~{hi:04d}): 칸 {stat['칸']}, 버린 칸 {stat['버린 칸']} ({dropped}), "
              f"모은 글자 {counts}")
        for mode in MODES:
            for ch in TARGETS if mode == "조각" else ALONE:
                n, ok = stat[f"위치 {mode} {ch}"], stat[f"위치 통과 {mode} {ch}"]
                rate = ok / max(n, 1)
                print(f"  위치 확인 검사 ({mode} 그림) {ch}: {ok}/{n} ({rate:.1%}) "
                      f"기대 ≥ {EXPECT:.0%} {mark(rate >= EXPECT)}")

    for mode, pair, title in PAIRS:
        train_x, train_y = data["train"][mode]
        val_x, val_y = data["val"][mode]
        tr = balance(train_y, pair, rng)
        va = balance(val_y, pair, rng)
        a, b = pair
        print(f"\n{title}: {a} vs {b} (1:1, train {len(tr)}, val {len(va)}, 찍기 기준 50%)")
        print(f"{'층':<4}{'벡터':<6}{'차원':>6}{'정확도':>9}{f'{a} 재현율':>10}{f'{b} 재현율':>10}")
        for k in KINDS:
            # 표준화(열마다 평균 0·분산 1) 후 로지스틱 회귀. 선형 분류기라 층이 이미 가른 차이만 잡음
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
            clf.fit(train_x[k][tr], train_y[tr])
            pred = clf.predict(val_x[k][va])
            want = val_y[va]
            acc = (pred == want).mean()
            rec_a = (pred[want == a] == a).mean()   # 정답 a를 a로
            rec_b = (pred[want == b] == b).mean()   # 정답 b를 b로
            check = f" 기대 ≥ {EXPECT:.0%} {mark(acc >= EXPECT)}" if pair == ("0", "1") else ""
            print(f"{k[0]:<4}{k[1]:<6}{train_x[k].shape[1]:>6}{acc:>9.1%}{rec_a:>10.1%}{rec_b:>10.1%}{check}")
    print(f"\n{time.perf_counter() - start:.0f}초")


if __name__ == "__main__":
    main()
