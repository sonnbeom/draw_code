"""구현 순서 6번: 모든 줄의 넥 출력을 한 번만 계산해 저장 (docs/학습/39 3절, Claude 작성).

백본·넥은 동결이라 같은 줄 그림이면 넥 출력이 늘 같다. 저장해 두면 학습은 헤드(FC)만 되풀이하면 된다.
Paddle은 한 줄에 약 0.45초라 ONNX로 계산한다 (약 0.012초). 운영에서 도는 것도 ONNX다.
  - train: 실제 + 합성 41,740줄 / val: case 0575~0697의 11,210줄
  - 줄마다 띠 수가 달라서 모든 줄의 띠를 한 줄로 이어 저장하고, 줄마다 시작 위치와 띠 수를 따로 적는다
출력: train/data/neck/{train,val}.f32 (띠마다 숫자 120개, float32), {train,val}.json (줄 목록)
읽기: np.fromfile("train.f32", np.float32).reshape(-1, 120)[시작 : 시작 + 띠]
실행: train\\.venv\\Scripts\\python.exe explore\\train_head\\save_neck.py
"""

import json
import time
from itertools import groupby
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

from measure_gradient import OLD_PROBS, TRAIN, prepare, read_labels

ONNX = TRAIN / "inference" / "en_rec_before.onnx"   # 학습용 가중치를 그대로 변환한 것 (38 6절)
NECK = "p2o.pd_op.transpose.8.0"                    # 헤드(FC) 바로 앞 값의 이름
OUT = TRAIN / "data" / "neck"
THREADS = 12
EXPECTED = {"train": 41740, "val": 11210}


def load_onnx():
    """→ (넥 출력까지 내보내는 실행기, FC 가중치 [120, 97], FC 편향 [97]). 모델 파일은 고치지 않음"""
    model = onnx.load(str(ONNX))
    # ONNX는 마지막 출력만 돌려주므로, 메모리에 읽은 사본에 넥 출력을 출력으로 추가
    model.graph.output.append(helper.make_tensor_value_info(NECK, TensorProto.FLOAT, None))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = THREADS
    session = ort.InferenceSession(model.SerializeToString(), opts, providers=["CPUExecutionProvider"])
    const = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer
             if t.name in ("linear_8.w_0", "linear_8.b_0")}
    return session, const["linear_8.w_0"], const["linear_8.b_0"]


def train_lines() -> list[dict]:
    """학습 줄: 줄마다 정답이 있음"""
    return [{"그림": str(p), "정답": text, "열": col} for p, text, col in read_labels()]


def val_lines() -> list[dict]:
    """val 줄: 정답은 칸 단위 (두 줄 품명은 두 줄의 정답이 같음). 칸 = cells.json에서 몇 번째 칸인지"""
    folder = TRAIN / "data" / "eval" / "val"
    cells = json.loads((folder / "cells.json").read_text(encoding="utf-8"))
    return [{"그림": str(folder / "img" / f), "정답": c["정답"], "열": c["열"], "칸": i,
             "key": f"{c['case']}_{c['col']}_{c['row']}_{n}"}        # old_probs.npz의 이름
            for i, c in enumerate(cells) for n, f in enumerate(c["그림"])]


def min_steps(text: str) -> int:
    """CTC로 이 정답을 쓰려면 필요한 최소 띠 수: 글자 수 + 같은 글자가 이어진 곳마다 blank 1개"""
    return sum(2 * len(list(g)) - 1 for _, g in groupby(text))


def save(name: str, lines: list[dict], session) -> None:
    """넥 출력을 {name}.f32에 이어 쓰고, 줄마다 시작·띠를 적어 {name}.json에 저장"""
    start_time, start = time.perf_counter(), 0
    index_path = OUT / f"{name}.json"
    index_path.unlink(missing_ok=True)      # json은 끝까지 저장됐을 때만 있게 함
    input_name = session.get_inputs()[0].name
    with open(OUT / f"{name}.f32", "wb") as f:
        for n, line in enumerate(lines, 1):
            # 한 줄씩 넣음: 묶으면 짧은 줄에 채운 빈칸이 넥 계산에 섞임
            feat = session.run([NECK], {input_name: prepare(Path(line["그림"]))[None]})[0][0]   # [띠, 120]
            f.write(feat.astype(np.float32).tobytes())
            line["시작"], line["띠"] = start, len(feat)
            start += len(feat)
            if n % 5000 == 0:
                print(f"  ... {name} {n}/{len(lines)}줄, {time.perf_counter() - start_time:.0f}초", flush=True)
    index_path.write_text(json.dumps(lines, ensure_ascii=False), encoding="utf-8")
    print(f"{name} 저장 끝: {len(lines)}줄, {time.perf_counter() - start_time:.0f}초", flush=True)


def load(name: str) -> tuple[np.ndarray, list[dict]]:
    """저장한 것 읽기 → (모든 띠 [전체 띠, 120], 줄 목록)"""
    feats = np.fromfile(OUT / f"{name}.f32", np.float32).reshape(-1, 120)
    return feats, json.loads((OUT / f"{name}.json").read_text(encoding="utf-8"))


def check(weight: np.ndarray, bias: np.ndarray) -> list[tuple[str, str, str, bool]]:
    """저장한 파일을 다시 읽어 확인 → (항목, 기대, 실제, 통과)"""
    results = []
    for name, want in EXPECTED.items():
        feats, lines = load(name)
        results.append((f"{name} 줄 수", str(want), str(len(lines)), len(lines) == want))
        total = sum(ln["띠"] for ln in lines)
        results.append((f"{name} 띠 수 (목록 = 파일)", str(total), str(len(feats)), total == len(feats)))
        bad = int((~np.isfinite(feats)).sum())
        results.append((f"{name} 무한대·NaN", "0", str(bad), bad == 0))

        if name == "train":     # 띠가 모자라면 CTC 손실이 무한대가 됨
            short = sum(ln["띠"] < min_steps(ln["정답"]) for ln in lines)
            results.append(("train 띠가 정답보다 모자란 줄", "0", str(short), short == 0))
        else:                   # 저장한 값 → FC → softmax = 학습 전 확률표인가 (39 3절 확인 1)
            old = np.load(OLD_PROBS)
            same, worst = 0, 0.0
            for ln in lines:
                score = feats[ln["시작"]:ln["시작"] + ln["띠"]] @ weight + bias      # FC = 곱하고 더하기
                score -= score.max(axis=1, keepdims=True)
                prob = np.exp(score)
                prob /= prob.sum(axis=1, keepdims=True)
                was = old[ln["key"]]
                if prob.shape != was.shape:
                    worst = float("inf")
                    continue
                same += bool((prob.argmax(1) == was.argmax(1)).all())
                worst = max(worst, float(np.abs(prob - was).max()))
            results.append(("val 1등 글자가 학습 전과 같은 줄", str(want), str(same), same == want))
            results.append(("val 확률 차이", "< 0.001", f"{worst:.1e}", worst < 0.001))
    return results


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    session, weight, bias = load_onnx()
    save("train", train_lines(), session)
    save("val", val_lines(), session)

    results = check(weight, bias)
    print()
    for item, want, got, ok in results:
        print(f"{'✓' if ok else '✗'} {item}: 기대 {want}, 실제 {got}")
    print(f"통과 {sum(r[3] for r in results)}/{len(results)}")


if __name__ == "__main__":
    main()
