"""구현 순서 5번: 헤드 상수의 기울기 크기를 재서 학습률 출발점을 계산 (docs/학습/33 5절, Claude 작성).

학습은 하지 않는다. 기울기를 계산만 하고 상수에 적용하지 않으므로 모델은 그대로다.
  1) 줄 그림 → 백본·넥 (동결) → 띠마다 숫자 120개
  2) 띠마다 숫자 120개 → CTC 헤드(FC) → 글자 97종 점수 → CTC 손실 → 헤드 상수의 기울기
  3) 학습률 = 원하는 스텝 × (1 − β) ÷ 0/O 상수의 기울기 크기
확인: 모델 출력이 지금 ONNX와 같은지 (39 3절 확인 1) / 첫 손실이 낮은지 (확인 2) / 나머지 글자 기울기가 작은지 (33 4절)
실행: train\\.venv\\Scripts\\python.exe explore\\train_head\\measure_gradient.py
"""

import csv
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TRAIN = ROOT / "train"
sys.path.insert(0, str(TRAIN / "PaddleOCR"))
sys.stdout.reconfigure(encoding="utf-8")

import cv2
import numpy as np
import paddle
import yaml
from ppocr.modeling.architectures import build_model

CONFIG = TRAIN / "PaddleOCR" / "configs" / "rec" / "PP-OCRv4" / "en_PP-OCRv4_mobile_rec.yml"
WEIGHTS = TRAIN / "pretrain_models" / "en_PP-OCRv4_rec_train" / "best_accuracy.pdparams"
OLD_PROBS = Path(r"C:\tmp_check\compare_onnx_out\old_probs.npz")   # 지금 ONNX의 val 확률표 (38 6-3절)

BATCH = 96            # 39 7절
BATCHES = 20          # 몇 묶음을 잴지
SEED = 0
BETA = 0.9            # 33 7절
STEP = 0.0005 / 10    # 원하는 스텝 = 원래 Adam 학습률 ÷ 10 (33 5절)
CHECK_LINES = 300     # 확인 1에 쓸 val 줄 수

# 글자 번호: 0 = blank, 1~95 = 글자 목록, 96 = 공백
# 글자 목록의 95번째도 공백이라 공백이 두 번 있다. dict는 뒤의 값이 남으므로 96 (PaddleOCR CTCLabelEncode와 같음)
CHARS = ["blank"] + (ROOT / "models" / "en_dict.txt").read_text(encoding="utf-8").split("\n")[:95] + [" "]
INDEX = {ch: i for i, ch in enumerate(CHARS)}


def load_model():
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["Architecture"]
    # 출력 글자 수. NRTR(보조 헤드)은 안 쓰지만 모델을 만들려면 필요 (글자 + 특수 기호 4개 − blank 1개)
    config["Head"]["out_channels_list"] = {"CTCLabelDecode": 97, "NRTRLabelDecode": 100}
    model = build_model(config)
    weights, wanted = paddle.load(str(WEIGHTS)), model.state_dict()
    missing = [k for k in wanted if k.startswith(("backbone", "head.ctc"))
               and (k not in weights or list(weights[k].shape) != list(wanted[k].shape))]
    assert not missing, f"가중치를 못 넣은 곳: {missing[:5]}"
    model.set_state_dict(weights)
    model.eval()
    return model


def prepare(path: Path) -> np.ndarray:
    """줄 그림 → 모델 입력 [3, 48, W]. RapidOCR resize_norm_img와 같음 (가로 최소 320, 39 2절)"""
    img = cv2.imread(str(path))
    h, w = img.shape[:2]
    # RapidOCR은 이 범위 밖 그림의 크기를 한 번 더 바꾼다. 우리 그림엔 없다고 보고, 있으면 멈춤
    assert min(h, w) >= 30 and max(h, w) <= 2000, f"{path.name} {w}x{h}"
    width = int(48 * max(320 / 48, w / h))
    resized = min(width, math.ceil(48 * w / h))
    out = np.zeros((3, 48, width), dtype=np.float32)
    out[:, :, :resized] = (cv2.resize(img, (resized, 48)).astype(np.float32).transpose(2, 0, 1) / 255 - 0.5) / 0.5
    return out


def neck_output(model, path: Path) -> np.ndarray:
    """줄 그림 한 장 → 넥 출력 [띠, 120]. 한 장씩 넣어 빈칸이 다른 줄 때문에 늘어나지 않게 함"""
    with paddle.no_grad():
        x = paddle.to_tensor(prepare(path)[None])
        return model.head.ctc_encoder(model.backbone(x))[0].numpy()


def ctc_losses(fc, feats: list[np.ndarray], texts: list[str]):
    """넥 출력 여러 줄 → 줄마다 CTC 손실. 짧은 줄은 0으로 채우고, 진짜 띠 개수를 알려 줘서 손실에서 뺌"""
    steps = [len(f) for f in feats]
    labels = [[INDEX[ch] for ch in t] for t in texts]
    x = np.zeros((len(feats), max(steps), 120), dtype=np.float32)
    y = np.zeros((len(feats), max(map(len, labels))), dtype=np.int32)
    for i, (f, lab) in enumerate(zip(feats, labels)):
        x[i, :len(f)] = f
        y[i, :len(lab)] = lab
    logits = fc(paddle.to_tensor(x)).transpose([1, 0, 2])   # CTC 함수가 [띠, 줄, 글자] 순서를 받음
    loss = paddle.nn.functional.ctc_loss(
        logits, paddle.to_tensor(y), paddle.to_tensor(steps, dtype="int64"),
        paddle.to_tensor([len(lab) for lab in labels], dtype="int64"), blank=0, reduction="none")
    return loss.reshape([-1])


def read_labels() -> list[tuple[Path, str, str]]:
    """(그림 경로, 정답, 열) 목록"""
    rows = []
    for name in ("real", "synth"):
        with open(TRAIN / "data" / name / "labels.tsv", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                rows.append((TRAIN / "data" / name / "img" / r["그림"], r["정답"], r.get("열") or "합성"))
    return rows


def check_same_model(model) -> tuple[int, int, float]:
    """확인 1: val 줄 일부에서 우리 출력과 지금 ONNX 확률표 비교 → (줄 수, 띠마다 1등 글자가 같은 줄 수, 확률 차이 최댓값)"""
    old = np.load(OLD_PROBS)
    cells = json.loads((TRAIN / "data" / "eval" / "val" / "cells.json").read_text(encoding="utf-8"))
    files = [(f"{c['case']}_{c['col']}_{c['row']}_{n}", f) for c in cells for n, f in enumerate(c["그림"])]
    files = [x for x in files if x[0] in old]
    same, worst = 0, 0.0
    sample = random.Random(SEED).sample(files, CHECK_LINES)
    for key, f in sample:
        feat = paddle.to_tensor(neck_output(model, TRAIN / "data" / "eval" / "val" / "img" / f))
        prob = paddle.nn.functional.softmax(model.head.ctc_head.fc(feat), axis=-1).numpy()
        if prob.shape != old[key].shape:
            worst = float("inf")
            continue
        same += (prob.argmax(1) == old[key].argmax(1)).all()
        worst = max(worst, float(np.abs(prob - old[key]).max()))
    return len(sample), int(same), worst


def main():
    start = time.perf_counter()
    model = load_model()
    fc = model.head.ctc_head.fc
    before = [p.numpy().copy() for p in fc.parameters()]

    n, same, worst = check_same_model(model)
    ok1 = same == n and worst < 0.001
    print(f"{'✓' if ok1 else '✗'} 확인 1 지금 ONNX와 같은 모델: 1등 글자 기대 {n}/{n} 실제 {same}/{n}, "
          f"확률 차이 기대 < 0.001 실제 {worst:.1e}  ({time.perf_counter() - start:.0f}초)", flush=True)
    if not ok1:
        return

    rows = read_labels()
    picked = random.Random(SEED).sample(rows, BATCH * BATCHES)   # 실제 + 합성을 섞어 뽑음
    grads, loss_by_col, space = [], defaultdict(list), defaultdict(list)
    for b in range(BATCHES):
        batch = picked[b * BATCH:(b + 1) * BATCH]
        feats = [neck_output(model, p) for p, _, _ in batch]
        fc.clear_gradients()
        losses = ctc_losses(fc, feats, [t for _, t, _ in batch])
        losses.mean().backward()                      # 배치 평균 손실의 기울기. 상수는 바꾸지 않음
        # 가중치 [120, 97] + 편향 [97] → [121, 97]. 세로줄 하나 = 글자 하나의 상수 121개
        grads.append(np.vstack([fc.weight.grad.numpy(), fc.bias.grad.numpy()[None]]))
        for (_, _, col), v in zip(batch, losses.numpy()):
            loss_by_col[col].append(float(v))
        for (_, text, col), f in zip(batch, feats):   # 공백 번호 확인: 모델이 공백에 쓰는 번호는 95인가 96인가
            if col == "품명" and " " in text:
                top = fc(paddle.to_tensor(f)).numpy().argmax(1)
                space[95].append(int((top == 95).sum()))
                space[96].append(int((top == 96).sum()))
        print(f"  ... 묶음 {b + 1}/{BATCHES}, 손실 {float(losses.mean()):.4f}, {time.perf_counter() - start:.0f}초", flush=True)

    grads = np.array(grads)                   # [묶음, 121, 97]
    assert np.isfinite(grads).all(), "기울기에 무한대·NaN이 있음 (글자 수보다 띠가 적은 줄?)"
    mean = grads.mean(axis=0)                 # 묶음마다 흔들리는 부분은 상쇄되고 늘 같은 방향인 부분만 남음
    zero_o = [INDEX["0"], INDEX["O"]]

    print(f"\n뽑은 줄 {len(picked)} / 전체 {len(rows)}. 모델이 공백으로 낸 띠 수: 95번 {sum(space[95])}, 96번 {sum(space[96])}")
    print("\n확인 2 첫 손실 (줄마다)")
    for col, v in sorted(loss_by_col.items()):
        print(f"  {col:<4} {len(v):>4}줄  중앙값 {np.median(v):.4f}  평균 {np.mean(v):.4f}  최대 {np.max(v):.3f}")

    print("\n글자별 기울기 (절댓값, 묶음 평균, 최댓값이 큰 순서)")
    order = np.argsort(-np.abs(mean).max(axis=0))
    print(f"  {'글자':<6} {'최댓값':>10} {'평균':>10}")
    for k in order[:15]:
        name = {" ": f"공백{k}"}.get(CHARS[k], CHARS[k])
        print(f"  {name:<6} {np.abs(mean[:, k]).max():>10.6f} {np.abs(mean[:, k]).mean():>10.6f}")
    rest = [k for k in range(97) if k not in zero_o]
    print(f"  나머지 95종의 글자별 최댓값: 중앙값 {np.median(np.abs(mean[:, rest]).max(axis=0)):.2e}")

    g = mean[:, zero_o]
    single = np.abs(grads[:, :, zero_o])      # 묶음 하나씩 볼 때
    g_max, g_mean = np.abs(g).max(), np.abs(g).mean()
    print("\n0·O 상수 242개의 기울기")
    print(f"  묶음 {BATCHES}개 평균: 최댓값 {g_max:.6f}, 평균 {g_mean:.6f} (최댓값은 평균의 {g_max / g_mean:.1f}배)")
    print(f"  큰 순서 10개: {np.round(np.sort(np.abs(g).ravel())[::-1][:10], 5)}")
    print(f"  묶음별 최댓값: {single.max(axis=(1, 2)).min():.6f} ~ {single.max(axis=(1, 2)).max():.6f}")
    i, j = np.unravel_index(np.abs(g).argmax(), g.shape)
    one = grads[:, i, zero_o[j]]
    print(f"  방향이 일정한가 (가장 큰 상수): 같은 부호 {(np.sign(one) == np.sign(g[i, j])).sum()}/{BATCHES} 묶음")

    print(f"\n학습률 = {STEP:g} × (1 − {BETA}) ÷ 기울기 크기")
    print(f"  최댓값으로 (출발점):   {STEP * (1 - BETA) / g_max:.3e}")
    print(f"  평균으로 (큰 쪽 후보): {STEP * (1 - BETA) / g_mean:.3e}")
    unchanged = all((a == p.numpy()).all() for a, p in zip(before, fc.parameters()))
    print(f"\n{'✓' if unchanged else '✗'} 헤드 상수가 그대로인가. 전체 {time.perf_counter() - start:.0f}초")


if __name__ == "__main__":
    main()
