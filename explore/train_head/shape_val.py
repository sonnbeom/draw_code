"""지름길 검사: 모양 val로 FC가 0/O를 모양으로 읽는지 본다 (docs/학습/트러블슈팅/44).

  - 모양 val = val 도면 바탕 합성 줄 2,000개, 0/O 자리 반반 무작위 (build_shape_val.py)
    앞 글자로는 답을 알 수 없어서, 앞 글자로 찍으면 틀리고 모양을 봐야 맞힘
  - 0/O 자리마다: 읽은 줄의 길이가 정답과 같고 그 자리 글자가 같으면 맞힘 (길이가 다르면 그 줄의 0/O는 모두 틀림)
  - 통과: 숫자 영(0)과 알파벳 오(O) 각각 PASS 이상
  - 글자 하나 그림 4종은 참고로만 출력 (학습 데이터에 없는 "이웃 없는 글자"라 판정에 안 씀, 44 2-1절)
넥 출력은 처음 한 번 계산해 train/data/eval/shape_val/neck.npz에 저장
실행 (최고 기록 상수 검사): train\\.venv\\Scripts\\python.exe explore\\train_head\\shape_val.py
"""

import csv
import json
from itertools import groupby
from pathlib import Path

import cv2
import numpy as np

from measure_gradient import CHARS, INDEX, TRAIN, prepare
from save_neck import NECK, load_onnx

FOLDER = TRAIN / "data" / "eval" / "shape_val"
GLYPHS = TRAIN / "data" / "eval" / "val"
BEST = TRAIN / "data" / "head" / "best_fc.npz"
PASS = 0.90                   # 숫자 영(0)·알파벳 오(O) 각각 (44 4절)


def decode(feat: np.ndarray, w: np.ndarray, b: np.ndarray) -> str:
    """넥 출력 [띠, 120] → 글자 (CTC: 같은 글자 이어짐을 하나로, blank 뺌)"""
    return "".join(CHARS[k] for k, _ in groupby((feat @ w + b).argmax(axis=1)) if k != 0)


def _neck(session, path: Path) -> np.ndarray:
    return session.run([NECK], {session.get_inputs()[0].name: prepare(path)[None]})[0][0]


def load_shape_val(session=None) -> list[tuple[np.ndarray, str]]:
    """→ [(넥 출력, 정답)]. 저장한 넥 출력이 없으면 ONNX로 계산해 저장"""
    with open(FOLDER / "labels.tsv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))
    cache = FOLDER / "neck.npz"
    if not cache.exists():
        session = session or load_onnx()[0]
        feats = [_neck(session, FOLDER / "img" / r["그림"]) for r in rows]
        np.savez(cache, feats=np.concatenate(feats), steps=np.array([len(x) for x in feats]))
    data = np.load(cache)
    ends = np.cumsum(data["steps"])
    return [(data["feats"][e - n:e], r["정답"]) for e, n, r in zip(ends, data["steps"], rows)]


def shape_score(lines, w, b) -> dict[str, tuple[int, int]]:
    """→ {"0": (맞힘, 전체), "O": (맞힘, 전체)}"""
    hit, total = {"0": 0, "O": 0}, {"0": 0, "O": 0}
    for feat, answer in lines:
        read = decode(feat, w, b)
        for i, ch in enumerate(answer):
            if ch in "0O":
                total[ch] += 1
                hit[ch] += len(read) == len(answer) and read[i] == ch
    return {ch: (hit[ch], total[ch]) for ch in "0O"}


def load_glyphs(session) -> dict[tuple[str, int], np.ndarray]:
    """글자 하나 그림 → {(정답, 그림 높이): 넥 출력}. 서로 다른 그림은 4종뿐 (37 2-1절)"""
    out = {}
    for g in json.loads((GLYPHS / "glyphs.json").read_text(encoding="utf-8")):
        path = GLYPHS / "img" / g["그림"]
        key = (g["정답"], cv2.imread(str(path)).shape[0])
        if key not in out:
            out[key] = _neck(session, path)
    return out


def report(lines, glyphs, w, b, when: str) -> bool:
    """모양 val 판정 + 글자 하나 그림 참고 출력 → 통과 여부"""
    r = shape_score(lines, w, b)
    rates = {ch: ok / n for ch, (ok, n) in r.items()}
    passed = all(v >= PASS for v in rates.values())
    print(f"  {when} 모양 val: 숫자 영(0) {r['0'][0]}/{r['0'][1]} ({rates['0']:.1%}), "
          f"알파벳 오(O) {r['O'][0]}/{r['O'][1]} ({rates['O']:.1%}) → 기준 각각 {PASS:.0%} "
          f"{'✓ 통과' if passed else '✗ 실패'}", flush=True)
    reads = []
    for (ans, h), feat in sorted(glyphs.items()):
        logit = feat @ w + b
        t = int(np.argmax(np.maximum(logit[:, INDEX["0"]], logit[:, INDEX["O"]])))   # 둥근 글자가 가장 센 띠
        reads.append(f"{ans}(높이 {h}) → {decode(feat, w, b)!r} [O−0 {logit[t, INDEX['O']] - logit[t, INDEX['0']]:+.1f}]")
    print(f"  {when} 글자 하나 그림 (참고): " + ", ".join(reads), flush=True)
    return passed


def main():
    session, weight, bias = load_onnx()
    lines, glyphs = load_shape_val(session), load_glyphs(session)
    best = np.load(BEST)
    print(f"모양 val {len(lines)}줄, 최고 기록 상수: 이터레이션 {int(best['it'])}")
    report(lines, glyphs, weight, bias, "학습 전")      # 숫자 영(0) 19.6%, 알파벳 오(O) 76.5%가 나와야 함
    report(lines, glyphs, best["weight"], best["bias"], "최고 기록")


if __name__ == "__main__":
    main()
