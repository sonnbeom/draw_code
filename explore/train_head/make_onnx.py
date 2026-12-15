"""구현 순서 7번 ①: 최고 기록 FC 상수를 넣은 새 ONNX 만들기 (docs/학습/37).

학습 전 ONNX(en_rec_before.onnx)를 읽어 FC 상수 두 개(linear_8.w_0 [120, 97], linear_8.b_0 [97])만
best_fc.npz 값으로 바꿔 en_rec_after.onnx로 저장한다. 원본은 고치지 않는다.
best_fc.npz는 원래 넥 값용 상수라(train.py to_original) ONNX의 MatMul(넥 @ w) + Add(b)에 그대로 들어간다.

저장 후 확인 (기대 vs 실제):
  1) 바뀐 상수는 두 개뿐이고, 나머지 298개는 원본과 똑같다
  2) 새 ONNX에 val 그림을 처음부터 넣은 출력(확률)이 저장한 넥 값 @ 새 상수 → softmax와 같다
     (배열 방향·표준화 되돌리기가 틀렸으면 여기서 어긋남)
  3) val 채점(score.py)을 새 상수로 다시 해서 학습이 끝날 때 본 값과 같다 → 2단계(raw_chars) 기대값으로 출력
실행: train\\.venv\\Scripts\\python.exe explore\\train_head\\make_onnx.py
다음: .venv\\Scripts\\python.exe -m explore.measure_ocr.raw_chars val after train\\inference\\en_rec_after.onnx
"""

from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper

from measure_gradient import prepare
from save_neck import ONNX, load
from score import BEFORE, score, zero_o_mean
from shape_val import BEST

AFTER = ONNX.with_name("en_rec_after.onnx")
FC = ("linear_8.w_0", "linear_8.b_0")
SAMPLE = 300                  # 확인 2에 쓸 val 줄 수 (앞에서부터 고르게 뽑음)
BEST_MEAN = 0.9907            # 학습이 끝날 때 본 0/O 평균 (트러블슈팅 44 5-1절)


def build() -> dict[str, np.ndarray]:
    """새 ONNX 저장 → 바꾼 상수 {이름: 값}"""
    best = np.load(BEST)
    new = {"linear_8.w_0": best["weight"].astype(np.float32), "linear_8.b_0": best["bias"].astype(np.float32)}
    model = onnx.load(str(ONNX))
    for t in model.graph.initializer:
        if t.name in new:
            old = numpy_helper.to_array(t)
            assert old.shape == new[t.name].shape, f"{t.name} 모양 {old.shape} ≠ {new[t.name].shape}"
            t.CopyFrom(numpy_helper.from_array(new[t.name], t.name))
    onnx.checker.check_model(model)
    onnx.save(model, str(AFTER))
    print(f"저장: {AFTER} (최고 기록 이터레이션 {int(best['it'])})")
    return new


def check_constants(new) -> list[tuple[str, str, str, bool]]:
    """확인 1: 저장한 파일을 다시 읽어 상수를 원본과 비교"""
    before = {t.name: numpy_helper.to_array(t) for t in onnx.load(str(ONNX)).graph.initializer}
    after = {t.name: numpy_helper.to_array(t) for t in onnx.load(str(AFTER)).graph.initializer}
    changed = sorted(n for n in before if not np.array_equal(before[n], after[n]))
    same = sum(np.array_equal(before[n], after[n]) for n in before)
    put = all(np.array_equal(after[n], new[n]) for n in FC)
    return [
        ("상수 개수", str(len(before)), str(len(after)), len(before) == len(after)),
        ("바뀐 상수", ", ".join(FC), ", ".join(changed) or "없음", changed == sorted(FC)),
        ("그대로인 상수", str(len(before) - 2), str(same), same == len(before) - 2),
        ("FC 자리에 들어간 값 = best_fc.npz", "같음", "같음" if put else "다름", put),
    ]


def check_outputs(new, feats, lines) -> list[tuple[str, str, str, bool]]:
    """확인 2: 새 ONNX에 그림을 처음부터 넣은 확률 vs 저장한 넥 값으로 계산한 확률"""
    session = ort.InferenceSession(str(AFTER), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    picks = [lines[i] for i in np.linspace(0, len(lines) - 1, SAMPLE).astype(int)]
    same, worst = 0, 0.0
    for ln in picks:
        prob = session.run(None, {input_name: prepare(Path(ln["그림"]))[None]})[0][0]       # [띠, 97], softmax 뒤
        logit = feats[ln["시작"]:ln["시작"] + ln["띠"]] @ new["linear_8.w_0"] + new["linear_8.b_0"]
        want = np.exp(logit - logit.max(axis=1, keepdims=True))
        want /= want.sum(axis=1, keepdims=True)
        if prob.shape != want.shape:
            worst = float("inf")
            continue
        same += bool((prob.argmax(1) == want.argmax(1)).all())
        worst = max(worst, float(np.abs(prob - want).max()))
    return [
        (f"val {SAMPLE}줄: 1등 글자가 모든 띠에서 같은 줄", str(SAMPLE), str(same), same == SAMPLE),
        ("확률 차이 최대", "< 0.001", f"{worst:.1e}", worst < 0.001),
    ]


def main():
    new = build()
    feats, lines = load("val")
    results = check_constants(new) + check_outputs(new, feats, lines)

    result = score(feats, lines, new["linear_8.w_0"], new["linear_8.b_0"])
    mean = zero_o_mean(result)
    results.append(("val 0/O 평균 (score.py)", f"{BEST_MEAN:.2%}", f"{mean:.2%}", round(mean, 4) == BEST_MEAN))

    print()
    for item, want, got, ok in results:
        print(f"{'✓' if ok else '✗'} {item}: 기대 {want}, 실제 {got}")
    print(f"통과 {sum(r[3] for r in results)}/{len(results)}")

    print("\n2단계(raw_chars val after) 기대값 = 지금 새 상수로 낸 val 점수:")
    for name, (ok, n) in result.items():
        b_ok, _ = BEFORE[name]
        print(f"  {name}: {ok}/{n} (학습 전 {b_ok}/{n})")


if __name__ == "__main__":
    main()
