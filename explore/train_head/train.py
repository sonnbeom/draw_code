"""구현 순서 6번 ②③: FC 상수만 학습 (docs/학습/33·36·39·42).

넥 출력은 저장해 둔 것을 읽는다 (백본·넥 동결이라 학습 중에 바뀌지 않음, 39 3-1절).
  1) 넥 값 120개 각각을 표준화(평균 0, 표준편차 1)하고, 그만큼 ONNX의 FC 상수를 바꿔 출발 (지금 모델과 같은 출력, 42)
  2) 에폭마다 train 줄을 새로 섞어 96줄씩 → CTC 손실 → 기울기 → SGD + 모멘텀으로 상수 고침
     I/NO 칸 "10" 줄은 5번 더 (43), 합성 줄은 1번 더 (44: 앞 글자 대신 모양으로 읽게)
  3) 100 이터레이션마다 원래 넥 값용 상수로 되돌려 val 채점 (score.py)
  4) 조건(네 열·감시 글자·-0S52O의 O가 학습 전 이상)을 지키며 0/O 평균이 최고 기록을 넘으면 기록 경신,
     아니면 "안 오름" (36 1·3절)
  5) 본 학습만: "안 오름" 4번 연속이면 학습률 절반 + 최고 기록으로 되돌리고 모멘텀 속도 0,
     12번(K)이면 멈춤 (39 5-3절). 최고 기록은 원래 넥 값용 상수로 저장
  짧은 탐색은 1,200 이터레이션에서 끝내고 학습률을 줄이지 않는다 (36 4-1절)
  6) 끝나면 최고 기록 상수로 지름길 검사: 모양 val 숫자 영(0)·알파벳 오(O) 각각 90% 이상 (shape_val.py, 44)
실행: 짧은 탐색  train\\.venv\\Scripts\\python.exe explore\\train_head\\train.py 1e-3
      본 학습    train\\.venv\\Scripts\\python.exe explore\\train_head\\train.py 1e-3 본
"""

import sys
import time

import numpy as np
import paddle

from measure_gradient import TRAIN, ctc_losses
from save_neck import load, load_onnx
from score import BEFORE, WATCH, score, zero_o_mean
from shape_val import load_glyphs, load_shape_val, report as report_shape

# ── 설정 ─────────────────────────────────────────────
LR = float(sys.argv[1])      # 학습률: 표준화 후 짧은 탐색으로 1e-3 (42)
FULL = sys.argv[2:] == ["본"]  # 본 학습이면 True, 아니면 짧은 탐색
MOMENTUM = 0.9               # β (33 7절)
BATCH = 96                   # 39 7절
ITERS = 1200                 # 짧은 탐색 길이 (36 6절)
EVAL_EVERY = 100             # val 재는 간격 (36 5절)
HALVE_AFTER = 4              # "안 오름" 이만큼 연속이면 학습률 절반 (39 5-3절)
K = 12                       # "안 오름" 이만큼 연속이면 멈춤 (36 6절)
SEED = 0                     # 섞는 순서 고정: 후보끼리 같은 순서로 봄 (39 7-1절)
EXTRA_INO_10 = 5             # I/NO 칸 정답 "10" 줄을 에폭마다 이만큼 더 넣음 (43: 없으면 "1O"로 읽어 I/NO 조건이 깨짐)
EXTRA_SYNTH = 1              # 합성 줄을 에폭마다 이만큼 더 넣음 (44: -I011O의 O 4/18 → 16/18, 모양 val O +3.4%p)
OUT = TRAIN / "data" / "head" / "best_fc.npz"   # 최고 기록 상수 (원래 넥 값용, ONNX FC 자리에 그대로 넣을 값)

# 매번 지켜야 하는 조건: 학습 전보다 맞힌 수가 줄면 안 됨 (36 1절, 1-1절).
# 품번 0·O는 지표라 빼고, -I011O의 O는 기록만 (끝난 뒤 모양 val과 함께 봄, 44)
GUARDS = ("I/NO", "품번", "품명", "수량", *WATCH, "-0S52O의 O")


# ── 표준화 ────────────────────────────────────────────
# 표준화한 넥 값 x' = (x − 평균) ÷ 표준편차 에 FC를 걸면
#   x' @ w' + b' = x @ (w' ÷ 표준편차) + (b' − (평균 ÷ 표준편차) @ w')
# 이므로 학습은 표준화 값으로 하고, 채점·ONNX에는 원래 넥 값용 상수로 되돌려 쓴다 (모델 구조는 그대로)
def to_std(weight: np.ndarray, bias: np.ndarray, mu: np.ndarray, sd: np.ndarray):
    """원래 넥 값용 상수 → 표준화 넥 값용 상수 (출력은 같음)"""
    return weight * sd[:, None], bias + mu @ weight


def to_original(w: np.ndarray, b: np.ndarray, mu: np.ndarray, sd: np.ndarray):
    """표준화 넥 값용 상수 → 원래 넥 값용 상수 (val 채점, 저장, 나중에 ONNX에 넣을 값)"""
    return w / sd[:, None], b - (mu / sd) @ w


# ── FC·최적화기 만들기 ────────────────────────────────
def make_fc(weight: np.ndarray, bias: np.ndarray) -> paddle.nn.Linear:
    """FC 층을 만들고 상수를 넣음. Paddle Linear의 가중치 모양도 [입력 120, 출력 97]이라 그대로 넣음"""
    fc = paddle.nn.Linear(120, 97)
    fc.weight.set_value(weight)
    fc.bias.set_value(bias)
    return fc


def make_optimizer(fc, lr: float):
    """속도 = β × 지난 속도 + 기울기, w = w − 학습률 × 속도 (33 4절 식과 같음). L2 없음 (39 4절).
    새로 만들면 모멘텀 속도가 0에서 시작 → 되돌릴 때 이 함수를 다시 부름 (39 5-2절)"""
    return paddle.optimizer.Momentum(learning_rate=lr, momentum=MOMENTUM, parameters=fc.parameters())


# ── 배치 꺼내기 ───────────────────────────────────────
def batches(lines: list[dict]):
    """끝없이 (에폭 번호, 96줄)을 내놓음. 에폭마다 새로 섞고, 남는 76줄은 건너뜀 (39 7-1절)"""
    rng = np.random.default_rng(SEED)
    epoch = 0
    while True:
        order = rng.permutation(len(lines))          # 0 ~ 41739를 섞은 순서
        for b in range(len(lines) // BATCH):         # 41740 // 96 = 434배치
            yield epoch, [lines[i] for i in order[b * BATCH:(b + 1) * BATCH]]
        epoch += 1


# ── 판정·출력 ─────────────────────────────────────────
def broken_guards(result: dict) -> list[str]:
    """조건이 깨진 항목 이름들. 비어 있으면 조건을 지킨 것"""
    return [name for name in GUARDS if result[name][0] < BEFORE[name][0]]


def report(it: int, epoch: int, loss: float, lr: float, result: dict, mark: str) -> None:
    """val 결과 한 줄. 감시 글자는 학습 전보다 몇 개 더 틀렸는지 (−면 덜 틀림)"""
    zo = result["품번 0"], result["품번 O"]
    worse = {ch: BEFORE[ch][0] - result[ch][0] for ch in WATCH}
    print(f"[{it:>5}] 에폭 {epoch} 학습률 {lr:.2e} 손실 {loss:.4f} | 0/O 평균 {zero_o_mean(result):.2%} "
          f"(0 {zo[0][0]}/{zo[0][1]}, O {zo[1][0]}/{zo[1][1]}) | 더 틀림 {worse} | "
          f"-I011O의 O {result['-I011O의 O'][0]}/18, -0S52O의 O {result['-0S52O의 O'][0]}/9 | {mark}",
          flush=True)


def report_train_kinds(feats, lines, w, b, when: str) -> None:
    """train을 실제 품번 줄 / 합성 줄로 나눠 숫자 영(0)·알파벳 오(O) 맞힌 수 출력 (42 지름길 가설 확인).
    줄마다 칸 하나로 보고, 둘 다 "품번"으로 채점해 score()의 품번 0·O 집계를 그대로 씀. feats는 원래 넥 값"""
    for kind in ("품번", "합성"):
        sub = [{**ln, "칸": i, "열": "품번"} for i, ln in enumerate(lines) if ln["열"] == kind]
        r = score(feats, sub, w, b)
        (z_ok, z_all), (o_ok, o_all) = r["품번 0"], r["품번 O"]
        print(f"  {when} train {kind} 줄 {len(sub)}: 숫자 영(0) {z_ok}/{z_all} ({z_ok / z_all:.1%}), "
              f"알파벳 오(O) {o_ok}/{o_all} ({o_ok / o_all:.1%})", flush=True)


# ── 학습 ──────────────────────────────────────────────
def main():
    start = time.perf_counter()
    _, weight, bias = load_onnx()
    train_feats, train_lines = load("train")
    val_feats, val_lines = load("val")
    # 감시 대상이 나빠진 줄만 늘림 (39 7절). 같은 줄 사전을 여러 번 넣으면 섞을 때 그만큼 자주 뽑힘
    ino_10 = [ln for ln in train_lines if ln["열"] == "I/NO" and ln["정답"] == "10"]
    synth = [ln for ln in train_lines if ln["열"] == "합성"]
    batch_lines = train_lines + ino_10 * EXTRA_INO_10 + synth * EXTRA_SYNTH

    mu, sd = train_feats.mean(axis=0), train_feats.std(axis=0)   # 넥 값 120칸 각각의 평균·표준편차 (train 기준)
    std_feats = (train_feats - mu) / sd                         # 학습에는 표준화 값만 씀
    fc = make_fc(*to_std(weight, bias, mu, sd))
    lr = LR
    optimizer = make_optimizer(fc, lr)

    def evaluate() -> dict:
        """지금 상수를 원래 넥 값용으로 되돌려 val 채점"""
        return score(val_feats, val_lines, *to_original(fc.weight.numpy(), fc.bias.numpy(), mu, sd))

    print(f"I/NO \"10\" 줄 {len(ino_10)}개 × {EXTRA_INO_10}번 더, 합성 줄 {len(synth)}개 × {EXTRA_SYNTH}번 더 "
          f"→ 학습 줄 {len(batch_lines)}, "
          f"1에폭 {len(batch_lines) // BATCH} 이터레이션")
    print(f"{'본 학습' if FULL else '짧은 탐색'}: 학습률 {LR:g}, β {MOMENTUM}, 배치 {BATCH}, "
          f"{f'안 오름 {HALVE_AFTER}번마다 절반, {K}번이면 멈춤' if FULL else f'{ITERS} 이터레이션'} (넥 값 표준화)")
    result = evaluate()
    report(0, 0, float("nan"), lr, result, "학습 전")             # 31.98%가 나와야 함
    report_train_kinds(train_feats, train_lines, *to_original(fc.weight.numpy(), fc.bias.numpy(), mu, sd), "학습 전")

    # 최고 기록: 학습 전 상태로 시작 (조건을 당연히 지킴). 상수는 표준화 넥 값용으로 들고 있다가 저장할 때 되돌림
    best = {"it": 0, "mean": zero_o_mean(result), "result": result,
            "w": fc.weight.numpy().copy(), "b": fc.bias.numpy().copy()}
    no_gain = 0                                      # "안 오름" 연속 횟수
    recent = []                                      # 최근 100 이터레이션의 손실 (출력용)
    for it, (epoch, batch) in enumerate(batches(batch_lines), 1):
        feats = [std_feats[ln["시작"]:ln["시작"] + ln["띠"]] for ln in batch]
        losses = ctc_losses(fc, feats, [ln["정답"] for ln in batch])
        loss = losses.mean()                         # 배치 평균 (76줄 결정의 근거)
        assert np.isfinite(float(loss)), f"이터레이션 {it}: 손실이 무한대·NaN"

        loss.backward()           # 기울기 계산 → fc.weight.grad, fc.bias.grad에 들어감
        optimizer.step()          # 속도 갱신 + 상수 고침
        optimizer.clear_grad()    # 기울기 비움 (안 비우면 다음 배치 기울기에 더해짐)
        recent.append(float(loss))
        if it % EVAL_EVERY:
            continue

        # ── val 측정: 기록 경신인가, "안 오름"인가 (36 3절) ──
        result = evaluate()
        broken = broken_guards(result)
        mean = zero_o_mean(result)
        if not broken and mean > best["mean"]:
            best = {"it": it, "mean": mean, "result": result,
                    "w": fc.weight.numpy().copy(), "b": fc.bias.numpy().copy()}
            no_gain = 0
            mark = "★ 최고 기록"
            if FULL:
                OUT.parent.mkdir(parents=True, exist_ok=True)
                w0, b0 = to_original(best["w"], best["b"], mu, sd)
                np.savez(OUT, weight=w0, bias=b0, it=it, lr=lr, zero_o_mean=mean)
        else:
            no_gain += 1
            mark = f"안 오름 {no_gain}" + (f" (조건 깨짐: {', '.join(broken)})" if broken else "")
        report(it, epoch, sum(recent) / len(recent), lr, result, mark)
        recent = []

        if not FULL:
            if it == ITERS:
                break
            continue
        if no_gain == K:
            print(f"  안 오름 {K}번 → 멈춤", flush=True)
            break
        if no_gain % HALVE_AFTER == 0 and no_gain > 0:          # 4번째, 8번째
            lr /= 2
            fc.weight.set_value(best["w"])                       # 최고 기록으로 되돌림 (39 5-2절)
            fc.bias.set_value(best["b"])
            optimizer = make_optimizer(fc, lr)                   # 모멘텀 속도 0
            print(f"  안 오름 {no_gain}번 → 학습률 {lr:.2e}, 이터레이션 {best['it']} 상수로 되돌림", flush=True)

    # ── 최종 = 최고 기록 (36 1절) ──
    w0, b0 = to_original(best["w"], best["b"], mu, sd)
    r = best["result"]
    print(f"최고 기록: 이터레이션 {best['it']}, 0/O 평균 {best['mean']:.2%} "
          f"(0 {r['품번 0'][0]}/{r['품번 0'][1]}, O {r['품번 O'][0]}/{r['품번 O'][1]}), "
          f"-I011O의 O {r['-I011O의 O'][0]}/18" + (f" → 저장 {OUT}" if FULL and best["it"] else ""))
    report_train_kinds(train_feats, train_lines, w0, b0, "최고 기록")
    session = load_onnx()[0]                                     # 지름길 검사 (44)
    report_shape(load_shape_val(session), load_glyphs(session), w0, b0, "최고 기록")
    print(f"끝: {time.perf_counter() - start:.0f}초")


if __name__ == "__main__":
    main()
