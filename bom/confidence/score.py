"""칸 신뢰도 점수 (docs/OCR/41). 정답 없이 아는 신호로 0~100 정수 점수를 낸다.

칸 점수 = min(합의 점수, 걸린 신호들의 상한)
- 합의 점수: 같은 칸을 OCR 세 설정(STYLES)으로 읽어 비교. [0]이 기준(지금 출력)
    셋 다 같음 / 기준과 하나가 같음 100 · 기준만 다르고 나머지 둘이 같음 70 · 셋 다 다름 30
- 상한: 신호가 걸리면 그 점수를 넘지 못함 (226장 측정 + 사람 판단, 2026-12-15)
규칙 위반(빨강, review_img.find_errors)은 점수와 따로 "확인 필요"로 표시한다.
"""
from dataclasses import dataclass, field

CHECK = 90    # 이 점수 이하면 확인 필요 (노랑). 클라이언트에게는 "신뢰도 90점 이하"로 보임

# 신호 → 상한
CAPS = {
    "'-'를 다시 읽어 맞춤": 99,          # OCR이 붙은 '-'를 놓쳐 '-'에서 잘라 다시 읽었고, 개수가 선분과 같아짐
    "OCR이 선분보다 '-'를 많이 읽음": 99,  # 선분 세기가 글자에 붙은 '-'를 못 찾음 (88500 '18-1', '-1': 3칸 모두 정답)
    "다시 읽어도 '-' 개수가 다름": 50,     # OCR이 끝내 '-'를 못 읽음
    "여러 줄을 이어 읽음": 97,            # 줄을 이을 때 띄어쓰기가 틀릴 수 있음 (88500 'USB' / '2)')
}


def agree_score(texts: list[str]) -> tuple[int, str | None]:
    """세 설정의 칸 글자 → (합의 점수, 걸린 이유)"""
    if len(texts) < 3:
        return 100, None
    base, a, b = texts[0], texts[1], texts[2]
    if base == a or base == b:
        return 100, None
    if a == b:
        return 70, "기준 설정만 다르게 읽음"
    return 30, "세 설정이 모두 다르게 읽음"


def signal_reasons(sig: dict) -> list[str]:
    """칸 신호(demo_common.cell_signals) → 걸린 상한 이유들"""
    reasons = []
    if sig.get("dash_ocr_more"):
        reasons.append("OCR이 선분보다 '-'를 많이 읽음")
    elif sig.get("dash_unresolved"):
        reasons.append("다시 읽어도 '-' 개수가 다름")
    elif sig.get("retried"):
        reasons.append("'-'를 다시 읽어 맞춤")
    if sig.get("multi_line"):
        reasons.append("여러 줄을 이어 읽음")
    return reasons


@dataclass
class CellScore:
    """칸 하나의 점수. Java의 record CellScore(String drawing, String where, ...)와 같음"""
    drawing: str
    where: str                                         # 위치 설명 (예: 하위 I/NO 23 품번)
    value: str                                         # 읽은 값
    score: int = 100                                   # 0~100 정수
    reasons: list[str] = field(default_factory=list)   # 점수를 깎은 이유 (내부용)
    is_error: bool = False                             # 규칙 위반 (review_img.find_errors) → 확인 필요 (빨강)

    @property
    def low(self) -> bool:
        return self.score <= CHECK


def score_of(sig: dict) -> tuple[int, list[str]]:
    """칸 신호 → (점수, 이유들). 신호가 없는 칸(sig = {})은 100"""
    score, why = agree_score(sig.get("texts", []))
    reasons = [why] if why else []
    for r in signal_reasons(sig):
        score = min(score, CAPS[r])
        reasons.append(r)
    return score, reasons
