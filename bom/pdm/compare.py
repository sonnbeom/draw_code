"""도면에서 읽은 값과 PDM 값 비교.

품명 띄어쓰기는 도면만으로 정할 수 없는 경우가 있다: 단어 한가운데서 줄이 넘어가면 ('USB' / '2)')
줄을 이을 때 공백을 넣을지 알 수 없다 (테스트 88500, 샘플에는 0건). 그래서 PDM 대조 단계에서
띄어쓰기를 뺀 글자가 같으면 '띄어쓰기만 다름'으로 따로 표시한다 (틀림으로 세지 않음).
"""
SAME, SPACE_ONLY, DIFFERENT = "일치", "띄어쓰기만 다름", "다름"


def compare_name(drawing: str, pdm: str) -> str:
    """품명 비교 → 일치 / 띄어쓰기만 다름 / 다름. 대소문자는 구분하지 않음 (도면 글자는 모두 대문자)"""
    a, b = drawing.strip().upper(), pdm.strip().upper()
    if a == b:
        return SAME
    if a.replace(" ", "") == b.replace(" ", ""):
        return SPACE_ONLY
    return DIFFERENT
