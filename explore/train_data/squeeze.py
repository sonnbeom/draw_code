"""학습 데이터: 줄의 글자 폭과 글자 간격을 바꾸기 (docs/학습/30 4절, Claude 작성).

  - 줄의 절반만 바꿈. 바꿀 줄마다 폭과 간격을 하나씩 뽑고, 그 줄의 글자에는 모두 같은 값을 씀
  - 줄을 늘리지 않고 있는 줄의 모양만 바꾸므로 정답과 0 : O 비율은 그대로
build_real_lines, build_synth_lines가 부름 (직접 실행하지 않음)
"""

import random
from dataclasses import replace

from bom.dictionary.glyphs import Glyph, match_glyphs
from bom.pdf_lines.extract_lines import Line

RATE = 0.5              # 모양을 바꿀 줄의 비율 (30 4-3절)
WIDTH = (0.90, 1.00)    # 글자 폭 배율 (30 4-2절)
GAP = (0.0, 0.215)      # 글자 사이 간격 / 글자 높이 (30 4-2절)
SAMPLE_GAP = 0.215      # 샘플 줄의 원래 간격


def chosen(name: str) -> random.Random | None:
    """이 줄을 바꿀지 정한다. 바꾸면 값을 뽑을 난수, 아니면 None
    그림 이름으로 정하므로, 다시 실행해도 같은 줄이 같은 값으로 바뀜"""
    rng = random.Random(f"squeeze-{name}")
    return rng if rng.random() < RATE else None


def split_chars(strokes: list[Line], want: str, glyphs: list[Glyph], height: float) -> list[list[Line]] | None:
    """실제 줄의 선분을 글자마다 나눈다. 남은 선이 있거나 정답과 다르면 None (0/O는 모양이 비슷해 같은 글자로 봄)"""
    ys = [y for s in strokes for y in (s.y1, s.y2)]
    top, bottom = min(ys), max(ys)
    goal = want.upper().replace(" ", "").replace("O", "0")
    # 줄의 가운데 높이 후보: 쉼표처럼 줄 아래로 나온 글자가 있으면 위끝 기준, 위로 나오면 아래끝 기준이 맞음
    for y_center in ((top + bottom) / 2, top + height / 2, bottom - height / 2):
        match = match_glyphs(strokes, glyphs, y_center, height)
        if not match.leftover and "".join(c for c, _, _ in match.chars).replace("O", "0") == goal:
            return match.used
    return None


def squeeze(chars: list[list[Line]], height: float, rng: random.Random) -> list[Line]:
    """글자마다 나눈 선분 → 폭과 간격을 바꾼 선분. 세로는 그대로"""
    width, closer = rng.uniform(*WIDTH), (SAMPLE_GAP - rng.uniform(*GAP)) * height
    result, right, old_right = [], None, None    # 앞 글자 오른쪽 끝 (바꾼 뒤, 바꾸기 전)
    for own in chars:
        xs = [x for s in own for x in (s.x1, s.x2)]
        left = min(xs)
        if right is None:
            new_left = left
        else:
            gap = left - old_right               # 단어 사이는 원래 넓으므로 같은 양만 줄어 여전히 넓음
            new_left = right + max(min(gap, 0.0), gap - closer)    # 0보다 좁아지지 않게
        result += [replace(s, x1=new_left + (s.x1 - left) * width, x2=new_left + (s.x2 - left) * width) for s in own]
        right, old_right = new_left + (max(xs) - left) * width, max(xs)
    return result
