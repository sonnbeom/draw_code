"""0 / O 를 선분 모양으로 판정해 OCR 글자를 고친다 (TODO ①, Claude 작성).

왜: 0과 O는 그림이 거의 같아 OCR이 서로 바꿔 읽는다 (0601~0820 품번 O→0 36, 0→O 17).
    선분에서는 둘 다 팔각형(선분 8개)이지만 세로 변 길이가 다르다 (글자 높이 기준 O ≈ 0.69, 0 ≈ 0.54).
    이 판정은 샘플 0001~0820에서 100% 맞았다 (scratchpad zero_o.py).
  ① 조각 선분을 글자 덩어리로 나눔 (split_by_gap)
  ② 덩어리마다 팔각형인지 보고, 세로 변 길이로 0 / O 판정
  ③ OCR 글자 속 0/O 자리 수 == 팔각형 수 → 왼쪽부터 짝지어 교체
     다르면 어느 자리가 어느 팔각형인지 모르므로 그대로 둔다 (부르는 쪽에서 검수 표시)
  ④ ③에서 개수가 다르면 한 번 더: 틈으로 못 자른 넓은 덩어리를 글자 사전 읽기(match_glyphs)로 나눠 다시 판정
     (테스트 도면 88500 I/NO 열은 글자 사이 간격이 0이라 틈으로 못 자름. 사전 읽기는 틈을 안 보고 모양을 대 봄)
     사전은 자르기에만 쓰고 0/O는 언제나 팔각형 판정 (사전은 0/O를 못 가림: 88500 머리글 O를 '0'으로 붙임)
     처음부터 사전을 안 쓰는 이유: 가로로 좁게 그린 도면(88300·88400)에서는 사전 읽기가 실패, 틈 자르기는 됨
"""

from functools import cache

from bom.dictionary.glyphs import Glyph, load_glyph_dict, match_glyphs, split_by_gap
from bom.pdf_lines.extract_lines import Line
from bom.pdf_lines.geometry import length

OCT_WIDTH = (0.80, 1.0)    # 팔각형 폭 / 글자 높이 (샘플 ≈ 0.92, 테스트 도면 88300 0.83 → 하한 0.80)
OCT_HEIGHT = (0.9, 1.1)    # 팔각형 높이 / 글자 높이
SIDE_RANGE = (0.45, 0.8)   # 세로 변 길이 / 글자 높이 (이 밖이면 0/O가 아닌 모양)
SIDE_DIFF = 0.03           # 왼쪽·오른쪽 세로 변 길이 차이 허용
O_SIDE_CUT = 0.62          # 세로 변이 이보다 길면 O, 아니면 0 (O ≈ 0.69, 0 ≈ 0.54 사이)
VERTICAL_TOL = 0.02        # 세로 선분으로 볼 x 차이 / 글자 높이
EDGE_TOL = 0.05            # 덩어리 왼쪽·오른쪽 끝에 붙은 선분으로 볼 거리 / 글자 높이
WIDE_GROUP = 1.1           # 덩어리 폭 / 글자 높이 > 이 값이면 글자 둘 이상이 붙은 것 (글자 하나 ≈ 0.85~0.93, 붙은 두 자리 1.31)


@cache
def _glyphs() -> tuple[Glyph, ...]:
    """글자 사전은 처음 필요할 때 한 번만 읽는다 (개수가 다른 조각에만 쓰므로)"""
    return tuple(load_glyph_dict())


def _side_verticals(group: list[Line], height: float) -> tuple[float, float]:
    """덩어리의 왼쪽·오른쪽 끝에 있는 세로 선분 길이 (글자 높이 기준, 없으면 0)"""
    left = min(min(s.x1, s.x2) for s in group)
    right = max(max(s.x1, s.x2) for s in group)

    def side(x: float) -> float:
        verticals = [s for s in group
                     if abs(s.x1 - s.x2) < VERTICAL_TOL * height and abs(s.x1 - x) < EDGE_TOL * height]
        return max((length(s) for s in verticals), default=0) / height

    return side(left), side(right)


def _shape_of(group: list[Line], height: float) -> str | None:
    """덩어리 하나 → "O" / "0" / None (팔각형이 아님)"""
    if len(group) != 8:
        return None
    xs = [v for s in group for v in (s.x1, s.x2)]
    ys = [v for s in group for v in (s.y1, s.y2)]
    width = (max(xs) - min(xs)) / height
    tall = (max(ys) - min(ys)) / height
    if not (OCT_WIDTH[0] <= width <= OCT_WIDTH[1] and OCT_HEIGHT[0] <= tall <= OCT_HEIGHT[1]):
        return None
    left, right = _side_verticals(group, height)
    if not (SIDE_RANGE[0] <= left <= SIDE_RANGE[1] and abs(left - right) < SIDE_DIFF):
        return None
    return "O" if left > O_SIDE_CUT else "0"


def _split_by_dict(group: list[Line], height: float) -> list[list[Line]]:
    """붙은 덩어리 → 글자 사전 읽기가 글자마다 나눈 선 묶음 (읽은 글자 이름은 안 씀)"""
    ys = [v for s in group for v in (s.y1, s.y2)]
    result = match_glyphs(group, list(_glyphs()), (min(ys) + max(ys)) / 2, height)
    return result.used


def zero_o_shapes(strokes: list[Line], height: float, use_dict: bool = False) -> str:
    """조각 선분 → 왼쪽부터 팔각형 판정 결과 문자열 (예: "0O0")
    use_dict: 팔각형이 아닌 넓은 덩어리를 사전 읽기로 나눠 다시 판정"""
    groups = sorted(split_by_gap(strokes), key=lambda g: min(min(s.x1, s.x2) for s in g))
    shapes = ""
    for g in groups:
        shape = _shape_of(g, height)
        if shape is not None:
            shapes += shape
        elif use_dict and _width(g) / height > WIDE_GROUP:
            shapes += "".join(s for used in _split_by_dict(g, height) if (s := _shape_of(used, height)) is not None)
    return shapes


def _width(group: list[Line]) -> float:
    xs = [v for s in group for v in (s.x1, s.x2)]
    return max(xs) - min(xs)


def fix_zero_o(text: str, strokes: list[Line], height: float) -> tuple[str, int, int]:
    """OCR 글자의 0/O를 선분 판정으로 고친다 → (글자, OCR 0/O 개수, 팔각형 개수)
    개수가 다르면 사전 읽기로 한 번 더 판정, 그래도 다르면 글자를 그대로 돌려준다"""
    slots = [i for i, c in enumerate(text) if c in "0O"]
    shapes = zero_o_shapes(strokes, height)
    if len(slots) != len(shapes):
        shapes = zero_o_shapes(strokes, height, use_dict=True)
    if len(slots) != len(shapes):
        return text, len(slots), len(shapes)
    chars = list(text)
    for i, shape in zip(slots, shapes):
        chars[i] = shape
    return "".join(chars), len(slots), len(shapes)
