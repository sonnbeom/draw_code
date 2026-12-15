"""5단계 줄 모드: 떨어진 '-'는 선분으로 찾아 넣고, 나머지 조각만 OCR로 읽는다 (docs/설계/19_OCR_전략.md).

왜: OCR이 양옆이 띄어진 '-'를 놓친다 (NUT(M8) - TYPE A → 'NUT(M8)  TYPE A').
    선분에는 '-'가 그대로 있다 (샘플 0601~0820 품명 2761칸, 떨어진 '-' 개수 = 정답 ' - ' 개수 전부 일치)
  ① 떨어진 '-' 찾기: 글자 덩어리(split_by_gap) 중 가로 획 하나 + 길이 DASH_LEN 안 + 양옆 간격 > SPACE_GAP (줄 끝은 떨어진 것)
  ② 그 자리에서 줄을 조각으로 자르고, '-' 양옆 띄어쓰기도 간격으로 정함 (" - " / 줄 끝이면 " -" 등)
  ③ 조각만 OCR로 읽고 순서대로 붙임
붙은 '-'(ASSY-RH, 간격 0.2)는 자르지 않음: OCR이 잘 읽음
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from bom.read_text.cell_image import TEXT_PX, THICKNESS, render_strokes
from bom.pdf_lines.extract_lines import Line
from bom.pdf_lines.geometry import is_horizontal, length
from bom.dictionary.glyphs import DASH_LEN, split_by_gap
from bom.read_text.ocr import Ocr
from bom.read_text.zero_o import fix_zero_o

SPACE_GAP = 0.4   # 글자 덩어리 사이 간격이 글자 높이 × 이 값보다 크면 띄어쓰기 (글자 사이 0.2, 띄어쓰기 1.0~1.2, 머리글 0.69)


def _x_span(group: list[Line]) -> tuple[float, float]:
    return min(min(s.x1, s.x2) for s in group), max(max(s.x1, s.x2) for s in group)


DASH_Y = (0.3, 0.7)   # '-' 높이 위치 (줄 위 0 ~ 아래 1). '-'는 0.5, '_'는 0.9 (샘플 0601~0700 2338개 + 테스트 6개, 트러블슈팅 15)


def _y_range(strokes: list[Line]) -> tuple[float, float]:
    if not strokes:
        return 0.0, 0.0
    return min(min(s.y1, s.y2) for s in strokes), max(max(s.y1, s.y2) for s in strokes)


def _is_dash(group: list[Line], height: float, line_y: tuple[float, float]) -> bool:
    """가로 획 하나, 길이가 '-' 범위 (샘플·테스트 모두 1.0~1.1), 줄 높이 가운데 ('_'는 아래라 빠짐)
    line_y = 줄 전체 획의 (위, 아래) y. 줄에 '-'만 있으면 높이가 0 → 가운데로 봄"""
    if not (len(group) == 1 and is_horizontal(group[0])
            and DASH_LEN[0] <= length(group[0]) / height <= DASH_LEN[1]):
        return False
    lo, hi = line_y
    if hi - lo == 0:
        return True
    pos = (group[0].y1 - lo) / (hi - lo)
    return DASH_Y[0] <= pos <= DASH_Y[1]


def split_at_loose_dashes(strokes: list[Line], height: float, all_dashes: bool = False) -> list[list[Line] | str]:
    """한 줄의 선분 → [조각, 글자, 조각, …]. 조각 = OCR로 읽을 선분들, 글자 = 우리가 넣을 '-' (띄어쓰기 포함)
    떨어진 '-'가 없으면 [선분 전체] 그대로
    all_dashes=True: 붙은 '-'(32211-TMC00)에서도 자름. OCR이 붙은 '-'를 놓쳤을 때 다시 읽기용 (트러블슈팅 15)"""
    groups = sorted(split_by_gap(strokes), key=lambda g: _x_span(g)[0])
    spans = [_x_span(g) for g in groups]
    line_y = _y_range(strokes)
    # gaps[i] = i번째 덩어리 왼쪽 간격 (줄 맨 앞은 None)
    gaps = [None] + [(spans[i][0] - spans[i - 1][1]) / height for i in range(1, len(groups))]
    gaps.append(None)   # 마지막 덩어리 오른쪽 = 줄 끝

    result: list[list[Line] | str] = []
    piece: list[Line] = []
    for i, group in enumerate(groups):
        left, right = gaps[i], gaps[i + 1]
        space_left = left is not None and left > SPACE_GAP      # 줄 맨 앞이면 띄어쓰기 안 넣음 (줄 잇기에서 정함)
        space_right = right is not None and right > SPACE_GAP
        loose = (left is None or left > SPACE_GAP) and (right is None or right > SPACE_GAP)
        if not (_is_dash(group, height, line_y) and (loose or all_dashes)):
            piece += group
            continue
        if piece:
            result.append(piece)
            piece = []
        result.append((" " if space_left else "") + "-" + (" " if space_right else ""))
    if piece:
        result.append(piece)
    return result


@dataclass
class LineRead:
    """한 줄 읽기 결과. Java의 record LineRead(String text, int ocrZeroO, ...)와 같음"""
    text: str
    ocr_zero_o: int      # OCR 글자 속 0/O 개수 (조각 합계)
    shape_zero_o: int    # 선분에서 찾은 팔각형 개수 (조각 합계)
    needs_review: bool   # 조각 중 하나라도 두 개수가 달랐음 → 0/O를 못 고침
    retried: bool = False   # '-' 개수가 달라 붙은 '-'에서 잘라 다시 읽었음 (③)
    dash_unresolved: bool = False   # 다시 읽어도 '-' 개수가 선분과 다름 (③ 뒤)
    dash_ocr_more: bool = False     # 처음 읽기에서 OCR '-'가 선분보다 많음 = 선분 세기가 붙은 '-'를 못 찾음 (88500)


def count_dashes(strokes: list[Line], height: float) -> int:
    """선분으로 센 '-' 개수 (붙은 것·떨어진 것 모두). 샘플 정답 '-' 개수와 100% 일치 (트러블슈팅 15)"""
    line_y = _y_range(strokes)
    return sum(_is_dash(g, height, line_y) for g in split_by_gap(strokes))


def _read_parts(parts: list[list[Line] | str], height: float, ocr: Ocr, style: tuple[int, int]) -> LineRead:
    """[조각, '-', 조각, …] → 조각은 OCR 후 0/O를 선분으로 고치고, '-'는 그대로 붙임"""
    text, ocr_count, shape_count, needs_review = "", 0, 0, False
    for part in parts:
        if isinstance(part, str):          # 우리가 넣는 '-' (띄어쓰기 포함)
            text += part
            continue
        raw = ocr.read_line(render_strokes(part, height, *style))[0].strip()
        fixed, n_ocr, n_shape = fix_zero_o(raw, part, height)
        text += fixed
        ocr_count += n_ocr
        shape_count += n_shape
        needs_review = needs_review or n_ocr != n_shape   # 조각 단위로 판정 (합계로는 못 앎)
    return LineRead(text, ocr_count, shape_count, needs_review)


def read_line_text(strokes: list[Line], height: float, ocr: Ocr, style: tuple[int, int] = (TEXT_PX, THICKNESS)) -> LineRead:
    """한 줄의 선분 → 글자. 조각은 OCR 후 0/O를 선분으로 고치고, 떨어진 '-'는 선분에서.
    '-'는 선분이 최종 판정: OCR이 붙은 '-'를 놓치면 '-'에서 잘라 다시 읽음 (검수 표시 없음)"""
    # ① 지금대로 읽기: 떨어진 '-'만 선분에서 넣고, 나머지는 OCR
    result = _read_parts(split_at_loose_dashes(strokes, height), height, ocr, style)

    # ② '-' 개수 비교: 선분 개수가 정답 (샘플 100%)
    n_dash = count_dashes(strokes, height)
    if result.text.count("-") != n_dash:
        ocr_more = result.text.count("-") > n_dash
        # ③ OCR이 붙은 '-'를 놓침 → 붙은 '-'에서도 잘라 다시 읽음 (샘플 0601~0820: 21496줄 중 2줄)
        result = _read_parts(split_at_loose_dashes(strokes, height, all_dashes=True), height, ocr, style)
        result.retried = True
        # 다시 읽어도 '-' 개수가 선분과 다르면 OCR이 '-'를 끝내 못 읽은 것 (신뢰도 점수를 더 낮춤)
        result.dash_unresolved = result.text.count("-") != n_dash
        result.dash_ocr_more = ocr_more
    return result


# 신뢰도 점수용 OCR 세 설정 (글자 높이 px, 선 굵기 px). 첫 번째가 지금 출력에 쓰는 설정
# 샘플 0601~0820 품명 2761칸에서 셋 다 100% (docs/OCR/41). 같은 모델이라 실수가 겹칠 수 있음
STYLES = [(TEXT_PX, THICKNESS), (32, 4), (48, 3)]
_POOL = ThreadPoolExecutor(len(STYLES))   # onnxruntime은 실행 중 GIL을 놓아서 스레드로 동시에 돌아감


def read_line_votes(strokes: list[Line], height: float, ocr: Ocr) -> list[LineRead]:
    """같은 줄을 STYLES 세 설정으로 동시에 읽음. [0]이 지금 출력과 같은 결과"""
    return list(_POOL.map(lambda style: read_line_text(strokes, height, ocr, style), STYLES))
