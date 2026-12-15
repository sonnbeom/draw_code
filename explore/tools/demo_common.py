"""시연 공통: 파이프라인 실행 → 비교용 BOM, 정답지 읽기, 칸 단위 비교.

demo_pdf (도면 하나 출력 + 정답 표시)와 demo_compare (여러 도면 정답률 표)가 같이 쓴다.

정답지
  - 테스트: C:\\draw_code_test_data\\truth\\{번호}.json (Claude가 그림을 읽어 만든 초안, git 밖)
            리비전은 explore/checks/check_revisions.py EXPECTED (그림으로 확인한 값)
  - 샘플:   C:\\sample_data\\ground_truth_1000.json

비교하는 칸 (도면 하나에서)
  - 상위 품번 · 상위 Rev           : 상위마다 1칸 (삭제 = "품번 [삭제]", 교체 = "새 품번 (교체 전 옛 품번)")
  - I/NO · 품번 · 품명 · 삭제 · Rev : 표 행마다 1칸
  - 수량                            : 표 행 × 상위 수
  - 칸 값 = 취소 안 된 줄 (취소 후 새로 쓴 칸은 새 값). 줄 전체가 취소면 그려진 값
  - 행 완전 일치 = 그 행의 모든 칸이 맞음
  - 정확 = 글자 그대로 같음, 공백 무시 = 띄어쓰기만 다른 것은 맞음으로 셈
"""
import json
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

from bom.cells.parent_cells import find_parent_areas, strokes_by_parent_cell
from bom.cells.split_cells import split_cells
from bom.dictionary.glyphs import split_text_lines, strokes_by_cell, text_height
from bom.find_table.select_bom import select_bom
from bom.find_table.table_candidates import find_table_candidates
from bom.links.connect import link_parents
from bom.pdf_lines.extract_lines import extract_lines
from bom.read_text.cell_image import line_images
from bom.read_text.dash_split import read_line_text, read_line_votes
from bom.strikes.revisions import find_revisions, rev_text
from bom.strikes.rules import STRUCK, _is_long_strike, mark_cells
from explore.checks.check_revisions import EXPECTED as TEST_REV
from explore.measure_ocr.compare_readers import join_lines

TEST_DIR = Path(r"C:\draw_code_test_data\draw")
TEST_TRUTH = Path(r"C:\draw_code_test_data\truth")
SAMPLE_DIR = Path(r"C:\sample_data")
SAMPLE_TRUTH = SAMPLE_DIR / "ground_truth_1000.json"
INO_COL, PART_NO_COL, NAME_COL = 0, 1, 2
ITEMS = ["상위 품번", "상위 리비전", "I/NO", "품번", "품명", "수량", "삭제 여부", "리비전"]
ROW_FIELDS = [("I/NO", "no"), ("품번", "part_no"), ("품명", "name"), ("삭제 여부", "deleted"), ("리비전", "rev")]


# ── 화면 출력 도우미 ───────────────────────────────────────────────────

def width(text: str) -> int:
    """터미널 표시 폭: 한글 같은 넓은 글자는 2칸"""
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)


def pad(text: str, w: int) -> str:
    return text + " " * (w - width(text))


def pct(a: int, b: int) -> str:
    return f"{100 * a / b:.1f}%" if b else "-"


def print_table(rows: list[list[str]], indent: str = "  ") -> None:
    widths = [max(width(r[i]) for r in rows) for i in range(len(rows[0]))]
    for k, r in enumerate(rows):
        print(indent + "  ".join(pad(t, w) for t, w in zip(r, widths)).rstrip())
        if k == 0:
            print(indent + "  ".join("-" * w for w in widths))


def find_pdf(arg: str) -> Path:
    """도면 번호("22000")면 테스트 폴더, "case_0702"면 샘플 폴더, 있는 파일 경로면 그대로"""
    if Path(arg).is_file():
        return Path(arg)
    if arg.startswith("case_"):
        return SAMPLE_DIR / f"{arg.removesuffix('.pdf')}.pdf"
    found = sorted(TEST_DIR.glob(f"{arg}*.pdf"))
    return found[0] if found else Path(arg)


def label(pdf: Path) -> str:
    """화면에 쓸 도면 이름: 테스트는 앞 5자리, 샘플은 case_0702"""
    return pdf.stem if pdf.stem.startswith("case_") else pdf.name[:5]


# ── 파이프라인 ─────────────────────────────────────────────────────────

@dataclass
class Run:
    """파이프라인 한 번 돌린 결과 (출력·비교가 같이 씀)"""
    lines: list
    grid: object
    links: list             # 수량 열 왼쪽 → 오른쪽 = 상위 순서
    areas: dict             # 상위 박스 세로변 → 상위 영역
    revs: dict              # (상위 세로변 또는 None, 행) → 리비전 표시들
    cells: dict             # (행, 열) → (전체 글자, 취소 안 된 줄 글자, 상태들)
    parents: list           # 상위마다 (지금 품번, 품명, 취소된 옛 품번들)
    zero_o_review: set = field(default_factory=set)    # 0/O 판정을 못 한 칸 (행, 열) (LineRead.needs_review, 신뢰도 점수용)
    marks: list = field(default_factory=list)          # mark_cells 결과 (I/NO·수량 사전 읽기, 신뢰도 점수용)
    signals: dict = field(default_factory=dict)        # (행, 열) → 칸 신호 (cell_signals, 신뢰도 점수용)
    parent_signals: list = field(default_factory=list) # 상위마다 품번 칸 신호
    parent_inos: list = field(default_factory=list)    # 상위마다 I/NO (박스가 1열이면 "")

    @property
    def n_rows(self) -> int:
        return len(self.grid.row_ys) - 1      # 머리글 행 포함


def read_bom_cells(grid, lines, height, marks, ocr):
    """표 칸마다 (전체 글자, 취소 안 된 줄 글자, 상태들) + 0/O 판정 못 한 칸. 취소된 줄은 '남은 글자'에서 뺌"""
    by_cell = defaultdict(list)
    for m in marks:
        by_cell[(m.row, m.col)].append(m)
    strikes = [s for m in marks for s in m.strikes]
    images = defaultdict(list)
    for im in line_images(grid, lines, height, strikes):
        images[(im.row, im.col)].append(im)

    cells, zero_o_review, signals = {}, set(), {}
    for (row, col), ims in images.items():
        votes = [read_line_votes(im.strokes, height, ocr) for im in ims]   # 줄마다 세 설정
        reads = [v[0] for v in votes]                                      # 출력은 첫 설정 (지금과 같음)
        texts = [r.text.strip() for r in reads]
        signals[(row, col)] = cell_signals(votes, len(ims) if col == NAME_COL else 1)   # 여러 줄 상한은 품명만 (줄 이음 띄어쓰기)
        if any(r.needs_review for r in reads):
            zero_o_review.add((row, col))
        ms = sorted(by_cell.get((row, col), []), key=lambda m: m.line)
        statuses = {m.status for m in ms}
        if any(m.status == STRUCK for m in ms) and len(ms) == len(texts):
            alive = [t for t, m in zip(texts, ms) if m.status != STRUCK]    # 줄 수가 같을 때만 줄별로 뺌
        elif any(m.status == STRUCK for m in ms):
            alive = []                                                       # 줄 수가 달라 어느 줄인지 모름 → 취소로 봄
        else:
            alive = texts
        cells[(row, col)] = (join_lines(texts), join_lines(alive), statuses)
    return cells, zero_o_review, signals


def cell_signals(votes: list[list], n_lines: int) -> dict:
    """칸 하나의 신호 (정답 없이 앎). votes = 줄마다 세 설정 LineRead
    agree: 세 설정이 낸 칸 글자 중 서로 다른 것의 수 (1 = 모두 같음)
    texts: 설정별 칸 글자 ([0]이 출력). 합의 점수용"""
    by_style = [join_lines([v[i].text.strip() for v in votes]) for i in range(len(votes[0]))] if votes else [""]
    return {"agree": len(set(by_style)),
            "texts": by_style,
            "retried": any(v[0].retried for v in votes),
            "dash_unresolved": any(v[0].dash_unresolved for v in votes),
            "dash_ocr_more": any(v[0].dash_ocr_more for v in votes),
            "zero_o": any(v[0].needs_review for v in votes),
            "multi_line": n_lines > 1}


def read_parent(area, row, lines, ocr) -> tuple[str, str, list[str], dict, str]:
    """상위 행 하나 → (지금 품번, 품명, 취소된 옛 품번들, 품번 칸 신호, I/NO)"""
    by_cell = strokes_by_parent_cell(area, lines)
    height = text_height(by_cell)
    n_cols = len(area.col_xs) - 1
    part_col = 1 if n_cols >= 2 else 0          # 상위 표(88500)는 I/NO | PART NO | PART NAME | NOTE, 박스는 1열 또는 번호 | 품번 2열
    name_col = 2 if n_cols >= 3 else None

    def read(col):
        alive, dead, votes = [], [], []
        for t in split_text_lines(by_cell.get((row, col), []), height):
            strike = [s for s in t if _is_long_strike(s, t)]
            v = read_line_votes([s for s in t if s not in strike], height, ocr)
            (dead if strike else alive).append(v[0].text.strip().upper())
            votes.append(v)
        return alive, dead, votes

    alive, dead, votes = read(part_col)
    name = " ".join(read(name_col)[0]) if name_col is not None else ""
    ino = " ".join(read(0)[0]) if part_col == 1 else ""
    # 0/O는 read_line_text가 선분으로 판정
    return " ".join(alive), name, dead, cell_signals(votes, 1), ino   # 상위 품번 두 줄 = 옛 품번 + 새 품번 (이어 읽는 게 아님)


def run_pipeline(pdf: Path, glyphs, ocr) -> Run | None:
    """PDF → 선 → BOM 표 → 칸 → 연결 → 취소·리비전 → OCR. BOM을 못 찾으면 None"""
    lines = extract_lines(str(pdf))
    match = select_bom(find_table_candidates(lines))
    if match is None:
        return None
    grid = split_cells(match, lines)
    height = text_height(strokes_by_cell(grid, lines))
    links = sorted((ln for ln in link_parents(match, grid) if ln.col is not None), key=lambda ln: ln.col)
    marks = mark_cells(grid, lines, glyphs, {INO_COL} | {ln.col for ln in links})
    areas = {a.box_side: a for a in find_parent_areas(match)}
    revs = defaultdict(list)
    for m in find_revisions(grid, list(areas.values()), lines, glyphs, height):
        revs[(m.box_side, m.row)].append(m)
    cells, zero_o_review, signals = read_bom_cells(grid, lines, height, marks, ocr)
    read = [read_parent(areas[ln.connector.box_side], ln.box_row, lines, ocr) for ln in links]
    parents = [r[:3] for r in read]
    return Run(lines, grid, links, areas, revs, cells, parents, zero_o_review, marks, signals, [r[3] for r in read],
               [r[4] for r in read])


# ── 비교용 BOM ─────────────────────────────────────────────────────────

@dataclass
class Bom:
    """비교용 BOM 한 장. 파이프라인 출력과 정답지를 같은 모양으로"""
    parents: list[dict]   # {"part_no", "rev"} 왼쪽 → 오른쪽
    rows: list[dict]      # {"no", "part_no", "name", "qty": [상위 순서], "deleted", "rev", "struck": {취소된 수량의 상위 번호}}


def parent_text(part_no: str | None, old: str | None, deleted: bool) -> str:
    if deleted:
        return f"{old} [삭제]"
    if old:
        return f"{part_no} (교체 전 {old})"
    return part_no or ""


def cell_value(run: Run, r: int, c: int) -> str:
    """취소 안 된 줄. 다 취소됐으면 그려진 값"""
    full, alive, _ = run.cells.get((r, c), ("", "", set()))
    return (alive or full).strip()


def to_bom(run: Run) -> Bom:
    parents = []
    for link, (no, _, dead) in zip(run.links, run.parents):
        area = run.areas[link.connector.box_side]
        parents.append({"part_no": parent_text(no, dead[0] if dead else None, bool(dead) and not no),
                        "rev": rev_text(run.revs.get((area.box_side, link.box_row), [])),
                        "box_row": link.box_row})
    rows = []
    for r in range(1, run.n_rows):
        _, pn_alive, pn_status = run.cells.get((r, PART_NO_COL), ("", "", set()))
        rows.append({"no": cell_value(run, r, INO_COL), "part_no": cell_value(run, r, PART_NO_COL).upper(),
                     "name": cell_value(run, r, NAME_COL),
                     "qty": [cell_value(run, r, ln.col) for ln in run.links],
                     "deleted": STRUCK in pn_status and not pn_alive.strip(),   # 품번이 취소되고 새 품번 없음
                     "rev": rev_text(run.revs.get((None, r), [])),
                     "struck": {j for j, ln in enumerate(run.links)
                                if STRUCK in run.cells.get((r, ln.col), ("", "", set()))[2]
                                and not run.cells[(r, ln.col)][1].strip()}})
    return Bom(parents, rows)


# ── 정답지 → 같은 모양 ──────────────────────────────────────────────────

@cache
def _sample_truth() -> dict:
    return {d["pdf_file"]: d for d in json.loads(SAMPLE_TRUTH.read_text(encoding="utf-8"))}


def truth_test(key: str) -> tuple[Bom, dict]:
    d = json.loads((TEST_TRUTH / f"{key}.json").read_text(encoding="utf-8"))
    rev = TEST_REV.get(key, {})
    parents, qty_keys = [], []
    for p in d["parents_order_left_to_right"]:
        parents.append({"part_no": parent_text(p["part_no"], p.get("old_part_no"), p["is_deleted"]), "rev": None})
        qty_keys.append([k for k in (p.get("index_no"), p.get("part_no"), p.get("old_part_no")) if k])
    parent_rev = {row: v for (kind, row), v in rev.items() if kind == "상위"}   # 상위 박스 행 → rev
    rows = []
    for i, r in enumerate(d["table_rows"]):
        q = r["quantities"]
        qty = [next((q[k] for k in keys if k in q), "") for keys in qty_keys]   # 88500은 상위 I/NO, 나머지는 품번이 키
        struck = {j for j, keys in enumerate(qty_keys) if set(keys) & set(r.get("struck_quantities", []))}
        rows.append({"no": r["no"], "part_no": r["part_no"], "name": r["part_name"], "qty": qty,
                     "deleted": r["is_deleted"], "rev": rev.get(("표", i + 1), ""), "struck": struck})
    return Bom(parents, rows), parent_rev


def truth_sample(name: str) -> Bom:
    d = _sample_truth()[name]
    parents = [{"part_no": p["part_no"], "rev": p.get("rev") or ""} for p in d["parents_order_left_to_right"]]
    rows = []
    for r in d["table_rows"]:
        rev = re.search(r"\(([\d,]+)\)", r["no"])                     # "13 (04) [DEL]" → 04
        rows.append({"no": re.sub(r"\[.*?\]|\(.*?\)", "", r["no"]).strip(), "part_no": r["part_no"],
                     "name": r["part_name"], "qty": [r["quantities"].get(p["part_no"], "") for p in parents],
                     "deleted": r["is_deleted"], "rev": rev.group(1) if rev else "",
                     "struck": set(range(len(parents))) if r["is_deleted"] else set()})
    return Bom(parents, rows)


def load_truth(pdf: Path) -> tuple[Bom, dict | None, str] | None:
    """(정답 BOM, 상위 rev(테스트만), 정답지 이름). 정답지가 없으면 None"""
    if pdf.name in _sample_truth():
        return truth_sample(pdf.name), None, SAMPLE_TRUTH.name
    key = pdf.name[:5]
    if pdf.parent == TEST_DIR and (TEST_TRUTH / f"{key}.json").exists():
        bom, parent_rev = truth_test(key)
        return bom, parent_rev, f"truth\\{key}.json"
    return None


# ── 비교 ───────────────────────────────────────────────────────────────

@dataclass
class Score:
    total: Counter = field(default_factory=Counter)     # 항목 → 칸 수
    exact: Counter = field(default_factory=Counter)     # 항목 → 정확히 맞은 칸
    loose: Counter = field(default_factory=Counter)     # 항목 → 공백 무시 맞은 칸
    rows: int = 0
    rows_ok: int = 0
    wrong: list = field(default_factory=list)           # (도면, 위치, 항목, 출력, 정답)

    def add(self, other: "Score") -> None:
        self.total += other.total
        self.exact += other.exact
        self.loose += other.loose
        self.rows += other.rows
        self.rows_ok += other.rows_ok
        self.wrong += other.wrong

    def cells(self) -> tuple[int, int, int]:
        """(칸 수, 정확히 맞은 칸, 공백 무시 맞은 칸)"""
        return sum(self.total.values()), sum(self.exact.values()), sum(self.loose.values())


def show(v) -> str:
    if isinstance(v, bool):
        return "삭제" if v else "정상"
    return v if v != "" else "(빈칸)"


def same_loose(g, w) -> bool:
    return g == w or (isinstance(g, str) and g.replace(" ", "") == w.replace(" ", ""))


def compare(name: str, got: Bom, want: Bom, parent_rev: dict | None) -> Score:
    s = Score()

    def check(item, where, g, w) -> bool:
        s.total[item] += 1
        same = g == w
        s.exact[item] += same
        s.loose[item] += same_loose(g, w)
        if not same:
            s.wrong.append((name, where, item, show(g), show(w)))
        return same

    for i in range(max(len(got.parents), len(want.parents))):
        g = got.parents[i] if i < len(got.parents) else {"part_no": "(없음)", "rev": "", "box_row": None}
        w = want.parents[i] if i < len(want.parents) else {"part_no": "(없음)", "rev": ""}
        check("상위 품번", f"상위 {i + 1}", g["part_no"], w["part_no"])
        w_rev = w["rev"] if parent_rev is None else parent_rev.get(g.get("box_row"), "")
        check("상위 리비전", f"상위 {i + 1}", g["rev"], w_rev)

    empty = {"no": "(없음)", "part_no": "", "name": "", "qty": [], "deleted": False, "rev": ""}
    for i in range(max(len(got.rows), len(want.rows))):
        g = got.rows[i] if i < len(got.rows) else empty
        w = want.rows[i] if i < len(want.rows) else empty
        ok = all([check(item, f"행 {i + 1}", g[k], w[k]) for item, k in ROW_FIELDS])
        for j in range(len(want.parents)):
            gq = g["qty"][j] if j < len(g["qty"]) else "(없음)"
            wq = w["qty"][j] if j < len(w["qty"]) else ""
            ok = check("수량", f"행 {i + 1} · 상위 {j + 1}", gq, wq) and ok
        s.rows += 1
        s.rows_ok += ok
    return s


def print_wrong(wrong: list, with_drawing: bool = True) -> None:
    if not wrong:
        print("  없음")
        return
    head = ["도면", "위치", "항목", "우리 출력", "정답"] if with_drawing else ["위치", "항목", "우리 출력", "정답"]
    rows = [list(w) if with_drawing else list(w[1:]) for w in wrong]
    print_table([head] + rows)
