"""제출 전 점검: 검사 여덟 개를 한 줄씩 PASS/FAIL 로 보이고, 마지막 줄에 'FAIL n개'를 낸다.

[입력]  이 파일이 있는 폴더의 README.md, AI_LOG.md, data/clean.csv, results/ 와 *.py
        (선택) 명령줄 인자 하나: 같은 내용을 저장할 파일 경로
[출력]  화면 출력과, 경로를 주면 그 파일
[하면 안 되는 일]
        - 파일을 고치거나 지우지 않는다. (경로를 준 결과 파일만 쓴다)
        - 파이썬 파일을 실행하지 않는다. 문법만 ast.parse 로 본다.
[실패 시 동작]
        - 검사 하나가 실패해도 나머지를 계속 하고, 마지막에 실패 개수를 센다.
        - 실패가 있으면 종료 코드 1, 없으면 0.

사용:  python check.py check_final.txt
"""

from __future__ import annotations

import ast
import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", "raw"}

# 빈칸 표시로 보는 글자
BLANK_PATTERNS = ["____", "TODO", "FIXME", "○○", "□", "[ ]", "<여기", "(여기에", "XXX", "작성 예정", "나중에 적"]


def project_files(suffixes: tuple[str, ...]) -> list[Path]:
    found = []
    for path in ROOT.rglob("*"):
        if path.is_file() and path.suffix in suffixes and not (set(path.relative_to(ROOT).parts) & SKIP_DIRS):
            found.append(path)
    return sorted(found)


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8-sig", errors="replace")


def blanks_in(text: str) -> list[str]:
    return [p for p in BLANK_PATTERNS if p in text]


def check_readme() -> tuple[bool, str]:
    path = ROOT / "README.md"
    if not path.exists():
        return False, "README.md 가 없다"
    text = read_text(path)
    has_sentence = any("넣으면" in line and "분류" in line for line in text.splitlines())
    blanks = blanks_in(text)
    if not has_sentence:
        return False, "'넣으면'이 들어간 문제 문장이 없다"
    if blanks:
        return False, f"빈칸 표시가 남아 있다: {blanks}"
    return True, "문제 문장이 있고 빈칸 표시가 없다"


def check_data() -> tuple[bool, str]:
    path = ROOT / "data" / "clean.csv"
    if not path.exists():
        return False, "data/clean.csv 가 없다"
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = sum(1 for _ in csv.reader(f)) - 1
    return rows >= 100, f"data/clean.csv {rows}줄 (100줄 이상이어야 한다)"


def check_syntax() -> tuple[bool, str]:
    files = project_files((".py",))
    bad = []
    for path in files:
        try:
            ast.parse(read_text(path))
        except SyntaxError as exc:
            bad.append(f"{path.name} {exc.lineno}줄")
    return (not bad), (f"{len(files)}개 파일 문법 이상 없음" if not bad else "문법 오류: " + ", ".join(bad))


def check_evidence() -> tuple[bool, str]:
    log = ROOT / "results" / "train_log.txt"
    sources = [ROOT / "train.py", ROOT / "clean.py", ROOT / "data" / "clean.csv"]
    if not log.exists():
        return False, "results/train_log.txt 가 없다"
    missing = [p.name for p in sources if not p.exists()]
    if missing:
        return False, f"없는 파일: {missing}"
    older = [p.name for p in sources if log.stat().st_mtime <= p.stat().st_mtime]
    if older:
        return False, f"train_log.txt 보다 나중에 바뀐 파일: {older}. clean.py, train.py 를 다시 실행한다"
    return True, "train_log.txt 가 train.py, clean.py, data/clean.csv 보다 나중에 만들어졌다"


def check_wrong() -> tuple[bool, str]:
    path = ROOT / "results" / "wrong_examples.csv"
    return path.exists(), "results/wrong_examples.csv " + ("있음" if path.exists() else "없음")


def check_secret() -> tuple[bool, str]:
    pattern = re.compile(r"""api[_-]?key\s*[=:]\s*["'][^"'\s]+["']""", re.IGNORECASE)
    hits = []
    for path in project_files((".py", ".md", ".txt", ".toml", ".csv", ".env")):
        for no, line in enumerate(read_text(path).splitlines(), 1):
            if pattern.search(line):
                hits.append(f"{path.name}:{no}")
    return (not hits), ("비밀키 줄 없음" if not hits else "비밀키처럼 보이는 줄: " + ", ".join(hits))


def check_personal() -> tuple[bool, str]:
    path = ROOT / "data" / "clean.csv"
    if not path.exists():
        return False, "data/clean.csv 가 없다"
    bad_words = ["이름", "성명", "학번", "연락처", "전화", "휴대폰", "주소", "이메일", "email", "phone", "name"]
    phone = re.compile(r"01[016789][-\s]?\d{3,4}[-\s]?\d{4}")
    email = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        bad_cols = [h for h in header if any(w in h.lower() for w in bad_words)]
        bad_vals = 0
        for row in reader:
            if any(phone.search(v) or email.search(v) for v in row):
                bad_vals += 1
    if bad_cols or bad_vals:
        return False, f"개인정보 의심 열 {bad_cols}, 휴대폰·이메일 형태 값이 있는 줄 {bad_vals}"
    return True, "열 이름에 개인정보 단어가 없고, 휴대폰·이메일 형태의 값이 없다"


def check_ai_log() -> tuple[bool, str]:
    path = ROOT / "AI_LOG.md"
    if not path.exists():
        return False, "AI_LOG.md 가 없다"
    blanks = blanks_in(read_text(path))
    return (not blanks), ("빈칸 표시 없음" if not blanks else f"빈칸 표시가 남아 있다: {blanks}")


CHECKS = [
    ("README", check_readme),
    ("데이터", check_data),
    ("코드 문법", check_syntax),
    ("실행 증거", check_evidence),
    ("틀린 사례", check_wrong),
    ("비밀키", check_secret),
    ("개인정보", check_personal),
    ("AI 기록", check_ai_log),
]


def main(argv: list[str]) -> int:
    out: list[str] = []
    fails = 0
    for no, (name, fn) in enumerate(CHECKS, 1):
        try:
            ok, detail = fn()
        except Exception as exc:  # 검사 하나가 죽어도 나머지를 계속한다
            ok, detail = False, f"검사 중 오류: {exc}"
        fails += 0 if ok else 1
        out.append(f"{no}. {name}: {'PASS' if ok else 'FAIL'} - {detail}")
    out.append(f"FAIL {fails}개")
    text = "\n".join(out)
    print(text)
    if len(argv) > 1:
        Path(argv[1]).write_text(text + "\n", encoding="utf-8")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main(sys.argv))
