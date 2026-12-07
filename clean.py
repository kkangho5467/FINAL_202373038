"""원본 따릉이 데이터를 읽어 결함을 고치고 data/clean.csv로 저장한다.

[입력]  raw/따릉이_B.csv (받은 원본. 이 코드는 원본을 고치지 않는다)
[출력]  data/clean.csv, results/clean_log.txt (고친 내용과 줄 수)
[하면 안 되는 일]
        - 원본 파일을 덮어쓰지 않는다.
        - 정답(대여수준)을 고치지 않는다. 의심스러운 행은 기록만 한다.
        - 결측을 여기서 채우지 않는다. 채우기는 train.py 의 파이프라인이 훈련 데이터로만 한다.
[실패 시 동작]
        - 원본이 없으면 안내 문구를 내고 종료 코드 1로 끝난다.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw" / "따릉이_B.csv"
OUT = ROOT / "data" / "clean.csv"
LOG = ROOT / "results" / "clean_log.txt"

DAY_MAP = {
    "월": "월", "월요일": "월", "Mon": "월",
    "화": "화", "화요일": "화", "Tue": "화",
    "수": "수", "수요일": "수", "Wed": "수",
    "목": "목", "목요일": "목", "Thu": "목",
    "금": "금", "금요일": "금", "Fri": "금",
    "토": "토", "토요일": "토", "Sat": "토",
    "일": "일", "일요일": "일", "Sun": "일",
}
SENTINEL_TEMP = -99.0   # 기온 열에서 "값 없음"을 뜻하는 표시로 보이는 값

lines: list[str] = []


def say(text: str = "") -> None:
    print(text)
    lines.append(text)


def main() -> int:
    if not RAW.exists():
        print(f"원본이 없다: {RAW}\nraw/ 폴더에 따릉이_B.csv 를 넣고 다시 실행한다.")
        return 1

    # 모두 글자로 읽는다. 숫자로 바로 읽으면 '28.0도' 같은 값에서 열 전체가 글자가 되어 버린다.
    df = pd.read_csv(RAW, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    say(f"원본: {len(df)}줄, 열 {list(df.columns)}")
    say()

    # 1. 요일 표기 통일 ------------------------------------------------------
    kinds_before = df["요일"].nunique()
    unknown = sorted(set(df["요일"]) - set(DAY_MAP))
    if unknown:
        say(f"경고: 처리하지 못한 요일 표기 {unknown}")
    changed = int((df["요일"] != df["요일"].map(DAY_MAP)).sum())
    df["요일"] = df["요일"].map(DAY_MAP)
    say(f"[1] 요일: 표기 {kinds_before}종 -> {df['요일'].nunique()}종, {changed}줄을 한 글자(월~일)로 통일")

    # 2. 기온의 '도' 제거 ----------------------------------------------------
    has_unit = df["기온"].str.endswith("도")
    df["기온"] = pd.to_numeric(df["기온"].str.replace("도", "", regex=False), errors="coerce")
    say(f"[2] 기온: 숫자 뒤에 '도'가 붙은 {int(has_unit.sum())}줄에서 '도'를 떼고 숫자로 바꿈")

    # 3. 기온 -99 -> 결측 ----------------------------------------------------
    sentinel = df["기온"] == SENTINEL_TEMP
    df.loc[sentinel, "기온"] = np.nan
    say(f"[3] 기온: {int(sentinel.sum())}줄이 -99(값 없음 표시)라서 결측(NaN)으로 바꿈. 채우기는 train.py 에서 훈련 데이터로만 함")

    # 숫자 열 변환
    for col in ["거치대수", "강수량", "풍속", "대여건수"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["대여소번호"] = df["대여소번호"].astype(int)

    # 4. 거치대수 음수 -> 절댓값 ----------------------------------------------
    negative = df["거치대수"] < 0
    stations = sorted(int(s) for s in df.loc[negative, "대여소번호"].unique())
    df.loc[negative, "거치대수"] = df.loc[negative, "거치대수"].abs()
    say(f"[4] 거치대수: 음수 {int(negative.sum())}줄(대여소 {stations})을 절댓값으로 고침. 같은 대여소의 다른 날 값이 양수였음")

    # 5. 강수량 결측 (처리는 train.py) -----------------------------------------
    say(f"[5] 강수량: 결측 {int(df['강수량'].isna().sum())}줄(중복 삭제 전 기준). 여기서는 채우지 않음(train.py 파이프라인에서 훈련 데이터 중앙값으로 채움)")

    # 6. 완전 중복 행 -------------------------------------------------------
    full_dup = df.duplicated(keep="first")
    n_full = int(full_dup.sum())
    df = df[~full_dup]
    say(f"[6] 완전 중복: 모든 열이 같은 {n_full}줄을 삭제(첫 줄만 남김)")

    # 7. 같은 날짜·대여소인데 값이 다른 행 -------------------------------------
    conflict = df.duplicated(["날짜", "대여소번호"], keep="first")
    n_conflict = int(conflict.sum())
    df = df[~conflict]
    say(f"[7] 같은 날짜·대여소 충돌: 하루에 한 대여소 기록이 하나여야 하는데 값이 다른 행이 {n_conflict}줄 더 있어 첫 줄만 남김. 어느 쪽이 맞는지 알 수 없음")

    # 라벨이 의심스러운 행 (기록만 하고 고치지 않는다) ---------------------------
    suspect = df[((df["대여수준"] == "많음") & (df["대여건수"] <= 5)) | ((df["대여수준"] == "적음") & (df["대여건수"] >= 60))]
    say(f"[8] 대여수준: 대여건수와 어긋나 보이는 행 {len(suspect)}줄(많음인데 5건 이하 / 적음인데 60건 이상). 정답을 임의로 고치지 않고 그대로 둠")
    for _, r in suspect.iterrows():
        say(f"      {r['날짜']} 대여소 {r['대여소번호']} 대여건수 {int(r['대여건수'])} -> {r['대여수준']}")

    # 9·10. 개인정보 열과 정답 누출 열 삭제 ----------------------------------------
    df = df.drop(columns=["담당자연락처"])
    say("[9] 담당자연락처: 휴대폰 번호 형태의 개인정보라서 열 삭제")
    df = df.drop(columns=["대여건수"])
    say("[10] 대여건수: 그날의 대여 결과라서 정답(대여수준)을 거의 그대로 알려 주는 누출 열이므로 삭제")

    df = df.reset_index(drop=True)
    OUT.parent.mkdir(exist_ok=True)
    df.to_csv(OUT, index=False, encoding="utf-8-sig")
    say()
    say(f"저장: data/clean.csv ({len(df)}줄, 열 {list(df.columns)})")
    say(f"남은 결측: 기온 {int(df['기온'].isna().sum())}줄, 강수량 {int(df['강수량'].isna().sum())}줄")
    say(f"대여수준 분포: {df['대여수준'].value_counts().to_dict()}")

    LOG.parent.mkdir(exist_ok=True)
    LOG.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
