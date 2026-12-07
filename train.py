"""정제한 데이터로 기준선과 모델 두 개를 비교하고, 앱에 넣을 모델을 저장한다.

[입력]  data/clean.csv (clean.py 가 만든다)
[출력]  results/train_log.txt   이 코드가 화면에 낸 내용 전부
        results/wrong_examples.csv   테스트에서 틀린 사례
        results/model.joblib    앱이 읽는 모델과 배운 범위
[하면 안 되는 일]
        - 훈련·테스트를 나누기 전에 전처리(결측 채우기, 크기 맞추기)를 하지 않는다.
        - 테스트 데이터로 모델을 고르지 않는다. 고르는 기준은 훈련 데이터의 교차검증이다.
[실패 시 동작]
        - data/clean.csv 가 없으면 안내 문구를 내고 종료 코드 1로 끝난다.
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "clean.csv"
RESULTS = ROOT / "results"

SEED = 42
NUMERIC = ["거치대수", "기온", "강수량", "풍속"]
CATEGORY = ["요일", "대여소유형"]
FEATURES = CATEGORY + NUMERIC
LABEL = "대여수준"
POSITIVE = "많음"

lines: list[str] = []


def say(text: str = "") -> None:
    print(text)
    lines.append(text)


def make_preprocess() -> ColumnTransformer:
    """전처리. 파이프라인 안에 넣어 훈련 데이터로만 배우게 한다."""
    numeric = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    category = OneHotEncoder(handle_unknown="ignore")
    return ColumnTransformer([("num", numeric, NUMERIC), ("cat", category, CATEGORY)])


def main() -> int:
    if not DATA.exists():
        print("data/clean.csv 가 없다. 먼저 python clean.py 를 실행한다.")
        return 1

    df = pd.read_csv(DATA, encoding="utf-8-sig")
    x = df[FEATURES]
    y = (df[LABEL] == POSITIVE).astype(int)       # 많음 = 1, 적음 = 0

    # 나누기 먼저. 전처리는 그 뒤에 훈련 데이터로만 배운다.
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, stratify=y, random_state=SEED
    )
    say("=== 1. 데이터 ===")
    say(f"data/clean.csv {len(df)}줄. 쓰는 열: {FEATURES}, 정답: {LABEL}('{POSITIVE}'=1)")
    say(f"훈련 {len(x_train)}줄, 테스트 {len(x_test)}줄 (random_state={SEED}, 정답 비율을 맞춰 나눔)")
    say(f"훈련 데이터의 '{POSITIVE}' 비율 {y_train.mean():.3f}, 테스트 {y_test.mean():.3f}")
    say()

    candidates = {
        "기준선(적음으로만 답함)": DummyClassifier(strategy="most_frequent"),
        "로지스틱 회귀": LogisticRegression(max_iter=1000, random_state=SEED),
        "신경망(은닉층 32-16)": MLPClassifier(
            hidden_layer_sizes=(32, 16), max_iter=2000, random_state=SEED
        ),
    }

    say("=== 2. 모델 비교 (정확도) ===")
    rows = []
    fitted = {}
    for name, estimator in candidates.items():
        pipe = make_pipeline(make_preprocess(), estimator)
        cv = cross_val_score(pipe, x_train, y_train, cv=5, scoring="accuracy")
        pipe.fit(x_train, y_train)
        train_acc = accuracy_score(y_train, pipe.predict(x_train))
        test_acc = accuracy_score(y_test, pipe.predict(x_test))
        rows.append((name, train_acc, cv.mean(), test_acc))
        fitted[name] = pipe
    say(f"{'모델':<24}{'훈련':>8}{'교차검증(훈련 5겹)':>20}{'테스트':>8}{'훈련-테스트':>12}")
    for name, tr, cvm, te in rows:
        say(f"{name:<24}{tr:>10.3f}{cvm:>14.3f}{te:>14.3f}{tr - te:>10.3f}")
    say()

    # 앱에 넣을 모델: 기준선을 뺀 모델 중 훈련 데이터 교차검증 정확도가 가장 높은 것
    real = [r for r in rows if not r[0].startswith("기준선")]
    chosen_name = max(real, key=lambda r: r[2])[0]
    chosen = fitted[chosen_name]
    pred = chosen.predict(x_test)
    prob = chosen.predict_proba(x_test)[:, 1]
    say("=== 3. 앱에 넣을 모델 ===")
    say(f"고른 모델: {chosen_name}")
    say("고른 기준: 훈련 데이터 5겹 교차검증 정확도가 가장 높은 모델(테스트 데이터는 고르는 데 쓰지 않음)")
    say("교차검증 정확도: " + ", ".join(f"{r[0]} {r[2]:.3f}" for r in real))
    say(f"테스트 정확도 {accuracy_score(y_test, pred):.3f}")
    say()

    cm = confusion_matrix(y_test, pred, labels=[0, 1])
    say("=== 4. 혼동행렬 (테스트, 행=정답, 열=예측) ===")
    say(f"{'':<12}{'예측 적음':>10}{'예측 많음':>10}")
    say(f"{'정답 적음':<12}{cm[0, 0]:>10}{cm[0, 1]:>10}")
    say(f"{'정답 많음':<12}{cm[1, 0]:>10}{cm[1, 1]:>10}")
    say(f"'많음'을 '적음'으로 잘못 답한 것 {cm[1, 0]}건, '적음'을 '많음'으로 잘못 답한 것 {cm[0, 1]}건")
    say()

    is_wrong = pred != y_test.to_numpy()
    wrong = x_test[is_wrong].copy()
    wrong["정답"] = np.where(y_test.to_numpy()[is_wrong] == 1, "많음", "적음")
    wrong["예측"] = np.where(pred[is_wrong] == 1, "많음", "적음")
    wrong["많음일 확률"] = prob[is_wrong].round(3)
    wrong = wrong.join(df[["날짜", "대여소번호"]])
    RESULTS.mkdir(exist_ok=True)
    wrong.to_csv(RESULTS / "wrong_examples.csv", index=True, index_label="clean.csv의 줄 번호", encoding="utf-8-sig")
    say(f"틀린 사례 {len(wrong)}건 -> results/wrong_examples.csv")
    say()

    # 대여소 유형마다 정확도가 비슷한지(편향 점검)
    say("=== 대여소 유형별 테스트 정확도 (편향 점검) ===")
    say(f"{'유형':<8}{'테스트 줄 수':>12}{'정확도':>8}{'정답이 많음인 비율':>18}")
    for kind in sorted(x_test["대여소유형"].unique()):
        mask = (x_test["대여소유형"] == kind).to_numpy()
        acc = accuracy_score(y_test.to_numpy()[mask], pred[mask])
        say(f"{kind:<8}{int(mask.sum()):>12}{acc:>10.3f}{y_test.to_numpy()[mask].mean():>14.3f}")
    say()

    # 앱이 "배운 범위 밖" 경고에 쓸 범위: 훈련 데이터의 최솟값·최댓값
    ranges = {c: (float(x_train[c].min()), float(x_train[c].max())) for c in NUMERIC}
    joblib.dump(
        {"model": chosen, "model_name": chosen_name, "features": FEATURES, "ranges": ranges,
         "categories": {c: sorted(x_train[c].unique().tolist()) for c in CATEGORY},
         "test_accuracy": float(accuracy_score(y_test, pred))},
        RESULTS / "model.joblib",
    )
    say("=== 5. 저장 ===")
    say("results/model.joblib (앱이 읽는 모델). 훈련 데이터에서 배운 범위: "
        + ", ".join(f"{c} {lo:g}~{hi:g}" for c, (lo, hi) in ranges.items()))

    (RESULTS / "train_log.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
