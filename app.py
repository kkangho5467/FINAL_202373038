"""따릉이 대여 예측 앱 (Streamlit).

[입력]  화면에서 고른 요일·대여소 유형과 적은 거치대수·기온·강수량·풍속
[출력]  그날 대여가 '많음'인지 '적음'인지와 '많음'일 확률
[하면 안 되는 일]
        - raw/ 의 원본을 읽지 않는다(배포한 앱에는 원본이 없다). results/model.joblib 만 읽는다.
        - 있을 수 없는 값으로는 예측하지 않는다.
[실패 시 동작]
        - 모델 파일이 없으면 안내 문구를 보이고 멈춘다.
        - 훈련 데이터에서 배운 범위 밖의 값은 경고를 보이고, 답을 믿기 어렵다고 알린다.

실행:  streamlit run app.py
"""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).resolve().parent / "results" / "model.joblib"

# ===================== README 6절과 같은 내용 =====================
APP_TITLE = "따릉이 대여 예측"
APP_LIMITS = [
    "실제 서울 따릉이 기록이 아니라 규칙을 정해 만든 가상 데이터로 배운 모델이라, 실제 대여 수요를 예측하지 못한다.",
    "'많음'과 '적음' 두 가지로만 답하며 대여 건수는 알려 주지 않는다. 테스트에서 다섯 번에 한 번 남짓 틀렸으므로 참고용으로만 쓴다.",
    "배운 범위(거치대수 8~29, 기온 -5.2~36.4도, 강수량 0~50.3mm, 풍속 0.1~11.5m/s) 밖의 값을 넣으면 답을 믿을 수 없다.",
    "대여소의 위치, 공휴일, 행사 같은 조건은 모델이 보지 않는다.",
]
# ================================================================

DAYS = ["월", "화", "수", "목", "금", "토", "일"]
# 있을 수 없는 값의 기준 (이 범위 밖이면 예측하지 않는다)
IMPOSSIBLE = {
    "거치대수": (1, 200),
    "기온": (-50.0, 50.0),
    "강수량": (0.0, 500.0),
    "풍속": (0.0, 60.0),
}
UNIT = {"거치대수": "개", "기온": "도", "강수량": "mm", "풍속": "m/s"}

st.set_page_config(page_title=APP_TITLE, page_icon="🚲")
st.title(APP_TITLE)
st.write("대여소의 하루 조건을 넣으면 그날 대여가 '많음'인지 '적음'인지 알려 준다.")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


if not MODEL_PATH.exists():
    st.error("모델 파일(results/model.joblib)이 없다. 먼저 python train.py 를 실행한다.")
    st.stop()

bundle = load_model()
model = bundle["model"]
ranges = bundle["ranges"]
kinds = bundle["categories"]["대여소유형"]

st.subheader("입력")
col1, col2 = st.columns(2)
day = col1.selectbox("요일", DAYS)
kind = col2.selectbox("대여소 유형", kinds)
racks = col1.number_input("거치대 수 (개)", value=17, step=1)
temp = col2.number_input("기온 (도)", value=20.0, step=0.5)
rain = col1.number_input("강수량 (mm)", value=0.0, step=0.5)
wind = col2.number_input("풍속 (m/s)", value=2.5, step=0.5)

values = {"거치대수": racks, "기온": temp, "강수량": rain, "풍속": wind}

# 1) 있을 수 없는 값은 예측하지 않는다
impossible = [
    f"{name} {val:g}{UNIT[name]}" for name, val in values.items()
    if not IMPOSSIBLE[name][0] <= val <= IMPOSSIBLE[name][1]
]
if impossible:
    st.error("있을 수 없는 값이라 예측하지 않는다: " + ", ".join(impossible)
             + ". 거치대수는 1개 이상, 강수량과 풍속은 0 이상, 기온은 -50\\~50도 안에서 넣는다.")
    st.stop()

# 2) 배운 범위 밖의 값은 경고한다
outside = []
for name, val in values.items():
    lo, hi = ranges[name]
    if not lo <= val <= hi:
        outside.append(f"{name} {val:g}{UNIT[name]} (배운 범위 {lo:g}~{hi:g})")

row = pd.DataFrame([{"요일": day, "대여소유형": kind, **values}])[bundle["features"]]
prob = float(model.predict_proba(row)[0, 1])
label = "많음" if prob >= 0.5 else "적음"

st.subheader("예측")
st.metric("예측한 대여 수준", label)
st.write(f"'많음'일 확률 {prob:.1%}")
if outside:
    st.warning(("훈련 데이터에서 배운 범위 밖의 값이 있어 이 답을 믿기 어렵다: " + "; ".join(outside)).replace("~", "\\~"))

st.caption(f"모델: {bundle['model_name']} · 테스트 정확도 {bundle['test_accuracy']:.3f} (가상 데이터 기준)")
with st.expander("이 화면의 한계"):
    for line in APP_LIMITS:
        st.write("- " + line.replace("~", "\\~"))  # ~ 가 취소선이 되지 않게
