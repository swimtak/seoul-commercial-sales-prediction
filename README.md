# 서울시 상권 빅데이터 기반 매출 수준 예측 모형 (2022~2024)

<p>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/Pandas-Data%20Preprocessing-150458?style=flat&logo=pandas&logoColor=white" alt="Pandas" />
  <img src="https://img.shields.io/badge/Scikit--Learn-RandomForest%20%7C%20GBM%20%7C%20LR-F7931E?style=flat&logo=scikit-learn&logoColor=white" alt="Scikit-Learn" />
  <img src="https://img.shields.io/badge/Matplotlib%20%26%20Seaborn-Visualization-11557C?style=flat" alt="Matplotlib & Seaborn" />
</p>

> 📓 **[전체 분석 코드 및 실행 결과 보기 (Jupyter Notebook)](https://github.com/swimtak/seoul-commercial-sales-prediction/blob/main/seoul_commercial_sales_prediction.ipynb)**  

서울시 상권분석서비스(길단위 유동인구 + 추정매출) 공공데이터를 분기·자치구 단위로 통합하여, **"유동인구가 많으면 정말 매출이 높을까?"**라는 가설을 검증하고 상권 매출 등급(`Low` / `Medium` / `High`)을 예측하는 머신러닝 분류 모델을 구축한 프로젝트입니다.

---

### 배경 및 문제 인식 
* **유동인구 중심 입지 평가의 한계**: 창업 및 상권 분석 실무에서는 흔히 총 유동인구 규모를 핵심 지표로 삼지만, 실제 서울시 2022~2024년 데이터 확인 결과 당월 매출액은 평균 168억 원·중위수 44억 원(최대 1조 3,991억 원)으로 극심한 우측 치우침을 보이는 반면, 총 유동인구는 평균 9,393만 명·중위수 9,651만 명으로 안정적인 분포를 보입니다.
* **유동인구와 매출의 낮은 선형 상관**: 모든 세부 유동인구 변수(시간대·연령대·요일별)와 당월 매출액의 피어슨 상관계수가 $|r| \le 0.11$ 수준으로 매우 낮아, 단순 유동인구의 양(Quantity)만으로는 매출 수준을 설명할 수 없음을 확인했습니다.

<img width="1389" height="490" alt="image" src="https://github.com/user-attachments/assets/800a3b52-dbcd-474d-8ade-4fb70630fa13" />


### 분석 목표
* 서울시 길단위 유동인구 데이터와 추정매출 데이터를 `기준_년분기_코드` + `자치구_코드` 기준으로 통합(18,444행)하여, 비선형 관계를 학습할 수 있는 **매출 등급(Low / Medium / High) 예측 분류 모델**을 구축합니다.
* 단순 예측 정확도 확보를 넘어, **어떤 업종과 어떤 소비층(연령대)이 상권의 매출 등급을 가르는 핵심 요인인지** 규명해 창업·상권 투자 의사결정 인사이트를 도출하는 것을 목표로 했습니다.

### 분석 방법 및 수행 과정
1. **공공데이터 통합**: 서울시 열린데이터광장의 2022년 1분기~2024년 4분기(3개년) 유동인구·추정매출 데이터를 Inner Join하여 18,444행 통합 데이터셋 구축.
2. **EDA 및 타겟 설계**:
   * 매출액의 극심한 왜도를 고려해 회귀 대신 3등분(Quantile) 기반 **매출 수준 3등급 분류(`Low` / `Medium` / `High`)** 문제로 재정의.
   * 자치구별(강남구 513억 > 송파구 311억 > 동작구 264억) 및 업종별(한식음식점 > 일반의원 > 일반의류) 큰 매출 편차를 확인해 핵심 범주형 피처로 선정.
3. **전처리 파이프라인 구축**:
   * `ColumnTransformer` + `Pipeline` 구조로 수치형 변수(유동인구 22개) 표준화(`StandardScaler`)와 범주형 변수(`자치구_코드_명`, `서비스_업종_코드_명`) 원-핫 인코딩(`OneHotEncoder`)을 일괄 처리.
4. **분류 모델 비교 및 해석**:
   * `RandomForestClassifier`, `GradientBoostingClassifier(GBM)`, `LogisticRegression` 3개 모델의 Accuracy·F1-Score·Confusion Matrix를 비교하고, 최종 선정 모델의 Gini Importance로 상위 20개 핵심 변수를 분석.

### 핵심 결과 및 비즈니스 시사점 

#### 1) 분류 모델 성능 비교
| 모델 | Accuracy | 특징 |
| :--- | :---: | :--- |
| **Random Forest (최종 선정)** | **91.98%** | 업종·지역·인구 간 복잡한 비선형 상호작용을 가장 우수하게 학습 (F1 0.88~0.95) |
| Logistic Regression | 78.67% | 선형 결정 경계 한계로 비선형 상권 특성 포착에 제약 |
| GBM (`max_depth=3`) | 78.40% | 얕은 트리 깊이 설정으로 고차원 원-핫 업종 변수 조합 학습에 한계 |

<img width="1050" height="705" alt="image" src="https://github.com/user-attachments/assets/cf91821c-ce0b-453e-a0a7-e630b7101301" />


#### 2) 심층 인사이트: 규모 vs 변별력
* **업종(Sector)의 지배적 영향력**: 상위 20개 중요 변수 중 17개가 `서비스_업종_코드_명`으로, 유동인구 규모보다 **어떤 업종이 입점해 있는가**가 매출 등급을 가르는 최우선 요인으로 나타났습니다.
* **매출 규모 1위(한식음식점) vs 등급 변별력 1위(호프·간이주점)**: 평균 매출 규모는 한식음식점이 가장 크지만, Random Forest 변수 중요도 1위는 `호프-간이주점`(0.0190)이었습니다. 이는 한식·의원 같은 대형 업종은 전반적인 **매출 안정성(Scale)**을, 주점·편의점 등은 상권 활성도에 따른 **성공/실패 변별력(Discrimination)**을 대표함을 시사합니다.
* **유동인구의 질(Quality)**: `총_유동인구_수`보다 핵심 소비층인 **40대(0.0159) · 30대(0.0154) 유동인구**의 중요도가 훨씬 높아, 입지 평가 시 단순 통행량이 아닌 3040 타겟 인구 밀집도를 핵심 지표로 삼아야 합니다.

### 한계점 및 향후 과제
* **집계 단위 세분화**: 현재 자치구 단위 데이터를 사용했으나, 향후 행정동·골목상권 단위 데이터로 확장해 동일 구 내 세부 입지 격차를 반영할 수 있습니다.
* **시계열 검증 고도화**: 분기별 패널 데이터 특성을 고려해 향후 2022~2023년 학습 → 2024년 테스트(Time-based Split) 및 직전 분기 매출(Lag) 피처를 추가해 미래 예측 일반화 성능을 고도화할 계획입니다.

---

### 데이터 정보
* **출처**: 서울특별시 열린데이터광장 — 서울시 상권분석서비스(길단위인구-자치구, 추정매출-자치구)
* **기간 및 규모**: 2022년 1분기 ~ 2024년 4분기 (총 18,444행 통합 데이터셋)
