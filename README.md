# 닷컴버블과 반도체·AI 버블 비교

**Comparing the Dot-com Bubble and the Current Semiconductor/AI Bubble:
Diagnosing Bubble Stages via LLM Sentiment Analysis and Quantitative Indicators**

박민성 (UNIST 산업공학과) · IE412 텀 프로젝트, 2026.06

[보고서 PDF](paper/IE412_Report_MinsungPark.pdf) | [분석 노트북](bubble_analysis.ipynb) | [뉴스 데이터셋](data/news_dataset.csv)

<br>

<img src="figures/minsky_curve.png" width="100%">

<br>

ChatGPT가 나온 뒤 NVIDIA 시가총액은 2023년 5월에 1조 달러, 2024년 6월에 3조 달러를 넘었다.
"지금이 2000년 닷컴버블과 같은가"라는 말은 자주 나오지만, 두 시기를 같은 잣대로 놓고 비교한 자료는 생각보다 적었다.
그리고 가격 지표만 봐서는 시장이 얼마나 들떠 있는지, 즉 심리 쪽은 잘 잡히지 않는다.

그래서 이 프로젝트에서는 두 가지를 같이 봤다.

- **정량 지표 4개**: NASDAQ, 버핏지수(시총/GDP), Shiller CAPE, VIX
- **뉴스 감성**: 두 시기 뉴스 100건을 소형 LLM(Qwen2.5-1.5B-Instruct)으로 분류

이 둘을 합친 점수와 Kindleberger가 정리한 **민스키 5단계 모델**(Displacement → Boom → Euphoria → Profit Taking → Panic)을 기준으로, 지금 시장이 몇 단계쯤에 와 있는지 판단해 보는 것이 목표였다.

<br>

## 연구 질문

1. 정량적으로 보면 지금의 반도체·AI 장세는 닷컴버블과 얼마나 닮았나?
2. 민스키 5단계 중 지금 시장은 어디에 있나?

<br>

## 방법

```
  Quant module      NASDAQ / Buffett Indicator / Shiller CAPE / VIX
                    each indicator scaled to [0, 1], then averaged      ──┐
                                                                         ├─>  S = 0.4 x sentiment + 0.6 x quant
  Sentiment module  100 news articles -> Qwen2.5-1.5B zero-shot          ──┘        -> Minsky stage
                    5 labels mapped to [-2, +2], scaled to [0, 1]
```

정량 쪽 가중치를 더 크게 준 건, 시장 데이터는 관측값이고 감성 점수는 모델 추론 결과이기 때문이다.

### 정량 지표

| 지표 | 데이터 | 0점 (안전) | 1점 (과열) |
| :-- | :-- | :-- | :-- |
| NASDAQ (시작 = 100) | yfinance `^IXIC` | 100 | 300 |
| 버핏지수 | yfinance `^W5000` + BEA/World Bank GDP | 80% | 200% |
| Shiller CAPE | multpl.com (Shiller 데이터) | 15 | 45 |
| VIX (역방향) | yfinance `^VIX` | 40 | 10 |

VIX는 낮을수록 시장이 위험을 덜 느낀다는 뜻이라 거꾸로 매겼다.

### 뉴스 데이터셋

닷컴 시기(1997–2000) 기사는 NYT, WSJ 같은 유료 아카이브에 묶여 있어서 무료로 대량 수집하기가 어려웠다.
대신 실제로 있었던 사건을 바탕으로 기사를 생성했다. Pets.com IPO, 그린스펀의 "비이성적 과열" 발언, LTCM 파산, AOL–타임워너 합병 같은 것들이다.
반도체·AI 시기(2023–2026)는 ChatGPT 출시, NVIDIA 1조 달러 돌파, 2025년 1월 DeepSeek 쇼크, CHIPS Act 등 실제 보도된 사건을 썼다.

Kindleberger가 지적한 것처럼 언론의 톤은 버블 단계에 따라 바뀐다. 이걸 담기 위해 시기마다 5개 카테고리 × 10건으로 나눴다.

| 카테고리 | 잡으려는 단계 | 예시 |
| :-- | :-- | :-- |
| Tech/AI Surge | Displacement → Boom | NVIDIA 시총 3조 달러 돌파 |
| Euphoric Outlook | Euphoria | "AGI가 모든 걸 바꿀 것" |
| Bubble Warning | Euphoria 안의 반대 목소리 | Sequoia의 "revenue gap" 에세이 (2024) |
| Volatility / Correction | Profit Taking 신호 | DeepSeek 쇼크, 관세 충격 |
| Policy / Macro | 외부 충격 | CHIPS Act, Fed 금리 인상 |

데이터셋에는 정답 라벨을 넣지 않았다. `id, date, category, headline, body`만 있고 분류는 전부 모델이 했다.

### LLM 감성 분류

Colab T4 한 장에서 돌아가야 해서 1.5B 모델을 골랐다 (float16).
프롬프트는 세 가지만 신경 썼다. 금융 버블 애널리스트 역할 주기, 라벨 정의 명확히 쓰기, 출력은 라벨 한 단어로 제한하기.
분류가 흔들리지 않게 temperature는 0.1로 두었고, 추론 결과는 파일로 캐시해서 세션이 바뀌어도 다시 돌리지 않게 했다.

| 라벨 | 의미 | 점수 | 대응 단계 |
| :-- | :-- | :-: | :-- |
| EUPHORIC | "이번엔 다르다" 수준의 낙관 | +2 | Euphoria |
| BULLISH | 성장 기대, 긍정적 | +1 | Boom |
| NEUTRAL | 사실 보도 | 0 | Displacement |
| BEARISH | 밸류에이션 우려, 경고 | −1 | Profit Taking |
| PANIC | 폭락 공포 | −2 | Panic |

결과 중 20건은 직접 다시 읽고 모델 라벨과 비교했다.

<br>

## 결과

### 1. 지표마다 가리키는 방향이 다르다

| 지표 | 닷컴 (1997–2000) | 반도체·AI (2023–2026.06) |
| :-- | --: | --: |
| NASDAQ 최고치 (시작 = 100) | 394.2 | 260.8 |
| NASDAQ 현재 (시작 = 100) | 붕괴 | 255.3 |
| VIX 평균 | 23.9 | **17.5** |
| VIX 최저 | 16.2 | **11.9** |
| Shiller CAPE 피크 | **44.2** (2000.03) | 39.1 |
| 버핏지수 피크 | 144% | **249%** |

가격 상승폭과 CAPE는 아직 닷컴에 못 미친다. 반면 버핏지수는 닷컴 정점을 크게 넘었고, VIX는 오히려 더 낮다.
변동성이 낮다는 건 시장이 위험을 덜 느낀다는 뜻인데, 버블 관점에서는 그만큼 안일하다는 신호로 읽을 수도 있다.

<img src="figures/quant_dashboard.png" width="100%">

### 2. 뉴스 톤은 지금이 더 낙관적이다

| 라벨 | 닷컴 | 반도체·AI |
| :-- | --: | --: |
| EUPHORIC | 17 (34%) | **20 (40%)** |
| BULLISH | 5 (10%) | 7 (14%) |
| NEUTRAL | 1 (2%) | 1 (2%) |
| BEARISH | **27 (54%)** | 22 (44%) |
| PANIC | 0 | 0 |
| 평균 점수 (−2 ~ +2) | 0.24 | **0.50** |

반도체·AI 시기 기사에서 EUPHORIC 비율과 평균 점수가 모두 더 높게 나왔다.
닷컴 시기에 BEARISH가 54%나 되는 것도 눈여겨볼 만하다. 당시에도 경고는 많았는데 시장이 듣지 않았다는 얘기이고, 민스키가 말한 Euphoria 단계의 모습과 맞닿아 있다.

<img src="figures/sentiment_analysis.png" width="100%">

### 3. 종합 점수와 민스키 단계

| 시점 | 감성 (0–1) | 정량 (0–1) | 종합 |
| :-- | --: | --: | --: |
| 닷컴 정점 (2000.03) | 0.560 | **0.906** | **0.77** |
| 반도체·AI 현재 (2026.06) | **0.625** | 0.765 | 0.71 |

종합 점수로 보면 지금 시장은 닷컴 정점의 약 92% 수준이다.
감성은 지금이 더 뜨겁고, 정량 지표는 닷컴 정점이 더 극단적이었다. 둘이 서로 다른 쪽을 가리키고 있다.

<img src="figures/composite_recheck.png" width="70%">

이 결과를 종합해서 현재 시장을 **Euphoria 단계**로 판단했다. 아직 Profit Taking으로 넘어가는 신호는 보이지 않는다.
다만 이 단계 판정은 지표를 보고 내가 내린 해석이지, 코드가 자동으로 계산한 값이 아니다. 같은 데이터를 보고 다른 사람은 다르게 판단할 수 있고, 단계를 객관적으로 나누는 규칙을 만드는 건 남은 과제로 두었다.

<br>

## 결론

두 시기는 닮았지만 같지는 않다. "이번엔 완전히 다르다"도, "역사는 그대로 반복된다"도 데이터로는 지지되지 않는다.

가장 큰 차이는 실적이다. 닷컴 시기 기업 대부분은 수익 모델 없이 적자를 냈지만, 지금 AI 수혜주(NVIDIA, Microsoft Azure 등)는 실제로 큰 이익을 내고 있다. 이게 지금 밸류에이션을 정당화하는지는 여전히 논쟁거리다.
분명한 건 버핏지수, VIX, 뉴스 심리 같은 몇몇 지표가 이미 역사적으로 위험한 구간에 들어와 있다는 점이다.

이 프레임워크는 지금 시장이 어느 단계에 있는지를 보는 도구이지, 언제 조정이 올지를 맞추는 도구는 아니다.

<br>

## 보고서 이후 정정한 부분

제출 후 코드를 다시 보면서 고친 내용이다. 위 결과는 정정된 값이고, [보고서 PDF](paper/IE412_Report_MinsungPark.pdf)와 노트북 출력은 제출 당시 그대로 두었다.

- **종합 점수의 닷컴 기준 시점.** 노트북 3-1에서 닷컴 표의 마지막 행(`iloc[-1]`)을 "정점"으로 썼는데, 이 행은 이미 붕괴한 2000년 12월(Panic) 값이었다. 그래서 보고서에는 닷컴 정점이 0.37로 적혀 있다. 같은 공식에 실제 정점인 2000년 3월 값을 넣으면 0.77이 나온다. 결론도 "현재가 닷컴 정점을 넘었다"에서 "닷컴 정점의 92% 수준까지 왔다"로 바뀐다. 재계산은 [`recheck_composite.py`](recheck_composite.py)에 있다.
- **버핏지수 비교 기준.** 보고서의 현재 값 249%는 `^W5000`으로 계산한 값이고, 닷컴 190%는 외부 수치를 직접 넣은 값이라 기준이 달랐다. 같은 방식으로 계산하면 닷컴 정점은 144%다. 현재가 더 높다는 결론은 그대로다.
- **NASDAQ 수치 표기.** 394.2와 260.8은 시작 시점을 100으로 둔 지수의 최고치다. 수익률로 바꾸면 각각 +294%, +161%다.

<br>

## 한계

- **닷컴 뉴스는 생성 데이터다.** 결과를 이미 아는 상태에서 만든 기사라 사후확신 편향이 들어갈 수 있고, 카테고리를 10건씩 똑같이 나눈 것도 실제 뉴스 분포와는 다르다. EUPHORIC 비율이 실제보다 높게 나왔을 가능성이 있다.
- **1.5B 모델의 한계.** 반어나 돌려 말하는 표현 같은 금융 기사 특유의 뉘앙스를 놓칠 수 있다.
- **가중치(0.4 / 0.6)는 판단값이다.** 과거 버블 데이터로 검증해서 정한 값이 아니다.
- **시점별 정량 점수 일부는 수작업 입력이다.** 민스키 곡선 위 두 경로의 지표 값과 단계 라벨은 노트북에 직접 입력했다.
- **타이밍은 예측하지 않는다.** 투자 판단 근거로 쓰기 위한 결과가 아니다.

<br>

## 다음에 해보고 싶은 것

- GDELT, ProQuest Historical Newspapers 같은 실제 기사 아카이브로 생성 데이터 대체
- 2008 금융위기, 2020–2022 코로나 장세에도 같은 프레임 적용해서 일반화되는지 확인
- 같은 분류 작업에서 Qwen2.5-1.5B와 더 큰 모델 성능 비교
- 실시간 뉴스와 시세를 받아 단계 변화를 추적하는 조기경보 형태로 확장

<br>

## 파일 구성

```
.
├── bubble_analysis.ipynb      분석 전체 (Colab, T4)
├── recheck_composite.py       종합 점수 재계산 + 정정 그래프
├── data/
│   ├── news_dataset.csv       뉴스 100건 (id, date, category, headline, body)
│   └── news_dataset.json      노트북 입력 형식
├── figures/                   노트북 출력 그림
└── paper/
    └── IE412_Report_MinsungPark.pdf
```

노트북은 Google Colab(T4 GPU, Python 3.10) 기준이다. `data/news_dataset.json`을 올리고 2-1 셀의 `DATASET_PATH`만 맞춰 주면 된다.

```bash
pip install yfinance transformers accelerate matplotlib seaborn tqdm
python recheck_composite.py   # numpy, matplotlib만 필요
```

<br>

## 참고문헌

- Kindleberger, C. P. (2000). *Manias, Panics, and Crashes: A History of Financial Crises* (4th ed.). Wiley.
- Minsky, H. P. (1986). *Stabilizing an Unstable Economy*. Yale University Press.
- Shiller, R. J. (2000). *Irrational Exuberance*. Princeton University Press.
- Campbell, J. Y., & Shiller, R. J. (1998). Valuation ratios and the long-run stock market outlook. *Journal of Portfolio Management*, 24(2), 11–26.
- Lopez-Lira, A., & Tang, Y. (2023). Can ChatGPT forecast stock price movements? *SSRN Working Paper* 4412788.
- Qwen Team (2024). Qwen2.5 Technical Report. arXiv:2412.15115.
