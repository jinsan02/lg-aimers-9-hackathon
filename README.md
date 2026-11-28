# LG Aimers 9기 · 투구 제구 예측

투수의 과거 기록과 투구 정보를 이용해 제구 성공 확률을 예측했습니다.

## 1. 팀 소개

개인 참가

| [노진산](https://github.com/jinsan02) |
|---|
| 누적 지표 검증·특성 복원·예측 제출 |

## 2. 프로젝트 개요

누적 기록을 이번 시즌 기록으로 쓰면 오래 뛴 투수가 다르게 보일 수 있습니다.  
실제 열 값이 시즌마다 초기화되는지 먼저 확인했습니다.  
테스트 행이 다른 행에 의존하지 않도록 예측 경로를 분리했습니다.

**목표** 그 시점에 알 수 있던 정보만으로 행별 확률을 계산합니다.

## 3. 기술 스택

![Python](https://img.shields.io/badge/Python-34465A?style=flat-square) ![CatBoost](https://img.shields.io/badge/CatBoost-34465A?style=flat-square)

## 4. WBS

| 작업 | 산출물 |
|---|---|
| 누적값 차분 | [src/compute_delta.py](https://github.com/jinsan02/lg-aimers-9-hackathon/blob/3382409ee33f9d94d055149ebfcdc96785a3f735/src/compute_delta.py) |
| 예측 구성 | [docs/img/architecture.svg](https://github.com/jinsan02/lg-aimers-9-hackathon/blob/3382409ee33f9d94d055149ebfcdc96785a3f735/docs/img/architecture.svg) |
| 제출 생성 | [make_submission.py](https://github.com/jinsan02/lg-aimers-9-hackathon/blob/3382409ee33f9d94d055149ebfcdc96785a3f735/make_submission.py) |

## 5. 요구사항 명세

한 행만 평가할 때와 전체 평가셋에 있을 때의 예측이 같아야 합니다.

[저장소 이슈 목록](https://github.com/jinsan02/lg-aimers-9-hackathon/issues) · [구현 근거](https://github.com/jinsan02/lg-aimers-9-hackathon/blob/3382409ee33f9d94d055149ebfcdc96785a3f735/make_submission.py)

## 6. 데이터 구조

```mermaid
flowchart LR
    N0["투수와 시즌"] --> N1["누적 지표"] --> N2["당해 시즌 차분"] --> N3["행별 예측"]
```

[Wiki · 데이터 구조](https://github.com/jinsan02/lg-aimers-9-hackathon/wiki/Portfolio-Guide#데이터-구조)

## 7. 주요 프로시저

![시스템 구성](https://raw.githubusercontent.com/jinsan02/lg-aimers-9-hackathon/3382409ee33f9d94d055149ebfcdc96785a3f735/docs/img/architecture.svg)

[Wiki · 기능 하나의 데이터 흐름](https://github.com/jinsan02/lg-aimers-9-hackathon/wiki/Portfolio-Guide#데이터-흐름)

## 8. 수행 결과

최종 212위/1,090팀. 대회가 테스트셋 전체를 공개 평가에 사용해 Public과 Private 점수가 같았습니다.

![통산 누적에서 당해 시즌 성적을 복원한 방식입니다.](https://raw.githubusercontent.com/jinsan02/lg-aimers-9-hackathon/3382409ee33f9d94d055149ebfcdc96785a3f735/docs/img/asof_diff.svg)

통산 누적에서 당해 시즌 성적을 복원한 방식입니다.

[기존 상세 문서](https://github.com/jinsan02/lg-aimers-9-hackathon/blob/3382409ee33f9d94d055149ebfcdc96785a3f735/README.md)

## 9. 회고

투수 기록이 시즌마다 초기화된다고 가정하면, 전년도까지 쌓인 성적까지 올해의 제구를 설명하는 값으로 쓰게 됩니다.  
투수별로 시즌 경계의 값을 대조해 통산 누적임을 확인하고, 전 시즌 값과의 차이로 당해 시즌 특성을 복원했습니다.  
이 대회에서 모델을 고르기 전에 풀어야 했던 문제는 투구 당시 알 수 있던 기록의 범위를 정하는 일이었습니다.
