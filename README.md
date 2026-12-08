# RSI Pipeline v1.1.1

사용자 가이드와 예시를 바탕으로 LLM 파이프라인의 오류를 진단하고 수정 후보를 비교하는 도구다. 개발 사례로 후보를 선택하고, 별도로 보관한 최종 사례를 통과한 후보를 사람이 검토하고 승인한다. v1에는 30개 시나리오에서 사용한 역할 지침을 포함한다. R6는 같은 결함의 중복 보고를 묶고, 별도 수정이 필요한 항목에는 각각 수정 범위와 검수 기준을 정한다.

## v1.1.1 변경 사항

현재 단계에서 수정에 필요한 값을 읽을 수 없거나 실험용 보존 조건이 수정을 막으면, R6가 같은 항목에 대해 대안을 한 번 설계할 수 있다. 입력 연결을 바꾸거나 후속 단계를 추가한 후보는 계획 검수와 실행 가능성 확인을 거쳐 실제 출력으로 검증한다. RSI가 정한 보존 조건은 독립 검수자가 해제에 동의한 경로에 한해 해당 실험에서 바꿀 수 있다.

저장된 수능 33번 실패를 재현했을 때 v1.1.0은 수정 후보 없이 멈췄다. v1.1.1에서는 RSI가 기존 선지와 지문을 함께 읽는 후속 단계를 설계해 실행했다. 수정 대상 선지는 그대로였고 R8은 후보 채택을 보류했다. 이 사례에서 확인한 개선은 재계획과 후보 실행이며, 여러 과제에서의 결함 수정률 향상은 아직 검증되지 않았다.

## v1.1.0 변경 사항

두 최적화 레이어를 각각 켤 수 있다. Cognify 기반 레이어는 수정 대상 파이프라인의 구조·프롬프트·모델 설정을 함께 비교한다. Optimas 기반 레이어는 RSI 내부 역할의 모델 설정을 바꾸고 독립 과제에서 효과를 검증한다.

역할별 모델 탐색은 기본적으로 low부터 시작한다. 같은 설정이 모든 개발 사례에서 두 번 연속 만점을 받으면 그 역할의 상위 추론 강도 시험을 종료한다. 실행 기록에서 선택 근거, 생략한 후보, 요청 수, 토큰 사용량과 추정 비용을 확인할 수 있다. [선택 레이어와 역할별 모델 시험](#선택-레이어와-역할별-모델-시험)

## v1.0.2 고정판

로컬 릴리스 태그는 `v1.0.2`다. R6는 의미 평가 과제에서 채점 기준을 골라 기존 출력의 결함을 조사할 수 있다. 독립 판정자는 증거에 따라 결론을 내리거나 재판정을 요청하고, 판단에 필요한 기준이 부족하면 보류한다. 수정 후보도 같은 기준으로 다시 검사한다.

## v1.0.1 변경 및 검증

이 버전에는 이전 코드·논리 리뷰에서 반영한 후보 선택 및 채점 검증과 [고정 메모리 결정](benchmarks/memory-and-accuracy.md)을 포함했다. 이전 14조건 비교는 [프롬프트 최적화 실험](benchmarks/optimizer-comparison/report.md)에 기록했다.

R9는 의미 비교에서 근거로 확인한 동등함을 `tie`, 우열을 바꿀 증거나 정책이 빠진 경우를 `indeterminate`로 기록한다. 후보 선택과 최종 승인 검증에서 어느 한 방향이라도 판단을 유보하면 해당 비교를 `inconclusive`로 보류하고 질문을 남긴다. 근거가 있는 작은 차이는 같은 절대 등급 안에서도 우열을 가를 수 있다. R7은 순위 판정 과제를 수정할 때 이용 가능한 동점과 근소한 차이 사례를 함께 점검하도록 지시받는다.

Azure에서 기존에 쓰지 않은 SummEval 기사 6쌍과 합성 사례 4쌍을 양방향으로 비교했다. 공개 기사에서 두 방향 모두 전문가와 일치한 경우는 전후 모두 5/6으로, 동점 2/2·명확한 차이 2/2·근소한 차이 1/2였다. 자료 누락 2쌍과 우선순위 미정 2쌍에서 기존 판정은 모두 `tie`와 개별 `unscorable`을 함께 반환했고 고정판은 모두 명시적으로 보류했다. 이 실험은 R9 비교 판정의 검증이다. [사례별 근거와 양방향 응답](benchmarks/v1.0.1-pair-check.json)

## 설치와 로컬 검증

저장소 루트에서 Python 3.12로 실행한다.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -t .
python -m rsi.scenario_benchmark --check-only
```

단위·통합 테스트는 모델 대역을 사용한다. 마지막 명령은 31개 시나리오 명세를 읽고 초기 파이프라인이 각 시나리오의 전제 조건을 만족하는지 로컬에서 확인한다.

## Azure 접속과 모델 배포 준비

기본 예제 `examples/trim.json`을 실행하려면 Azure 리소스에 **배포 이름이 `gpt-6.1-sol`인 모델 하나**가 필요하다. 기본 설정에서는 RSI의 진단·계획·검수 역할과 과제 파이프라인의 LLM 단계가 모두 이 배포를 사용한다. 로컬 단위 테스트와 시나리오 명세 검사에는 Azure 배포나 키가 필요 없다.

1. Azure 리소스의 엔드포인트와 해당 리소스의 API 키를 `rsi-v1/.env`에 저장한다. 아래 두 값을 자신의 리소스 값으로 바꾼다.

   ```dotenv
   AZURE_OPENAI_ENDPOINT=https://YOUR-RESOURCE.openai.azure.com
   AZURE_OPENAI_API_KEY=YOUR-RESOURCE-API-KEY
   ```

2. Azure의 배포 목록에서 **배포 이름**을 확인한다. 배포 이름을 직접 정했다면 CLI의 `--model`에 그 이름을 지정한다. 예를 들어 Sol의 배포 이름이 `rsi-sol-prod`이고 현재 작업공간처럼 접속 정보가 상위 폴더의 `.env`에 있다면, `rsi-v1`에서 다음과 같이 실행한다.

   ```bash
   python -m rsi run examples/trim.json --env-file ../.env --model rsi-sol-prod --rounds 2 --max-calls 56
   ```

`.env`에서 읽는 값은 위 두 가지다. 기본 배포를 바꿀 때는 `--model`을 쓰고, 여러 배포를 비교할 때는 과제 설정에 배포 이름을 적는다. RSI는 같은 엔드포인트의 `/openai/v1/responses`로 요청하므로 각 배포가 Responses API, JSON 객체 출력, 사용할 추론 강도(기본 `low`)를 지원해야 한다.

| 실행하려는 작업 | 같은 Azure 리소스에 준비할 배포 |
| --- | --- |
| Sol 또는 Astra 하나로 실행 | 기본값을 쓰면 `gpt-6.1-sol` 하나. `--model gpt-6-astra`로 실행하면 `gpt-6-astra` 하나 |
| 과제 파이프라인의 모델 비교 | 기본 배포와 `optimization_layers.cognify.profiles[].model` 또는 `joint_search.profiles[].model`에 지정한 배포. 아래 공동 탐색 예제는 `gpt-6-astra`와 `gpt-6-luna` 사용 |
| RSI 진단·수정·검수 역할의 모델 비교 | 기본 배포와 `rsi_model_search.models`에 지정한 후보 배포. 역할이나 단계에 별도의 `model`을 직접 지정했다면 그 배포도 필요 |

## 파이프라인 실행과 승인

확인된 결함의 수정 범위가 원래 가이드와 일치해도 현재 단계에서 필요한 값을 읽을 수 없으면, R6는 같은 항목을 한 번 다시 계획할 수 있다. 기존 단계의 입력을 바꾸거나 앞선 단계의 출력을 읽는 후속 단계를 제안할 수 있다. 독립 계획 검수를 거친 뒤 R5가 해당 단계에 전달될 실제 값과 지원 연산을 확인한다. R7이 승인된 연결대로 만든 후보를 실행하고, R8이 원래 가이드와 실행 전후 출력을 대조한다. 단계 추가에 성공해도 결함 해소가 확인되어야 후보를 채택한다.

출력값을 고정하는 조건에는 출처와 근거를 기록한다. 사용자의 요구, 앞서 검증한 수정, 현재 실험의 가정을 구분한다. 현재 항목의 실험에서만 도입한 조건이 수정을 막으면 R6는 정확한 출력 경로를 지정해 해제를 요청할 수 있다. 독립 검수에서 동의한 경로만 해당 후보에서 열리며, 출처를 모르는 기존 조건은 계속 보호한다.

의미 채점 프로젝트에서 R6는 확인된 결함에 대해 바로 수정을 제안하거나, 고정된 기존 출력을 먼저 조사할 수 있다. 별도 설정 없이 `evidence_review`를 선택할 수 있다. 채점표에 적용 가능한 기준이 여러 개면 R6가 기준 ID 하나를 지정한다. 판정자에게는 해당 기준과 사례의 입력·출력만 전달한다. 판정자는 정확히 인용한 근거로 결함의 성립 여부를 설명한다. 정도 차이가 중요하면 기준에 명시된 허용 범위를 적용한다. 해석이 갈릴 때는 같은 자료로 독립 재판정을 요청할 수 있고, 판정에 필요한 기준이나 사실이 부족하면 결론을 보류한다. 잠정 결론이 확정되려면 독립 판정자가 같은 방향으로 판정하고, 같은 필드의 값이나 첫 판정에서 인용한 구절 전체를 확인해야 한다.

R6는 보류될 항목까지 포함해 모든 확정 지적에 수정안, 기대 동작, 반증 조건을 남긴다. 계획 검수 역할인 `PLAN_REVIEW`는 각 계획이 원래 가이드의 목적과 해당 지적의 범위에 맞는지만 확인한다. 실행 가능성이 불분명하면 R5가 검수된 계획의 운영 입력과 지원 연산을 확인한다. 같은 사례의 수정은 항목별로 순서대로 진행한다. 다른 검수 통과 계획이 나중에 고칠 필드는 그 항목이 성공할 때까지 임시로 보호할 수 있다. 영구 보호 필드와 이전 검수 통과 결과는 후속 수정에서도 검사한다. R7은 직전 검수를 통과한 파이프라인과 그 출력을 받아 수정하고, R8은 실행 결과에서 해당 지적의 해소, 앞선 수정의 유지, 보호해야 할 출력의 보존을 검사한다. 검수를 통과한 항목만 다음 수정의 출발점이 된다. `review`에서 항목별 실행 순서와 검수 결과, 시도하지 않은 지적의 사유를 확인할 수 있다.

특정 관찰 방법이 필요한 프로젝트는 `frozen_diagnostic`을 선언한다. `evidence_review`의 `evidence_paths`에는 판정자에게 공개할 JSON 경로를 지정할 수 있다. 예를 들어 `[["input","requested"],["output","delivered"]]`는 두 필드만 공개한다. `choice_context`는 같은 문항과 선지를 고정하고 인접 문맥·전체 문맥에서 각각 선지 순서를 바꿔 블라인드 풀이를 수집한다. 프로젝트는 `judgment.criterion`으로 이 관찰을 해석할 기준을 정할 수 있다. 수정 후보는 같은 실험에서 결함이 해소됐다는 근거와 기존 회귀·최종 검증을 모두 통과해야 채택할 수 있다.

채점 보류가 생기면 R10은 프로젝트가 `diagnostic_criteria`에 선언한 가이드 원문을 인용해 영향받는 기준을 기록한다. 보류 사유와 실험의 `depends_on`이 독립적이라고 확인되면 남은 회차와 예산 안에서 해당 고정 출력의 진단만 진행한다. 기준이 겹치거나 영향 범위를 확인할 수 없으면 기다린다. 미결 상태에서는 새 후보를 채택하거나 승인하지 않는다.

아래 예제는 기본 배포와 `rsi-v1/.env`를 사용해 문자열 양끝의 공백을 제거하면서 내부 공백을 보존하는 과제를 실행한다. 접속 정보는 같은 이름의 환경 변수로 지정해도 된다. 첫 명령이 출력한 실행 ID를 `RUN_ID`에 대입한다.

```bash
python -m rsi run examples/trim.json --rounds 2 --max-calls 56
python -m rsi review RUN_ID --full
python -m rsi decide RUN_ID approve
python -m rsi export trim-example
```

실행 비용을 기록하려면 배포에 적용되는 100만 토큰당 USD 단가를 지정한다. 예를 들어 Astra Global Standard의 짧은 문맥과 기본 30분 캐시에서는 `--usd-per-million 10 1 50 --cache-write-usd-per-million 12.5`를 쓴다. 순서대로 일반 입력·캐시 읽기·출력·캐시 쓰기 단가다. `run`과 `review`의 `usage`에서 준비 단계, 회차별 사용량, 최종 검증 및 전체 추정 비용을 확인할 수 있다. 요청 실패 등으로 사용량을 알 수 없으면 해당 금액은 미확정으로 표시한다. [Microsoft Azure 가격표](https://azure.microsoft.com/en-us/blog/gpt-6-astra-frontier-intelligence-for-work-now-generally-available-in-microsoft-foundry/)

### 파이프라인·프롬프트·모델 공동 탐색

과제 매니페스트에 `joint_search.profiles`를 지정하면 RSI가 개발 사례에서 현재 파이프라인, 검수를 통과한 프롬프트·구조 수정안, 각 안의 모델 설정을 바꾼 후보를 함께 비교한다. 프로필 하나에는 Azure 배포 이름(`model`), 추론 강도(`reasoning_effort`), 출력 토큰 한도(`max_output_tokens`)를 지정한다. 한 번에 과제 파이프라인의 LLM 단계 하나를 바꾸며 `max_candidates`는 회차마다 추가할 설정 변경 후보의 최대 수다. 진단·검수 역할은 기존 역할 설정을 따른다. 고정 출력 진단이나 범위 보류가 있는 회차는 설정 탐색을 건너뛴다.

아래 분류 예제는 Astra에서 시작해 Luna의 두 설정을 시험한다. 실행 전에 배포 이름과 예시 단가(100만 토큰당 USD)를 사용 중인 Azure 배포에 맞춘다. `--max-calls`는 준비·후보 비교·최종 검증을 합친 요청 한도다.

```bash
python -m rsi run examples/joint-search.json --model gpt-6-astra --parameters examples/joint-search-tariffs.json --rounds 1 --max-calls 72
python -m rsi review RUN_ID
```

RSI는 각 개발 사례의 점수와 필수 조건을 보존하는 후보 중 평균 점수 개선이 가장 큰 구성을 우선한다. 품질 동점에서 비용만으로 교체하려면 같은 입력을 처리한 후보의 추정 비용 상한이 기존 구성의 하한보다 낮아야 한다. 최종 사례에서도 품질이 동점이면 절감이 다시 확인되어야 한다. `review`의 회차별 `joint_search`에는 변경한 단계와 프로필이, `final.inference_cost_usd`에는 최종 사례 처리 비용이, `usage`에는 검수를 포함한 전체 실험 비용이 남는다. 승인·내보내기 후에도 선택된 단계별 설정을 사용한다.

### 선택 레이어와 역할별 모델 시험

기존 과제 매니페스트에 아래 필드를 추가하면 각 역할에서 세 배포의 low부터 비교한다. 예시에서 R3는 결함 진단, R7은 실제 수정, R8은 수정 검수다. 이 설정은 RSI 내부 역할에 적용된다. 운영 파이프라인의 LLM 단계에 허용할 모델은 `cognify.profiles`로 따로 지정한다.

```json
{
  "rsi_model_search": {"models": ["gpt-5.6-terra", "gpt-6-astra", "gpt-6.1-sol"], "repeats": 2},
  "optimization_layers": {
    "cognify": {
      "profiles": [
        {"model": "gpt-6-astra", "reasoning_effort": "low", "max_output_tokens": 1500},
        {"model": "gpt-6.1-sol", "reasoning_effort": "medium", "max_output_tokens": 1500}
      ],
      "max_candidates": 4
    },
    "optimas": {"max_trials_per_role": 1, "calls_per_trial": 28}
  }
}
```

| 설정 | 실행하는 비교 | 적용 기준 |
| --- | --- | --- |
| `rsi_model_search`만 지정 | R3 진단 4건, R7 패치 2건, R8 검수 4건을 후보마다 동일하게 시험한다. R7은 패치를 실행하고 추가 입력으로 확인한다. | 역할별 정답 수가 우선이다. 동점이면 비교 가능한 비용, 기존 설정, 입력 순서 순으로 결정하고 이유를 기록한다. |
| `optimization_layers.cognify` | 현재 파이프라인 및 검수를 통과한 프롬프트·구조 수정안마다 TASK 설정을 시험하고, 개발 사례에서 성적이 좋은 안에 남은 후보 예산을 배정한다. | 새로운 회귀와 검수 보류를 확인하고 최종 사례에서 재검증한다. 결정적 코드만 있는 파이프라인에서는 바꿀 TASK 호출이 없다. |
| `optimization_layers.optimas` | 역할 시험 뒤 별도 검증 과제에서 한 번에 한 역할 설정만 바꿔 전체 RSI를 실행한다. 두 설정의 최종 점수에 차이가 있으면 역할 시험 항목의 가중치를 갱신할 수 있다. | 사례별 회귀 없이 전체 점수가 오르면 교체한다. 기본 점진 탐색에서는 두 설정이 독립 검증에서도 만점이고 해당 역할을 실제 호출했을 때, 반복 만점인 지역 후보의 낮은 추론 강도 또는 낮은 추정 비용을 근거로 교체할 수 있다. |

두 레이어는 각각 생략하거나 `false`로 끌 수 있다. 기존 `joint_search`만 있는 매니페스트는 기존 순환 순서로 실행한다. `cognify: true`는 기존 `joint_search`를 사용하며, 그 값이 없으면 명시된 RSI 후보 목록에서 TASK 후보를 만든다. `optimas: true`는 `rsi_model_search`를 필요로 한다. 다른 역할이나 도메인을 시험하려면 `rsi_model_search` 객체의 `roles`, `role_cases`를 지정한다. Optimas의 기본 검증 과제는 수락된 이력에서 마지막 코드를 고르는 합성 과제다. 실제 용도에 맞는 `optimas.validation_project`로 바꿀 수 있으며, 주 과제와 입력·출처가 겹치면 실행 전에 거부한다.

기본 탐색 방식인 `progressive`는 각 역할에서 가장 낮은 추론 강도의 모든 모델을 같은 사례로 두 번씩 독립 호출한다. 한 모델이 두 반복에서 모든 사례를 맞히면 그 역할의 상위 단계 시험을 종료한다. 같은 단계에서 만점인 모델이 여럿이면 비교 가능한 평균 추정 비용이 낮은 후보를 우선한다. 만점이 없으면 해당 역할만 medium, high 순으로 올린다. `reasoning_efforts`로 허용 단계를 제한하고 `repeats`로 반복 수를 늘릴 수 있다. 한 단계 전체를 시험할 예산이 남지 않으면 완료한 단계에서 선택하고 `stop_reason`과 `skipped_profiles`를 기록한다. 모든 조합을 측정하는 비교 실험은 `"strategy": "exhaustive"`로 지정한다. 이 방식은 기본 1회 반복이므로 비교할 단계와 반복 수도 명시하는 편이 좋다.

예시에서 세 역할 모두 low로 만점을 확인하면 역할 시험은 60회(3개 배포 × 10건 × 2회)다. 모든 역할이 high까지 가면 최대 180회다. 독립 검증 상한은 112회(기존 1회와 세 역할별 대안 각 1회 × 최대 28호출)다. 실제 과제 실행에도 예산이 필요하다. `run`과 `review`의 `usage.rsi_model_search`와 `usage.role_validation`에서 각각의 요청·토큰·추정 비용을 조회한다. 단가나 응답 사용량이 빠진 총액은 미확정이다. 배포 오류, 역할별 채점, 검증 전후의 사례별 점수와 최종 선택 근거는 `rsi_model_search`에 남는다.

두 레이어는 논문의 일부 방법을 RSI의 유한 후보 탐색으로 구현했다. Cognify에서 가져온 부분은 워크플로 수준의 계층적 예산 배분이고, Optimas에서 가져온 부분은 전체 과제 결과에 맞춰 지역 보상을 조정하는 방식이다. 원 저자의 SDK, Cognify의 전체 탐색 알고리즘, Optimas의 학습형 텍스트 보상 모델은 포함하지 않는다. [Cognify 논문](https://arxiv.org/abs/2502.08056) · [Optimas 논문](https://arxiv.org/abs/2507.03041)

### 역할별 reasoning과 비용 선택

아래 예시는 계획 검수 역할에 대해 같은 개발 예제를 네 설정으로 평가한다. 실행 전 `model_tariffs`의 단가를 실제 Azure 계약·문맥 구간에 맞춘다. 개발 정답은 로컬에 두고 역할에는 `payload`만 전달한다. [예제 단가의 출처인 Microsoft Azure 표](https://azure.microsoft.com/en-us/blog/gpt-6-astra-sol-and-luna-for-production-agents-in-microsoft-foundry/)

```bash
python -m rsi calibrate-parameters examples/plan-review-calibration.json --env-file ../.env --max-calls 24 > plan-profile.json
python -m rsi run examples/trim.json --env-file ../.env --model gpt-6-astra --parameters plan-profile.json
```

단독 `calibrate-parameters` 명령도 기본적으로 낮은 단계부터 2회 반복하고, 정확도 100%와 비용 조건을 함께 충족하는 후보가 나오면 상위 단계를 생략한다. 위 예시는 low 단계에서 18회, medium까지 포함하면 24회다. 후보별로 배포 이름, `reasoning_effort`, `max_output_tokens`를 지정한다. `min_accuracy`를 충족하고 호출당 평균 추정 비용의 상한이 `max_mean_usd` 이내인 후보 중 가장 저렴한 설정을 고른다. 이 기준은 측정한 개발 호출의 평균이다. 운영 실행의 전체 지출은 요청 수, 입력 길이, 생성한 토큰 수에 따라 달라진다. 단가나 사용량으로 비용 범위를 계산할 수 없는 후보는 선택에서 제외한다. 자격을 갖춘 후보가 없으면 결과에 빈 설정을 기록하고 종료 코드 2를 반환한다. `--max-calls`는 보정 실험에서 허용할 총 요청 수이며 각 예제·후보·반복당 한 번 호출한다.

`--parameters`를 여러 번 지정하면 서로 다른 역할의 설정을 결합할 수 있다. 선택한 설정은 실행 버전에 저장되며, `review`에서 역할·회차별 사용량과 비용을 확인할 수 있다. 여러 배포를 쓰면 각 배포의 단가가 필요하다. 승인한 파이프라인의 `invoke`도 저장한 TASK 설정을 사용한다. 출력 한도는 reasoning을 포함한 출력 토큰에 적용되며 Azure가 보고한 전체 출력 토큰을 한 번 과금 계산한다.

`review --full`에서 회차별 진단, 변경 적용·거부 사유, 전후 출력, 최종 검증 결과를 확인할 수 있다. 검토자는 `hold` 또는 `reject`도 선택할 수 있다. 승인 후 입력 한 건을 처리하려면 `{"text":"  Hello  "}` 같은 JSON을 파일에 담고 `python -m rsi invoke trim-example input.json`을 실행한다. 실행·승인 기록은 기본적으로 `.rsi/runs.sqlite`에 저장한다. 기존 DB를 지정하려면 모든 명령에서 하위 명령 앞에 `--db 경로`를 붙인다.

공동 탐색을 끈 실행에서는 개발 점수가 같으면 실제로 실행한 LLM 단계 수(`task_calls`)가 줄어든 후보를 선택할 수 있다. 재시도를 포함한 요청 횟수는 `task_attempts`로 별도 집계하며 요청 예산에 포함한다.

의미 평가에서 R9는 시트의 항목별 판정과 관찰 근거를 반환한다. 실행기는 미충족 필수 항목의 ID로 `violations`를 계산한다. 보완 규칙의 ID는 해당 항목의 `rule_id`에 기록한다. 채점 응답이 거부되면 `review RUN_ID --full`에서 오류 사유와 당시 기준 버전·시트·채점 응답을 확인할 수 있다.

기본 척도에서는 필수 위반이 있는 출력에 만점을 줄 수 없다. 프로젝트의 별도 척도가 이를 허용하면 매니페스트의 `full_score_exception`에 해당 가이드 문구를 그대로 지정한다. 예외가 적용돼도 필수 위반이 있으면 배포 가능한 `ready` 판정은 거부한다.

## 회귀 벤치마크

[시나리오 31개](benchmarks/scenarios.json)는 정상 유지 10개, 오류 복구 15개, 초기 생성 3개, 보류 판단 3개로 구성된다. 보류 시나리오는 정해진 사유로 배포를 차단해야 통과한다. 분리 전 Azure 기준 실행은 당시의 30개 모두 통과했고 모델 요청은 414회였다. 이후 추가된 의미 평가 시나리오는 R9가 공백 수정안을 채점하고, 벤치마크는 최종 문자열을 별도로 대조한다. 모델 대역을 사용하는 통합 테스트는 해당 후보의 선택부터 사람 승인 저장까지 확인한다. [시나리오별 기준 결과](benchmarks/scenario-results.md)

두 규칙의 우선순위 미정으로 보류하는 시나리오는 마지막 감사 기록에 해당 사례와 가이드 인용이 있어야 통과한다. 이전 실행 기록에 이 인용 필드가 없으면 현재 판정기는 통과 근거 부족으로 처리한다. 실행 중 오류가 난 경계값 사례도 실패로 판정한다.

실제 모델로 전체 벤치마크를 반복할 때는 다음 명령을 사용한다. 시나리오당 최대 2라운드·56회 요청이며, 시나리오별 SQLite 파일과 전체 판정표 `results.json`을 결과 디렉터리에 기록한다. 같은 설정과 경로는 재개에, 새 경로는 독립 반복에 사용한다.

```bash
python -m rsi.scenario_benchmark --output benchmark-runs/trial-01
```

실행 코드는 [rsi](rsi/), 역할 지침은 [prompts](rsi/prompts/), 테스트는 [tests](tests/), 프로젝트 입력과 평가 예시는 [examples](examples/)에 있다.

### 공동 최적화 확대 벤치마크

구간 합산과 문서 이력 조회는 결함이 있는 초기 프롬프트에서 시작한다. 설정 병합은 처음부터 가이드에 맞는 프롬프트에서 시작해 모델 교체 뒤의 회귀를 검사한다. 각 과제의 설계 2건·개발 4건·최종 10건을 고정하고, 동일한 입력으로 기존 탐색과 공동 탐색을 한 회차씩 실행한다. 공동 탐색에서 비교하는 Luna의 low와 medium은 출력 한도를 모두 800토큰으로 맞췄다. 로컬에서만 명세를 준비하려면 첫 명령에 `--freeze-only`를 붙인다. Azure 실험의 요청 한도는 조건당 84회다.

```bash
python benchmarks/joint-expanded/run.py benchmark-runs/joint-expanded --env-file .env
python benchmarks/joint-expanded/score.py benchmark-runs/joint-expanded
```
