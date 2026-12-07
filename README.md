# RSI Pipeline v1

사용자 가이드와 예시를 바탕으로 LLM 파이프라인의 오류를 진단하고 수정 후보를 비교하는 도구다. 개발 사례로 후보를 선택하고, 별도로 보관한 최종 사례를 통과한 후보를 사람이 검토하고 승인한다. v1에는 30개 시나리오에서 사용한 역할 지침을 포함한다. R6는 같은 결함의 중복 보고를 묶고, 독립된 결함이라도 같은 단계를 덮어쓰는 변경은 한 회차에 겹쳐 적용하지 않도록 지시한다.

## v1 고정판

로컬 릴리스 태그는 `v1.0.1`이다. 이전 코드·논리 리뷰에서 반영한 후보 선택 및 채점 검증과 [고정 메모리 결정](benchmarks/memory-and-accuracy.md)을 포함한다. 이전 14조건 비교는 [프롬프트 최적화 실험](benchmarks/optimizer-comparison/report.md)에 기록했다.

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

## 파이프라인 실행과 승인

Azure OpenAI의 `AZURE_OPENAI_ENDPOINT`와 `AZURE_OPENAI_API_KEY`를 환경 변수 또는 저장소 루트의 `.env`에 설정한다. 기본 배포 이름은 `gpt-6.1-sol`이다. 아래 예제는 문자열 양끝의 공백을 제거하면서 내부 공백을 보존하는 과제다. 첫 명령이 출력한 실행 ID를 `RUN_ID`에 대입한다.

```bash
python -m rsi run examples/trim.json --rounds 2 --max-calls 56
python -m rsi review RUN_ID --full
python -m rsi decide RUN_ID approve
python -m rsi export trim-example
```

`review --full`에서 회차별 진단, 변경 적용·거부 사유, 전후 출력, 최종 검증 결과를 확인할 수 있다. 검토자는 `hold` 또는 `reject`도 선택할 수 있다. 승인 후 입력 한 건을 처리하려면 `{"text":"  Hello  "}` 같은 JSON을 파일에 담고 `python -m rsi invoke trim-example input.json`을 실행한다. 실행·승인 기록은 기본적으로 `.rsi/runs.sqlite`에 저장한다. 기존 DB를 지정하려면 모든 명령에서 하위 명령 앞에 `--db 경로`를 붙인다.

개발 점수가 같으면 실제로 실행한 LLM 단계 수(`task_calls`)가 줄어든 후보를 선택할 수 있다. 재시도를 포함한 요청 횟수는 `task_attempts`로 별도 집계하며 요청 예산에 포함한다.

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
