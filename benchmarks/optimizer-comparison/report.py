"""Compute paired metrics locally, verify the freeze, and emit the trial report."""
import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

HERE=Path(__file__).resolve().parent

def read(p):
    return json.loads(p.read_text())

def generate(work, dest):
    runs=read(work/'runs.json')
    refs=read(work/'references.json')
    people={c['id']:c['expected'] for c in refs}
    strata={c['id']:c['stratum'] for c in refs}
    locks={(r['rep'],r['arm']):r for r in read(work/'locked.json')}
    base={r['rep']:r for r in runs if r['arm']=='Baseline'}
    assert len(people)==15 and len(locks)==len(runs)==42 and set(base)=={1,2,3}
    results=defaultdict(list)
    for r in runs:
        assert locks[r['rep'],r['arm']]['plan']==r['plan']
        assert set(r['predictions'])==set(people)
        assert set(r['predictions'].values())<={None,'L','R','T'}
        assert r['arm']=='Baseline' or r['training']['proposals_returned']>0 or r['training']['base_dev']==11
        b=base[r['rep']]['predictions']
        changes={k:int(r['predictions'][k]==v)-int(b[k]==v) for k,v in people.items()}
        results[r['arm']].append({'rep':r['rep'],'correct':sum(r['predictions'][k]==v for k,v in people.items()),
            'dev_score':r['training'].get('selected_dev',r['training']['base_dev']),
            'changes':changes,'selected':int(r['training']['changed']),
            'strata':dict(Counter(strata[k] for k,v in people.items() if r['predictions'][k]==v)),**r['usage']})
    events=[json.loads(line) for line in (work/'attempts.jsonl').read_text().splitlines()]
    attempts=len(events)
    elapsed=round((work/'runs.json').stat().st_mtime-min(e['time'] for e in events),1)
    responses=[read(p) for p in (work/'cache').glob('*.json')]
    actual_tokens=sum(r.get('input_tokens',0)+r.get('output_tokens',0) for r in responses)
    blocks=sum('error' in r for r in responses)
    assert len(responses)<=attempts<=1800
    agg={}
    for name, rows in results.items():
        rows.sort(key=lambda s:s['rep'])
        delta=[mean(r['changes'][k] for r in rows) for k in people]
        rng=random.Random(674)
        boot=sorted(100*mean(rng.choices(delta,k=len(delta))) for _ in range(5000))
        agg[name]={'scores':[r['correct'] for r in rows],'dev':[r['dev_score'] for r in rows],
                   'percent':round(100*sum(r['correct'] for r in rows)/45,1),
                   'gains':sum(v==1 for r in rows for v in r['changes'].values()),
                   'losses':sum(v==-1 for r in rows for v in r['changes'].values()),
                   'change_runs':sum(r['selected'] for r in rows),
                   'paired_delta_ci_pp':[round(boot[i],1) for i in (124,4874)],
                   'strata':{s:sum(r['strata'].get(s,0) for r in rows) for s in ('clear','close','tie')}}
        # Development scores and usage use separate keys in the raw runs.
        raw=[r for r in runs if r['arm']==name]
        agg[name].update(dev_tokens_mean=round(mean(r['usage']['dev']['tokens'] for r in raw)),
                         test_tokens_mean=round(mean(r['usage']['test']['tokens'] for r in raw)),
                         dev_seconds_mean=round(mean(r['usage']['dev']['service_seconds'] for r in raw),1),
                         unavailable=sum(v is None for r in raw for v in r['predictions'].values()))
    by_tokens=sorted(agg,key=lambda n:(-agg[n]['percent'],agg[n]['dev_tokens_mean']))
    summary={'measured_http_attempts':attempts,'unique_responses':len(responses),'tokens_reported':actual_tokens,
             'blocked_requests':blocks,'elapsed_seconds':elapsed,'strata_counts_per_rep':dict(Counter(strata.values())),'methods':agg}
    dest.mkdir(parents=True,exist_ok=True)
    for path,data in [('results.json',{'summary':summary,'references':refs,'runs':runs})]:
        (dest/path).write_text(json.dumps(data,ensure_ascii=False,indent=1)+'\n')
    lines=['# Azure 프롬프트 최적화 비교','',
           f'Azure `gpt-6.1-sol`로 14조건을 각각 3회 실행했다. 실제 HTTP 시도 {attempts:,}회, 고유 응답 {len(responses):,}개, 응답에 기록된 입력·출력 합계 {actual_tokens:,}토큰, 공급자 차단 {blocks}건이었다. 전체 병렬 실행은 첫 전송부터 시험 판정 저장까지 {elapsed:,.1f}초가 걸렸다.','',
           '| 방법 | 시험 1/2/3회 (각 15건) | 평균 정확도 | 개선 / 회귀 | 수정 채택 (3회 중) | 개발 1/2/3회 (각 11건) | 개발 토큰/회 | 시험 토큰/회 | 개발 대기 포함 요청시간 합/회 (초) |',
           '|---|---|---:|---:|---:|---|---:|---:|---:|']
    for name in by_tokens:
        a=agg[name]
        show=lambda vs:' / '.join(map(str,vs))
        lines.append(f"| {name} | {show(a['scores'])} | {a['percent']:.1f}% | {a['gains']} / {a['losses']} | {a['change_runs']} | {show(a['dev'])} | {a['dev_tokens_mean']:,} | {a['test_tokens_mean']:,} | {a['dev_seconds_mean']:,.1f} |")
    totals=Counter(strata.values())
    lines+=['','## 사례별 비교','',
            '| 방법 | 명확한 차이 | 근소한 차이 | 전문가 동점 | RSI 대비 더 맞힘 / 더 틀림 | 기준선 대비 평균 차이의 95% 구간 (%p) |',
            '|---|---:|---:|---:|---:|---:|']
    for name in by_tokens:
        a=agg[name]
        strata_scores=[str(a['strata'][k])+'/'+str(totals[k]*3) for k in ('clear','close','tie')]
        d=[r['changes'][k]-s['changes'][k] for r,s in zip(results[name],results['RSI v1']) for k in people]
        lines.append('| '+' | '.join([name,*strata_scores,f'{d.count(1)} / {d.count(-1)}',
                                     ' ~ '.join(map(str,a['paired_delta_ci_pp']))])+' |')
    lines+=['','## RSI v1에서 판정이 달라진 기사','',
            '| 반복 | SummEval 기사 ID | 유형 | 전문가 | 초기 판정 | 수정 후 |',
            '|---|---|---|---|---|---|']
    for row in (r for r in runs if r['arm']=='RSI v1'):
        for k,pred in row['predictions'].items():
            old=base[row['rep']]['predictions'][k]
            if pred!=old:
                lines.append(f"| {row['rep']} | {k} | {strata[k]} | {people[k]} | {old} | {pred} |")
    lines+=['','## 실험 범위','',
        '- 과제는 공개 SummEval 기사마다 요약 두 개의 사실 일관성을 비교해 왼쪽, 오른쪽 또는 동점을 고르는 것이다. 전문가 3명의 consistency 점수 합으로 정답을 정했다. 사전에 제외한 기존 공급자 차단 기사 2건을 뺀 개발 11건과 시험 15건을 사용했다. 이전 연구에도 사용한 시험 세트이므로 새 외부 검증 세트로 해석할 수 없다.',
        '- 매 반복은 초기 프롬프트와 같은 고정 진단 메모리에서 시작했다. 두 수정 대상은 사실 확인과 최종 판정 지침이다. 각 반복 안에서는 동일 요청 결과를 재사용했고 반복 간에는 Azure 호출을 새로 했다. 기사 최대 3건을 묶어 동일 순서로 평가했다. 판정 단계도 원문, 두 요약, 사실 확인 결과를 모두 받았다.',
        '- 기준선은 초기 지침을 그대로 사용했다. RSI v1은 사례별 패치 2개, 호환되는 개선안 병합, 개발 회귀 없는 순개선 채택을 적용한 축소 실험이다. 결합 RSI는 연구 가이드 다섯 기능을 함께 사용했다. 일반 가이드 조건은 오류 중심 사례 2개에 각각 후보 1개를 만들고 기존 정답을 모두 보존하며 더 많이 맞힌 후보를 채택했다. GEPA는 로컬 GEPA 커밋 `4ece9b5`의 원본 optimize 구현이 반성 미니배치와 후보 선택을 수행했으며 반복당 반성 호출을 최대 2회 허용했다.',
        '- GEPA 외 연구 10개의 비교 대상은 기존 저장소의 논문별 설계 가이드를 적용한 수정기다. 원 논문 전체 구현, MASS 가중치 학습, AutoMetrics 회귀, SIM의 장기 메모리 누적과 같은 고유 기능의 효과는 이 실험에서 측정하지 않았다. RSI도 제품의 전체 워크플로 실행과 구분한다.',
        '- 모든 조건의 프롬프트를 개발 단계에서 동결한 후 시험 단계로 넘어갔다. 시험 전문가 판정은 로컬 대조에만 사용했다. 개선/회귀는 동일 반복·동일 기사에서 기준선 대비 바뀐 정오를 합산했다. 수정 채택 0회는 세 번 모두 초기 프롬프트가 선택된 경우다.',
        '- 개발·시험 토큰과 요청시간은 조건을 단독 운용한다고 보고 공통 요청을 각 조건에 포함했다. 요청시간에는 공용 12개 동시 실행 슬롯의 대기시간이 들어가며 병렬 요청들의 대기가 중복 합산된다. 이 값으로 방법 간 속도를 비교할 수 없다. 비교 표에서 개발 기준선 비용은 개발 진단 11건을 채점한 비용이다. 시험만 운영한다면 이 비용은 들지 않는다.',
        '- 같은 15개 기사를 세 번 사용했으므로 독립 시험 사례는 15개다. results.json에는 기사 단위로 세 반복을 묶은 기준선 대비 차이의 탐색적 95% 부트스트랩 구간, 난이도별 정답, 반복별 후보 채택·판정·사용량이 들어 있다. 13개 조건의 다중 비교에 대한 보정은 적용하지 않았다.',
        '','## 재현','',
        '상위 연구 작업공간의 Azure 설정, 로컬 GEPA 소스, 공개 SummEval JSONL과 RSI Python 환경을 사용한다. 아래 명령은 작업공간 루트에서 실행한다. 새 실험마다 새 작업 디렉터리를 사용한다.','',
        '```sh','B=rsi-v1/benchmarks/optimizer-comparison','D=$(mktemp -d)',
        'rsi/.venv/bin/python "$B/prepare.py" "$D/data"',
        'rsi/.venv/bin/python "$B/run.py" --work "$D/run" --data "$D/data" --memory "$B/memory.json"',
        'rsi/.venv/bin/python "$B/report.py" "$D/run" "$D/report"','```','']
    (dest/'report.md').write_text('\n'.join(lines))
    print(json.dumps(summary,ensure_ascii=False))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('work',type=Path)
    p.add_argument('dest',type=Path)
    args=p.parse_args()
    generate(args.work,args.dest)
