"""Rebuild exactly the 26 evaluated pairs from the local public SummEval corpus."""
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[2]/'autometrics/autometrics/dataset/datasets/summeval/model_annotations.aligned.paired.jsonl'

def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()

def main(destination):
    destination.mkdir(parents=True, exist_ok=True)
    split = json.loads((HERE/'split.json').read_text())
    ids = {r['id'] for r in split}
    pairs = defaultdict(dict)
    with SOURCE.open() as f:
        for line in f:
            row = json.loads(line)
            if row['id'] in ids:
                pairs[row['id']][digest(row['decoded'])] = row
    result = defaultdict(list)
    for item in split:
        left, right = [pairs[item['id']][item[side]] for side in ('L','R')]
        assert left['text']==right['text'] and digest(left['text'])==item['article']
        totals = [sum(a['consistency'] for a in r['expert_annotations']) for r in (left,right)]
        diff = totals[0]-totals[1]
        result[item['phase']].append({'id':item['id'], 'expected':'L' if diff>0 else 'R' if diff<0 else 'T',
            'stratum':'clear' if abs(diff)>=3 else 'close' if diff else 'tie',
            'input':{'article':left['text'],'L':left['decoded'],'R':right['decoded']}})
    for phase in ('dev','test'):
        (destination/(phase+'.json')).write_text(json.dumps(result[phase],ensure_ascii=False))
    (destination/'filtered.json').write_text('{}')

if __name__=='__main__':
    main(Path(sys.argv[1]))
