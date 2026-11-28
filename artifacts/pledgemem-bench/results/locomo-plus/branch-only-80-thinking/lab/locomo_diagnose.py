"""Count disjoint failure patterns on paired Diary and dual answers."""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import json


def diagnosis(grades):
    tasks = defaultdict(dict)
    for row in grades:
        tasks[row['task']][row['arm']] = row
    output = {}
    for suite in ('original','plus'):
        counts = Counter()
        examples = defaultdict(list)
        paired = Counter()
        for task, arms in tasks.items():
            if 'pledgemem_dual' not in arms or 'pledgemem_diary' not in arms:
                continue
            dual = arms['pledgemem_dual']
            if dual['suite'] != suite:
                continue
            diary = arms['pledgemem_diary']
            delta = dual['score'] - diary['score']
            paired['higher' if delta > 0 else 'lower' if delta < 0 else 'equal'] += 1
            if dual['score'] == 1:
                continue
            if dual['status'] != 'answered':
                reason = 'Main answer failed'
            elif dual['branchStatus'] != 'answered':
                reason = 'Branch unavailable and main score below one'
            elif not dual['evidence'] or dual['category'] == 5:
                reason = 'Unannotated or adversarial question'
            elif dual['allAnnotatedTurnsDelivered']:
                reason = 'All tagged turns delivered and score below one'
            elif dual['deliveredEvidence']:
                reason = 'Partial tagged evidence delivered'
            elif not dual['windowEvidence']:
                reason = 'No tagged source in candidate window'
            elif dual['verifier'] == 'rejected':
                reason = 'Verifier rejected proposal with a tagged source in window'
            else:
                reason = 'Candidate window contained tagged evidence absent from handoff'
            counts[reason] += 1
            if len(examples[reason]) < 5:
                examples[reason].append(task)
        output[suite] = {'pairedScoreComparison': dict(paired), 'belowFullCredit':dict(counts.most_common()),'exampleTasks':dict(examples)}
    return output


def snapshot(work):
    grades = [json.loads(p.read_text()) for p in (work/'grades').glob('*.json')]
    traces = Counter()
    n = 0
    for p in (work/'predictions').glob('*-pledgemem_dual.json'):
        row = json.loads(p.read_text())
        branch = next((c.get('branch',{}) for c in row['calls'] if c['tool']=='context_branch'),{})
        traces[branch.get('status','no handoff')] += 1
        n += 1
    result = {'dualPredictions':n,'branchStatus':dict(traces),'graded':len(grades),
              'plusAwaitingJudge':len(list((work/'predictions').glob('plus-*.json')))-sum(r['suite']=='plus' for r in grades),
              'diagnosis':diagnosis(grades)}
    path = work/'diagnosis-progress.json'
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(result,indent=2)+'\n')
    tmp.replace(path)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work',type=Path)
    snapshot(parser.parse_args().work)
