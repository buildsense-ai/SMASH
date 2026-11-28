"""Run the PledgeMem finite-bound fixtures and retain the Go JSON event stream."""
import argparse
import json
import os
from pathlib import Path
import subprocess


TESTS = (
    'TestAgentKnowledgeGraphFiftyFiveDayCorrectionClosurePostgres',
    'TestAgentKnowledgeWithdrawalThroughKnowledgeLineagePG',
    'TestAgentKnowledgeGraphHTTPAuthorizationAndBudget',
    'TestScopedReaderEventBudget',
    'TestExecutionGraphCheckpointEpochPG',
    'TestReadRuntimeEventsBoundsMalformedAndTruncatedRecords',
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pledgemem', type=Path, help='PledgeMem checkout containing the fixtures')
    parser.add_argument('output', type=Path, help='new run directory')
    args = parser.parse_args()
    if not os.environ.get('PLEDGEMEM_PG_TEST_DSN'):
        parser.error('set PLEDGEMEM_PG_TEST_DSN to a UTF-8 test database')
    args.output.mkdir(parents=True, exist_ok=False)
    path = args.output / 'events.jsonl'
    with path.open('w') as log:
        result = subprocess.run(['go', 'test', '-json', '-count=1', '-run',
                                 '^(' + '|'.join(TESTS) + ')$', './internal/store',
                                 './internal/executiongraph', './internal/service', './internal/httpapi'], cwd=args.pledgemem, stdout=log)
    if result.returncode:
        raise SystemExit(f'go test failed; see {path}')
    with path.open() as log:
        passed = {event.get('Test') for event in map(json.loads, log) if event['Action'] == 'pass'}
    missing = set(TESTS) - passed
    if missing:
        raise SystemExit('Missing passing fixtures: ' + ', '.join(sorted(missing)))
    print(path)


if __name__ == '__main__':
    main()
