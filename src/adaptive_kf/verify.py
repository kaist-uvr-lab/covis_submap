"""Run both owned suites and reject missing, skipped or expected-failure cases."""
from pathlib import Path
import pytest

FILES=('tests/unit/test_adaptive_kf.py','tests/unit/test_adaptive_kf_stream.py')

class Coverage:
    def __init__(self):
        self.counts={name:dict(collected=0,passed=0,skipped=0,failed=0) for name in FILES}

    def pytest_collection_modifyitems(self,items):
        for item in items:
            name=item.nodeid.split('::')[0].replace('\\','/')
            if name in self.counts:self.counts[name]['collected']+=1

    def pytest_runtest_logreport(self,report):
        name=report.nodeid.split('::')[0].replace('\\','/')
        if name not in self.counts:return
        counts=self.counts[name]
        if report.skipped or hasattr(report,'wasxfail'):counts['skipped']+=1
        elif report.failed:counts['failed']+=1
        elif report.when=='call' and report.passed:counts['passed']+=1

def main():
    root=Path(__file__).resolve().parents[2]
    if Path.cwd().resolve()!=root:raise SystemExit('verification cwd must be implementation root')
    coverage=Coverage()
    code=pytest.main([*FILES,'-q','-p','no:cacheprovider'],plugins=[coverage])
    print('F20 per-file verification:',coverage.counts)
    ok=all(c['collected']>0 and c['passed']==c['collected'] and c['skipped']==0 and c['failed']==0 for c in coverage.counts.values())
    return 0 if code==0 and ok else 1

if __name__=='__main__':raise SystemExit(main())
