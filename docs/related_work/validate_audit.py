"""Structural checks only; scientific claims require independent source review."""
from pathlib import Path
import re

root = Path(__file__).parent
required = ['CONTRIBUTION_VS_PRIOR_20261210.md', 'group_A_internal_signals.md',
            'group_B_partition_stitching.md', 'group_C_kf_recognition.md',
            'group_D_kv_streaming_intervention.md', 'T15_FOLLOWUP_20261211.md']
for name in required:
    text = (root / name).read_text(encoding='utf-8')
    assert len(text) > 500, name
    assert re.search(r'https?://|\b\d{4}\.\d{4,5}\b', text), f'No source URL or arXiv ID: {name}'
def validate_comparison_sections(main):
    start = main.index('## 1.')
    end = main.index('## 2.', start)
    body = main[start:end]
    sections = re.split(r'^### ', body, flags=re.MULTILINE)[1:]
    mapping = {}
    for section in sections:
        heading, content = section.split('\n', 1)
        claims = re.findall(r'\b[123]-[a-e]\b', heading)
        assert len(content.strip()) > 60, f'Empty comparison: {heading}'
        for claim in claims: mapping[claim] = content
    for claim in ['1-a', '1-b', '1-c', '2-a', '2-b', '2-c', '2-d', '3-a', '3-b', '3-c', '3-d', '3-e']:
        assert claim in mapping, f'Missing comparison section: {claim}'


main = (root / required[0]).read_text(encoding='utf-8')
validate_comparison_sections(main)
try:
    validate_comparison_sections(main.split('## 1.')[0] + '## 1.\n## 2.\n')
except (AssertionError, ValueError):
    pass
else:
    raise AssertionError('Validator accepted missing comparison body')
followup = (root / required[-1]).read_text(encoding='utf-8')
for term in ['2605.09644', '2511.19031', '2608.26868', '미확인', '전수 부재']:
    assert term in followup, term
print('PASS: six audit documents, twelve claim mappings, sources and limitations present; content review still required.')
