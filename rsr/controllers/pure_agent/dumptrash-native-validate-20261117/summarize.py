from collections import Counter
import json
from pathlib import Path
root=Path('/opt/zetta-rsr/code/rax/runtime'); dest=Path('/opt/zetta-rsr/code/rax/artifacts/dumptrash-native-validate-20261117')
summary=[]
for d in sorted(root.glob('dt-native-1117-*')):
 w=d/'agent-workspace'; index=w/'runtime/interaction.jsonl'; scorer=sorted((w/'output').glob('*-physical.json'))
 if not index.exists() or not scorer: continue
 events=[json.loads(line) for line in index.read_text().splitlines()]
 audited=Counter(x['tool'] for x in events if x['event'] in ('action','archive_read'))
 logs=sorted((w/'output').glob('controller-local-*.log'))
 report=[json.loads(x) for log in logs for x in log.read_text().splitlines() if x.startswith('{')]
 g=[x for x in report if x.get('stage')=='semantic']; last=[x for x in report if x.get('stage') in ('complete','needs_agent')][-1]
 inspection=json.loads(scorer[-1].read_text()); confirmed=sorted((w/'output').glob('*-contact.json')); contact=json.loads(confirmed[-1].read_text()) if confirmed else inspection; source=json.loads((w/'output/local-controller-source.json').read_text()); assert len(source)==1
 with (d/'mcp.jsonl').open() as audit:
  gemini_attempts=sum(x.get('event')=='mcp_request' and x.get('tool')=='gemini_generate' for x in map(json.loads,audit))
 summary.append({'trial':d.name,'container':inspection['layout'],'steps':inspection['steps'],'physical_count':inspection['deposited'],'physical_pass':inspection['physical_pass'],'contact_physical_count':contact['deposited'],'contact_physical_pass':contact['physical_pass'],'qualified_unattended':contact['physical_pass'] and last['stage']=='complete','evidence':str(scorer[-1]),'no_agent_actions':True,'controller':last,'sha256':next(iter(source.values())),'tool_counts':dict(audited),'controller_observations':sum(x.get('stage')=='observe' for x in report),'gemini_calls':len(g),'gemini_semantic_successes':sum(x['response']['ok'] for x in g),'gemini_attempts':gemini_attempts})
(dest/'RESULTS.json').write_text(json.dumps(summary,indent=2)+'\n')
for x in summary: print(x['trial'],x['physical_count'],x['steps'],x['gemini_calls'],x['tool_counts'])
