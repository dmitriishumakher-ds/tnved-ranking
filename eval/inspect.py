import json, sys
d = {json.loads(l)['declaration_id']: json.loads(l) for l in open('data/declarations.jsonl')}
r = {json.loads(l)['regulation_id']: json.loads(l) for l in open('data/regulations.jsonl')}
for line in open('eval/dev_labels.tsv', encoding='utf-8'):
    line = line.strip()
    if not line or line.startswith('#'):
        continue
    did, rid, conf, why = line.split('\t')
    if sys.argv[1:] and did not in sys.argv[1:]:
        continue
    x, y = d[did], r[rid]
    print('=' * 90)
    print(f'{did}  [{conf}]')
    print('  ТОВАР:', x['G31_1'])
    print('  ДОП:  ', x['desc_extention'])
    print(f'  МЕТКА: {rid}  {y["code"]}')
    print('  КОД:  ', y['description'][:350])
    print('  ПОЧЕМУ:', why)
