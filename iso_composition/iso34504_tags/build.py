"""Parse iso34504_tags_outline.txt into iso34504_tags.json (nested tree) and iso34504_tags.csv (one row per tag)."""
import csv, json, re
rows, stack, tree = [], [], []
for line in open('iso34504_tags_outline.txt'):
    if not line.strip() or line.startswith('#'):
        continue
    lvl = (len(line) - len(line.lstrip(' '))) // 2
    name = line.strip(); mod = name.startswith('~ ')
    name = name[2:] if mod else name
    m = re.search(r'\s*\[(4\.[\d.]+)\]$', name); clause = m.group(1) if m else ''
    name = name[:m.start()] if m else name
    node = dict(tag=name, clause=clause, children=[]) if not mod else dict(tag=name, modifier=True)
    stack = stack[:lvl]
    parent = stack[-1] if stack else None
    if mod:
        parent.setdefault('modifiers', []).append(name)
    else:
        (parent['children'] if parent else tree).append(node); stack.append(node)
    path = [s['tag'] for s in stack] if not mod else [s['tag'] for s in stack] + ['(each child) ' + name]
    cl = next((s['clause'] for s in reversed(stack) if s.get('clause')), '')
    rows.append(dict(group=path[0], category=path[1] if len(path) > 1 else '', level=len(path), tag=name,
                     path=' > '.join(path), clause=cl, kind='modifier of each child' if mod else 'tag'))
json.dump(tree, open('iso34504_tags.json', 'w'), indent=1, ensure_ascii=False)
with open('iso34504_tags.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
leaf = [r for r in rows if r['kind'] == 'tag' and not any(o['path'].startswith(r['path'] + ' > ') for o in rows)]
print('rows', len(rows), 'tags', sum(r['kind'] == 'tag' for r in rows), 'modifiers', sum(r['kind'] != 'tag' for r in rows), 'leaf tags', len(leaf))
from collections import Counter
print(Counter(r['group'] for r in rows if r['kind'] == 'tag'))
