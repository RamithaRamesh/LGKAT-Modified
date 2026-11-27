# Prints a comparison table of all experiments.   python compare.py book
import glob, sys, os

dataset = sys.argv[1] if len(sys.argv) > 1 else 'book'


def last(lines, key):
    v = [l for l in lines if l.startswith(key)]
    return v[-1] if v else ''


def first_num(s):
    try:
        return float(s.split(':')[1].split('+')[0])
    except Exception:
        return float('nan')


def nth(s, i):
    try:
        return float(s.split(':')[1].split()[i].split('+')[0])
    except Exception:
        return float('nan')


rows = []
for f in sorted(glob.glob('../result/*_%s_*.txt' % dataset)):
    b = os.path.basename(f)
    if any(x in b for x in ['_topk_', '_ctr_', 'train_loss', 'extra', 'explain']):
        continue
    L = [l.strip() for l in open(f)]
    prefix = b.split('_%s_' % dataset)[0]                       # "<tag>_<model_type>"
    ex = '../result/%s_%s_extra.txt' % (prefix, dataset)
    cold = open(ex).read().strip().split('\n')[-1] if os.path.exists(ex) else ''
    rows.append((prefix,
                 first_num(last(L, 'average auc')), first_num(last(L, 'average f1')),
                 nth(last(L, 'average recall'), 3), nth(last(L, 'average recall'), 4), cold))

print('%-28s %-8s %-8s %-8s %-8s  %s' % ('experiment', 'AUC', 'F1', 'R@10', 'R@20', 'cold/warm/fusion'))
for r in rows:
    print('%-28s %-8.4f %-8.4f %-8.4f %-8.4f  %s' % r)