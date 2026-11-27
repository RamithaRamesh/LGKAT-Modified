"""(ext5) Explainability: extract attention-based KG evidence and evaluate its faithfulness.

Evidence for a (user, item) pair = the top-k 1-hop KG neighbours of the item with the highest
user-conditioned attention weight (model.nb_att).

Metrics (attention evidence vs. random neighbours):
  grounded@k      fraction of evidence entities that are (or are linked to) an item in the user's history
  comprehensive.  score drop when the evidence neighbours are removed      (higher = more faithful)
  sufficiency     score drop when ONLY the evidence neighbours are kept    (lower  = more faithful)
"""
import numpy as np
from collections import defaultdict


def explain_eval(args, sess, model, train_data, test_data, adj_entity, get_feed_dict,
                 topk=3, n_batches=20, seed=0):
    rng = np.random.RandomState(seed)
    B, n = args.batch_size, args.neighbor_sample_size
    topk = min(topk, n)

    hist_items = defaultdict(set)
    for u, i, l in train_data:
        if l == 1:
            hist_items[int(u)].add(int(i))
    cache = {}

    def hist_map(u):
        """entity -> a history item of user u that is that entity or is directly linked to it"""
        if u not in cache:
            m = {}
            for j in hist_items.get(u, []):
                m.setdefault(j, j)
                for e in adj_entity[j].tolist():
                    m.setdefault(e, j)
            cache[u] = m
        return cache[u]

    pos = test_data[test_data[:, 2] == 1]
    pos = pos[rng.permutation(len(pos))]
    n_batches = min(n_batches, len(pos) // B)
    if n_batches == 0:
        print('explain: not enough positive test pairs for one batch, skipping')
        return
    S = defaultdict(list)
    lines = []

    for b in range(n_batches):
        batch = pos[b * B:(b + 1) * B]
        feed = get_feed_dict(args, model, batch, 0, B, flag=False)
        s_full, att, ents, rels = sess.run(
            [model.scores_normalized, model.nb_att, model.nb_entities, model.nb_relations], feed)
        top_idx = np.argsort(-att, axis=1)[:, :topk]
        rand_idx = np.stack([rng.choice(n, topk, replace=False) for _ in range(B)])

        def score_with(keep):
            f = dict(feed)
            f[model.nb_keep] = keep.astype(np.float32)
            return sess.run(model.scores_normalized, f)

        rm_top, rm_rand = np.ones((B, n)), np.ones((B, n))
        only_top, only_rand = np.zeros((B, n)), np.zeros((B, n))
        np.put_along_axis(rm_top, top_idx, 0, axis=1)
        np.put_along_axis(rm_rand, rand_idx, 0, axis=1)
        np.put_along_axis(only_top, top_idx, 1, axis=1)
        np.put_along_axis(only_rand, rand_idx, 1, axis=1)

        S['comp_top'] += (s_full - score_with(rm_top)).tolist()
        S['comp_rand'] += (s_full - score_with(rm_rand)).tolist()
        S['suff_top'] += (s_full - score_with(only_top)).tolist()
        S['suff_rand'] += (s_full - score_with(only_rand)).tolist()

        for r in range(B):
            u = int(batch[r, 0])
            H = hist_map(u)
            S['ground_top'].append(np.mean([int(e) in H for e in ents[r, top_idx[r]]]))
            S['ground_rand'].append(np.mean([int(e) in H for e in ents[r, rand_idx[r]]]))
            if b == 0 and r < 10:
                ev = []
                for k in top_idx[r]:
                    e = int(ents[r, k])
                    ev.append('(item %d) -rel %d-> entity %d [att=%.3f]%s' % (
                        batch[r, 1], rels[r, k], e, att[r, k],
                        ' ; shared with your history item %d' % H[e] if e in H else ''))
                lines.append('user %d, item %d, score %.3f:\n   ' % (u, batch[r, 1], s_full[r]) + '\n   '.join(ev))

    res = {k: float(np.mean(v)) for k, v in S.items()}
    summary = ('EXPLANATION METRICS (top-%d evidence, %d pairs)\n'
               'grounded@k   attention %.3f | random %.3f   (higher = evidence links to the user history)\n'
               'comprehens.  attention %.4f | random %.4f   (score drop when evidence removed; higher = more faithful)\n'
               'sufficiency  attention %.4f | random %.4f   (score drop when ONLY evidence kept; lower = more faithful)\n' % (
                   topk, n_batches * B, res['ground_top'], res['ground_rand'],
                   res['comp_top'], res['comp_rand'], res['suff_top'], res['suff_rand']))
    print(summary)
    with open('../result/{}_explain_{}_{}.txt'.format(args.tag, args.model_type, args.dataset), 'w') as f:
        f.write(summary + '\nSAMPLE EXPLANATIONS\n' + '\n'.join(lines) + '\n')