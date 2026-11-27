import argparse
import numpy as np
from time import time
from data_loader import load_data
from train_n_runs import train_n_runs

np.random.seed(555)


parser = argparse.ArgumentParser()

# ---------------------------------------------------------------------------
# Dataset presets. BOOK is active. To switch, edit the defaults below to the
# values listed for movie / music (or just pass them on the command line).
#
# movie: --dataset movie --neighbor_sample_size 4 --dim 32 --n_iter 2 --batch_size 65536
#        --l2_weight 1e-7 --lr 2e-2 --n_epochs 15 --layer_size [32,32]
# music: --dataset music --neighbor_sample_size 8 --dim 16 --n_iter 1 --batch_size 128
#        --l2_weight 1e-4 --lr 5e-4 --n_epochs 2 --layer_size [16,16]
# ---------------------------------------------------------------------------

# book
parser.add_argument('--dataset', type=str, default='book', help='which dataset to use')
parser.add_argument('--aggregator', type=str, default='sum', help='which aggregator to use')
parser.add_argument('--n_epochs', type=int, default=5, help='the number of epochs')
parser.add_argument('--neighbor_sample_size', type=int, default=8, help='the number of neighbors to be sampled')
parser.add_argument('--dim', type=int, default=64, help='dimension of user and entity embeddings')
parser.add_argument('--n_iter', type=int, default=3, help='number of iterations when computing entity representation')
parser.add_argument('--batch_size', type=int, default=256, help='batch size')
parser.add_argument('--l2_weight', type=float, default=2e-5, help='weight of l2 regularization')
parser.add_argument('--ls_weight', type=float, default=0, help='weight of LS regularization')
parser.add_argument('--lr', type=float, default=2e-4, help='learning rate')
parser.add_argument('--ratio', type=float, default=1, help='size of training dataset')

# NGCF / LightGCN
parser.add_argument('--layer_size', nargs='?', default='[64,64]', help='Output sizes of every layer')
parser.add_argument('--adj_type', nargs='?', default='norm', help='Type of the adjacency (laplacian) matrix from {plain, norm, mean}.')
parser.add_argument('--alg_type', nargs='?', default='ngcf', help='Type of the graph convolutional layer from {ngcf, lightgcn}.')
parser.add_argument('--node_dropout_flag', type=int, default=0, help='0: Disable node dropout, 1: Activate node dropout')
parser.add_argument('--node_dropout', nargs='?', default='[0.1, 0.1]',
                    help='Keep probability w.r.t. node dropout (i.e., 1-dropout_ratio) for each deep layer. 1: no dropout.')
parser.add_argument('--mess_dropout', nargs='?', default='[0.1, 0.1]',
                    help='Keep probability w.r.t. message dropout (i.e., 1-dropout_ratio) for each deep layer. 1: no dropout.')

parser.add_argument('--model_type', nargs='?', default='KGCN', help='{KGCN, KGCN_NGCF, KGCN_LightGCN, NGCF, LightGCN}.')
parser.add_argument('--att', nargs='?', default='u_r', help='{avg, u_r, u_r_mlp, ...}.')  # attention types
parser.add_argument('--smoothing_steps', type=int, default=1, help='k of A^k in gcn layer.')
parser.add_argument('--runs', type=int, default=1, help='the number of runs')
parser.add_argument('--gpu_id', type=int, default=0, help='gpu id')

# Methods for combining item embeddings from KGCN and CF.
# baseline: weighted_avg, gcn, graphsage, bi.   (ext2) gate, ugate, learn_alpha.
parser.add_argument('--agg_type', nargs='?', default='weighted_avg',
                    help='{weighted_avg, gcn, graphsage, bi, gate, ugate, learn_alpha}.')

# hyperparameter for weighted average
# alpha = 0: item embedding from KGCN only (user embedding from CF)
# alpha = 1: both user and item embedding from CF
# alpha = 0.5: average of item embeddings from CF and KGCN
parser.add_argument('--alpha', type=float, default=0,
                    help='hyperparameter for balancing item embeddings from KGCN and CF')

parser.add_argument('--pretrain', type=int, default=0, help='0: no pretrain, 1: pretraining from kgcn.')
parser.add_argument('--logging', nargs='?', default='save', help='{save, ctr, topk}.')
parser.add_argument('--seed', type=int, default=555, help='random seed')

# ============================ extensions ===================================
parser.add_argument('--tag', type=str, default='base', help='experiment name, used in result file names')
# ext1: cross-view contrastive learning
parser.add_argument('--cl_weight', type=float, default=0.0, help='cross-view contrastive loss weight (0 = off)')
parser.add_argument('--cl_temp', type=float, default=0.2, help='InfoNCE temperature')
# ext3: KG noise robustness
parser.add_argument('--kg_noise', type=float, default=0.0, help='fraction of KG triples whose tail is randomised')
parser.add_argument('--robust', type=int, default=0, help='1: TransE trust-weighted KG aggregation')
parser.add_argument('--robust_temp', type=float, default=1.0, help='temperature of the trust softmax')
parser.add_argument('--kg_weight', type=float, default=0.0, help='TransE margin loss weight (0 = off)')
parser.add_argument('--kg_margin', type=float, default=1.0, help='TransE margin')
# ext4: LLM cold-start item vectors
parser.add_argument('--llm_emb', type=str, default='', help='path to .npy item text embeddings')
parser.add_argument('--llm_weight', type=float, default=1.0, help='scale of the projected LLM vector')
parser.add_argument('--item_drop', type=float, default=0.0, help='prob. of zeroing the CF item embedding in training')
parser.add_argument('--cold_k', type=int, default=5, help='items with <= k train positives are "cold"')
# ext5: explainability
parser.add_argument('--explain', type=int, default=0, help='1: run explanation extraction + evaluation after training')

parser.add_argument(
    '--params',
    nargs='?',
    default='[\'tag\',\'dataset\',\'aggregator\',\'n_epochs\',\'neighbor_sample_size\','
            '\'dim\',\'n_iter\',\'batch_size\',\'l2_weight\',\'ls_weight\',\'lr\','
            '\'ratio\',\'layer_size\',\'adj_type\',\'alg_type\',\'node_dropout_flag\','
            '\'node_dropout\',\'mess_dropout\',\'model_type\',\'att\',\'agg_type\','
            '\'alpha\',\'smoothing_steps\',\'runs\',\'logging\',\'pretrain\','
            '\'cl_weight\',\'cl_temp\',\'kg_noise\',\'robust\',\'robust_temp\','
            '\'kg_weight\',\'llm_emb\',\'llm_weight\',\'item_drop\',\'cold_k\']',
    help='parameters written to the result logs')

show_loss = False
show_time = False
show_topk = True
show_ctr = True

t = time()

args = parser.parse_args()
data = load_data(args)


def train_case_study(args, data, show_loss, show_topk, show_ctr):
    pass


if args.logging == 'save':
    train_n_runs(args, data, show_loss, show_topk, show_ctr)
else:
    train_case_study(args, data, show_loss, show_topk, show_ctr)

if show_time:
    print('time used: %d s' % (time() - t))