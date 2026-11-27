# (ext4) Build LLM/text-encoder item vectors, aligned with the new item index.
#   pip install sentence-transformers
#   python llm_embed.py book        (also: movie | music)
import sys, csv
import numpy as np
from sentence_transformers import SentenceTransformer

ds = sys.argv[1]
root = '../data/' + ds + '/'


def load_text():
    t = {}
    if ds == 'book':
        with open(root + 'BX-Book-Ratings.csv', encoding='latin-1') as f:
            for row in csv.reader(f, delimiter=';', quotechar='"'):
                if len(row) >= 5:
                    t[row[0]] = 'Book: %s by %s, published by %s (%s)' % (row[1], row[2], row[4], row[3])
    elif ds == 'movie':
        with open(root + 'movies.csv', encoding='utf-8') as f:
            for row in csv.reader(f):
                if len(row) >= 3:
                    t[row[0]] = 'Movie: %s. Genres: %s' % (row[1], row[2].replace('|', ', '))
    elif ds == 'music':
        for line in open(root + 'artists.dat', encoding='utf-8').readlines()[1:]:
            a = line.strip().split('\t')
            if len(a) >= 2:
                t[a[0]] = 'Music artist: ' + a[1]
    return t


text = load_text()
texts = []
# line order of item_index2entity_id.txt == new item index (see preprocess.py)
for line in open(root + 'item_index2entity_id.txt', encoding='utf-8'):
    old = line.strip().split('\t')[0]
    texts.append(text.get(old, 'unknown item'))
print('items:', len(texts), ' with text:', sum(x != 'unknown item' for x in texts))

# Optional upgrade: have an LLM write a 1-2 sentence description per item, put it in `texts`, embed the same way.
model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
emb = model.encode(texts, batch_size=128, show_progress_bar=True, normalize_embeddings=True).astype(np.float32)
np.save(root + 'llm_item_emb.npy', emb)
print('saved', emb.shape)