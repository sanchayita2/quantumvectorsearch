import faiss
import numpy as np
import pickle

embeddings=np.load(".save/embeddings.npy")

ncentroids = 30
niter = 50

d = embeddings.shape[1]
kmeans = faiss.Kmeans(d, ncentroids, niter=niter, verbose=True, spherical=True)
kmeans.train(embeddings)

centroids = kmeans.centroids
np.save(".save/centroids.npy", centroids)

D, I = kmeans.index.search(embeddings, 1)

ivf = {}

for idx, cluster in enumerate(I.flatten()):
    ivf.setdefault(cluster, []).append(idx)

with open('.save/ivf.pkl', 'wb') as file:
    pickle.dump(ivf, file)