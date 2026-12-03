"""P6c C2 = 'perclass' (A63-P6c): the paper's "cluster the model's easy-to-learn biased features within each class" (Sec. III-A),
realised with the released pipeline: the same features (CLS token of encoder block 1, their `compute_instance_stat`), the same
K-means with PCA 256 (their `clustering.Kmeans`), but run separately within each class with K = 2 -> 4 pseudo-domains
(class 0 -> {0, 1}, class 1 -> {2, 3}); then their `reassign` (Hungarian match to the previous assignment) as in `domain_split`.
Signature = `domain_split`'s."""
import numpy as np
from torch.utils.data import DataLoader
from domainbed.clustering import clustering
from domainbed.clustering.domain_split import compute_instance_stat, reassign


def perclass_labels(features, labels, k_per_class=2, pca_dim=256):
    labels = np.asarray(labels).astype(int)
    out = np.zeros(len(labels), dtype=np.int64)
    for c in sorted(np.unique(labels)):
        idx = np.where(labels == c)[0]
        cm = clustering.__dict__['Kmeans'](k_per_class, pca_dim, False, False)
        cm.cluster(features[idx], verbose=False)
        for kk, members in enumerate(cm.images_lists):
            out[idx[np.asarray(members, dtype=int)]] = c * k_per_class + kk
    return out


def domain_split_per_class(dataset, model, device, cluster_before, filename, epoch, nmb_cluster=4, method='Kmeans', pca_dim=256,
                           batchsize=128, num_workers=4, whitening=False, L2norm=False, instance_stat=True, exp_name=None):
    assert nmb_cluster % 2 == 0
    dataset.set_transform('val')
    dl = DataLoader(dataset, batch_size=batchsize, shuffle=False, num_workers=num_workers)
    feats = compute_instance_stat(dl, model, len(dataset), device)
    lab = perclass_labels(feats, dataset.labels, nmb_cluster // 2, pca_dim)
    mapping = list(reassign(np.asarray(cluster_before).astype(int), lab))
    new = np.array([mapping.index(l) for l in lab], dtype=np.int64)
    if filename:
        with open(filename, 'a') as f:
            f.write(f'Epoch: {epoch}, per-class clustering sizes {np.bincount(new, minlength=nmb_cluster).tolist()}\n')
    dataset.set_transform(dataset.split)
    return new
