from sklearn.cluster import KMeans

def kmeans(c123_norm):
    h, w, _ = c123_norm.shape
    X = c123_norm.reshape(-1, 3)

    kmeans = KMeans(n_clusters=6, n_init=10, random_state=0)
    labels = kmeans.fit_predict(X)
    labels = labels.reshape(h, w)
    cntr = kmeans.cluster_centers_
    return labels, cntr