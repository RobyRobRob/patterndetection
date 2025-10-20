import numpy as np

def set_colors(samples, cluster):
    samples = np.array(samples, dtype=float).reshape(-1, 3)
    cluster = np.array(cluster, dtype=float).reshape(-1, 3)
    color = np.zeros(len(samples), dtype=int)
    for i in range(len(samples)):
        distance = np.zeros(len(cluster))
        for j in range(len(cluster)):
            diff = samples[i] - cluster[j]
            distance[j] = diff[0]**2 + diff[1]**2 + diff[2]**2
        color[i] = np.argmin(distance)
    return color