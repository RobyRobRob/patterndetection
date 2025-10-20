import numpy as np

# Matrix V (cluster centers)
def cluster_centers(distance, samples, number, weight):
    top = 0.0
    bot = 0.0
    for j in range(number):
        top += distance[j]**weight * samples[j]
    
    for j in range(number):
        bot += distance[j]**weight
    
    return top/bot

# Matrx U (membership) [Distance to all colors added together] return: float
def membership_matrix(j, samples, cluster, colors):
    distance = 0.0
    for k in range(colors):
        difference = samples[j] - cluster[k]
        dist_sq = np.sum(difference ** 2)
        if dist_sq == 0:
            dist_sq = 1e-8  # Schutz vor Division durch 0
        distance += 1.0 / dist_sq
    return float(1.0 / distance)


# objective function for clustering
def clustering(samples, cluster, colors, number, weight = 1 ):
    cluster = np.array(cluster, dtype=float)
    distance = np.zeros(number, dtype=float)
    difference = np.zeros(3, dtype=float)
    deviation = 0
    for i in range(colors):
        for j in range(number):
            # uij
            distance[j] = membership_matrix(j, samples, cluster, colors)    # summierte differenz zu allen clustern
            # ||xj - vi||^2
            difference = samples[j] - cluster[i]                     
            dist = np.sum(difference ** 2)
            # uij^m * ||xj - vi||^2
            deviation += (distance[j] ** weight)  * dist
            
        cluster[i] = cluster_centers(distance, samples, number, weight)
    return deviation, cluster


def optimizing(samples, colors, number, weight = 1, max = 4 ):
    cluster = [[1.0, 0.0, 0.0],[0.0, 1.0, 0.0],[0.0, 0.0, 1.0],[1.0, 1.0, 0.0],[1.0, 0.0, 1.0],[0.0, 1.0, 1.0],[0.0, 0.0, 0.0]]
    samples = np.array(samples, dtype=float).reshape(-1, 3)
    cluster = np.array(cluster, dtype=float).reshape(-1, 3)
    deviation, cluster = clustering(samples, cluster, colors, number, weight)
    for i in range(max):
        pre_deviation = deviation
        deviation, cluster = clustering(samples, cluster, colors, number, weight)
        if pre_deviation == deviation:
            break
    return cluster

# FCM Fuzzy C Means algorithm for color classification

# colors         = c         : amount of colors
# number         = n         : amount of samples
# weight         = m         : weighting exponent
# samples[j]     = x[j]      : sample [1.0, 0.0, 0.0]
# cluster[j]     = v[j]      : cluster centers
# distance[i][j] = u[i][j]   : degree distance between x[j] and to v[i]
# fuzzy[i][j]    = [u[i][j]] : fuzzy membership matrix

