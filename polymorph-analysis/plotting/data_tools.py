
import numpy as np


from scipy.stats import multivariate_normal


def get_generations(dataset, generations):
    if generations is None:
        generations = [int(i) for i in range(len(dataset.keys()))]

    return generations

def unpack_experiment(dataset, generations= None):
    generations = get_generations(dataset, generations)
    res = []

    for idx, gen_dict in enumerate(dataset.values()):   # iterate reactions
        if idx in generations:
            for k, exp in gen_dict.items():
                res.append(np.array(list(exp.values())))
    return np.array(res)

def unpack_generation(dataset, config):
    res = []
    for exp in dataset.values():
        res.append(list(exp.values()))
    res = np.array(res)
    res = normalize_to_one(res)
    return res

def normalize_to_one(x):
    sum_x = np.sum(x.copy(), axis=1).reshape(x.shape[0], 1)
    new_x = x /sum_x
    return new_x

def get_simulated_surfaces(mesh, phases):
    surfaces = {}
    for k, phase_data in phases.items():
        mean, cov = np.array(phase_data['mean']),  np.array(phase_data['cov'])
        probabilities = multivariate_normal.pdf(mesh, mean=mean, cov=cov)   
        surfaces[k] = -probabilities
    return surfaces