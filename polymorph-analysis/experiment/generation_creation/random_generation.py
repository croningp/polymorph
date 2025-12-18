import os
import json
import numpy as np

def make_generation(experiment):
    # setup dataset based in number of solvents, generation size and reaction volume
    alpha = [1 for _ in experiment['solvents']] 
    distribution = np.random.dirichlet(alpha, experiment['gen_size'])*experiment['volume']
    generation = []
    
    for item in distribution:
        xp = {s:v for s,v in zip(experiment['solvents'], item)}
        # xp['organic'] = experiment['organic']
        generation.append(xp)
    np.random.shuffle(generation)
    generation = {f"xp_{i+1}": exp for i, exp in enumerate(generation)}
    return generation

