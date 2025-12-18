import json
import os
from scipy.stats import multivariate_normal
import torch

import botorch_tools as btools
from botorch import fit_gpytorch_model
from botorch.acquisition.active_learning import qNegIntegratedPosteriorVariance
from botorch.acquisition.objective import ScalarizedObjective
from botorch.models.gp_regression import SingleTaskGP
from botorch.models.transforms.outcome import Standardize
from botorch.optim.optimize import optimize_acqf
from botorch.sampling.samplers import SobolQMCNormalSampler
from botorch.utils.transforms import unnormalize
from botorch.utils.sampling import sample_simplex
from botorch.test_functions.base import MultiObjectiveTestProblem

from gpytorch.mlls.exact_marginal_log_likelihood import ExactMarginalLogLikelihood

import numpy as np
import torch
import matplotlib.pyplot as plt
import itertools
import numpy as np
import data_tools as dtools
def create_mesh(resolution, dimensions=3):

    linspaces = [np.linspace(0, 1, resolution) for _ in range(dimensions)]
    whole_space = np.array(np.meshgrid(*linspaces)).T
    allowed_indexes = np.array(np.argwhere(np.sum(whole_space, axis=dimensions) == 1))
    mesh = np.empty((0, dimensions))
    for idx in allowed_indexes:
        mesh = np.append(mesh, [whole_space[tuple(idx)]], axis=0)
    return mesh


tkwargs = {
    "dtype": torch.double,
    "device": torch.device("cuda" if torch.cuda.is_available() else "cpu"),
}

root_dir = r'U:\Chemobot\Polymorph\ROY-220503-Y'
# resultsPath = os.path.join(root_dir, 'results.json')
# reactionsPath = os.path.join(root_dir, 'dataset.json')


# # with open(resultsPath, 'r') as f:
# #     results = json.load(f)

# # with open(reactionsPath, 'r') as f:
# #     reactions = json.load(f)

configfile = os.path.join(root_dir, 'exp_config.json')
config = json.load(open(configfile, 'r'))

datasetfile = os.path.join(root_dir, 'dataset.json')
input_dataset = json.load(open(datasetfile, 'r'))

scores_path = os.path.join(root_dir, 'results.json')
scores_dataset = json.load(open(scores_path, 'r'))

generations = [0,1,2]
reactions = dtools.unpack_experiment(input_dataset, generations=generations)
results = dtools.unpack_experiment(scores_dataset, generations=generations)
mesh = create_mesh(10, dimensions=4)

model =  btools.init_model(reactions, results)
posterior = model.posterior(torch.Tensor(reactions).to(device=tkwargs['device']))
likelihood = posterior.mean.cpu().detach().numpy().T


# allScores  = []
# allPoints  = []
# for genName in list(results)[1:2]:
#     genNum = int(genName.split('_')[1])
#     cumulativeReactions = list(results)[:genNum]
#     reactionPoints = []
#     reactionScores = []
#     for cR in cumulativeReactions:
#         for r in reactions[cR]:
#             reactionPoints.append([v for v in  reactions[cR][r].values()])
#     allPoints.append(reactionPoints)

#     for cR in cumulativeReactions:
#         for r in results[cR]:
#             reactionScores.append([v for v in  results[cR][r].values()])
#     allScores.append(reactionScores)

# allScores = np.array(allScores)
# allPoints = np.array(allPoints)
# print(allPoints)
# model = SingleTaskGP(allPoints, allScores)

# mll = ExactMarginalLogLikelihood(model.likelihood, model)
# fit_gpytorch_model(mll)





# print(mesh)