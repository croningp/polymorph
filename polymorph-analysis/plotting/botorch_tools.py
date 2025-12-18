from scipy.stats import multivariate_normal
import torch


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

np.set_printoptions(precision=2, suppress=True)

tkwargs = {
    "dtype": torch.double,
    "device": torch.device("cuda" if torch.cuda.is_available() else "cpu"),
}

DEFAULT_POLYMORPH_INDEX = 0
DEFAULT_PLOT_TYPE = 'mean'
DEFAULT_SOLVENT_INDICES = [0,1,2]
DEFAULT_UPPER_LIMIT = 1
DEFAULT_LOWER_LIMIT = 0
DEFAULT_RESOLUTION = 10

def init_model(X, Y):

    model = SingleTaskGP(X, Y, outcome_transform=Standardize(m=Y.shape[-1]))
    mll = ExactMarginalLogLikelihood(model.likelihood, model)
    fit_gpytorch_model(mll)
    return model


def load_model_params(reactions, results, mesh, config=None):

    X = torch.Tensor(reactions).to(device=tkwargs['device'], dtype=torch.float64)
    try:
        Y = torch.Tensor(results).to(device=tkwargs['device'], dtype=torch.float64)
    except Exception as e:
        # print(results)
        print(e)
    X = X[:,:len(config['experiment']['solvents'])]
    model = init_model(X,Y)
    
    posterior = model.posterior(torch.Tensor(mesh).to(device=tkwargs['device']))

    likelihood = posterior.mean.cpu().detach().numpy().T
    uncertainty = posterior.variance.cpu().detach().numpy().T
    results = {'likelihood': likelihood, 'uncertainty':uncertainty}
    return results

def create_mesh(resolution, dimensions=3, dirichlet=False):

    if dirichlet:
        return np.random.dirichlet([1]*dimensions,resolution**dimensions)
    
    # points = np.empty((0, dimensions))
    # X_linspace = np.linspace(0,1, resolution)
    # for idx, x in enumerate(X_linspace):
    #     Y_linspace = np.linspace(0,1-x, resolution-idx)
    #     x_values = np.full(resolution-idx, x)
    #     if dimensions == 2:
    #         new_points = np.array([x_values.T, Y_linspace.T]).T
    #     elif dimensions == 3:
    #         Z_linspace = 1-(Y_linspace+x)
    #         new_points = np.array([x_values.T, Y_linspace.T, Z_linspace.T]).T
            
    #     points = np.concatenate((points, new_points))

    linspaces = [np.linspace(0, 1, resolution) for _ in range(dimensions)]
    whole_space = np.array(np.meshgrid(*linspaces)).T
    allowed_indexes = np.array(np.argwhere(np.sum(whole_space, axis=dimensions) == 1))
    mesh = np.empty((0, dimensions))
    for idx in allowed_indexes:
        mesh = np.append(mesh, [whole_space[tuple(idx)]], axis=0)

    return mesh

def create_mesh_4d(resolution=DEFAULT_RESOLUTION, solvent_indices=DEFAULT_SOLVENT_INDICES, 
                    solvent_min=DEFAULT_LOWER_LIMIT, solvent_const=DEFAULT_UPPER_LIMIT):

                        
    n_dimensions= 4
    points =[]
    X_linspace = np.linspace(0,1,resolution)
    for idx, x in enumerate(X_linspace):
        Y_linspace = np.linspace(0,1-x, resolution-idx)
        Z_linspace = 1-(Y_linspace+x)
        x_values = np.full(resolution-idx, x)
        xyz = np.array([x_values.T, Y_linspace.T, Z_linspace.T ]).T
        points.extend(xyz)

    points = np.array(points)
    points *= 1-(solvent_const + 3*solvent_min)
    points += solvent_min

    unseen_dimension_index = list(filter(lambda x: x not in solvent_indices, range(4)))[0]
    unseen_dimension_value = np.full(points.shape[0], solvent_const)


    points = np.insert(points, unseen_dimension_index, unseen_dimension_value, axis=1)
    return points


if __name__ == '__main__':


    import json
    # config = r'Z:\group\Edward Lee\Projects\polymorph cracker\code\polymorph-analysis\polymorph-analysis\exp_config.json'
    # config = json.load(open(config, 'r'))

    # reactions = np.random.dirichlet([1,1,1,1], 10)
    # results = np.random.dirichlet([1,1,1,1,1], 10)

    # X = torch.Tensor(reactions).to(device='cuda', dtype=torch.float64)
    # Y = torch.Tensor(results).to(device='cuda', dtype=torch.float64)

    # mean_model, uncertainty_model = load_model_params(X, Y, config)


    points = create_mesh(resolution=10)
