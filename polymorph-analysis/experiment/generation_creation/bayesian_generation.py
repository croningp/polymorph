import os
import json
import numpy as np

import torch

from botorch import fit_gpytorch_model
from botorch.acquisition.active_learning import qNegIntegratedPosteriorVariance
from botorch.acquisition.objective import ScalarizedObjective
from botorch.acquisition import qExpectedImprovement, qProbabilityOfImprovement, ExpectedImprovement
from botorch.models.gp_regression import SingleTaskGP
from botorch.models.transforms.outcome import Standardize
from botorch.optim.optimize import optimize_acqf
from botorch.sampling.samplers import SobolQMCNormalSampler
from botorch.utils.transforms import unnormalize
from botorch.utils.sampling import sample_simplex
from gpytorch.mlls.exact_marginal_log_likelihood import ExactMarginalLogLikelihood
from botorch.generation.gen import gen_candidates_scipy
from botorch.generation.gen import gen_candidates_torch
from botorch.optim.initializers import initialize_q_batch_nonneg


import sys
import inspect
HERE_PATH = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
root_path = os.path.join(HERE_PATH, '..')
sys.path.append(root_path)

from . import gentools as gtools

tkwargs = {
    "dtype": torch.double,
    "device": torch.device("cuda" if torch.cuda.is_available() else "cpu"),
}

def get_bounds(x_dimensions):
    # set limits: All x values between 0 and 1
    bounds = torch.zeros(2, x_dimensions, **tkwargs)
    bounds[1] = 1
    return bounds

def get_mc_points(x_dimensions, mc_samples):
    # get monte carlo points
    mc_points = np.random.dirichlet([1 for _ in range(x_dimensions)],mc_samples)
    mc_points = torch.from_numpy(mc_points).to(device=tkwargs['device'])
    return mc_points

def normalize_to_one(x):
    # normalise data to between 0 and 1
    sum_x = torch.sum(x, axis=1).reshape(x.shape[0], 1)
    new_x = x / sum_x
    return new_x

def get_final_dimension(x):
    # points are obtained with n-1 dimensions. Final dimension is 1-sum(fractional_points)
    x[:, -1] = 1-x[:,:-1].sum(axis=1)
    return x

def unpack_dataset(dataset):
    # convert dataset dict to array
    res = []
    for exp_dict in dataset.values():   # iterate reactions
        for exp in exp_dict.values():
            res.append(list(exp.values()))
    res = np.array(res)
    res = torch.Tensor(res).to(device=tkwargs['device'])
    return res

def init_data(input_dataset, scores_dataset):
    # convert dicts of X (investigated values) and Y (response values) to arrays
    X = unpack_dataset(input_dataset)
    Y = unpack_dataset(scores_dataset)

    X = normalize_to_one(X)

    X = X[:Y.shape[0]]
    X = X.to(dtype=torch.float64)

    return X, Y

def get_inequality_constraint(x_dimensions):
    """
    inequality constraints: 
      A list of tuples (dimension indices, coefficients, rhs)
      sum(X[indices[i]] * coefficients[i]) >= rhs

      inequality contraint ensures that -1.0*x[0] + -1.0*x[1] + -1.0*x[2] + ... + 0*x[n] >= -upper_tolerance
                               i.e 1.0*x[0] + 1.0*x[1] + 1.0*x[2] + ... + 0 <= upper_tolerance
      the final dimension is set to 0, then later recalculated to be 1-sum("all other values")
    """
    inequality_constraint = (torch.tensor(range(x_dimensions)).to(device=tkwargs['device']), torch.tensor([-1.0]*(x_dimensions-1)+[0.0]).to(device=tkwargs['device']),-1.0)
    return inequality_constraint

def initialize_model(train_x, train_obj, model=None):
    # define models for objective and constraint

    model = SingleTaskGP(train_x, train_obj, outcome_transform=Standardize(m=train_obj.shape[-1])).to(device=tkwargs['device'])
    mll = ExactMarginalLogLikelihood(model.likelihood, model).to(device=tkwargs['device'])
    mll.train()
    return model, mll

def get_acquisition_function(model, x_dimensions, y_dimensions, mc_samples):
    weights = sample_simplex(y_dimensions, **tkwargs).squeeze()
    objective = ScalarizedObjective(weights)
    # set of mc_points used for approximating the integral: NIPV(x)
    # Allows wegithing of regions of X using non-uniform sampling.  
    mc_points = get_mc_points(x_dimensions, mc_samples).to(device=tkwargs['device'])

    sampler = SobolQMCNormalSampler(num_samples=mc_samples, resample=True).to(device=tkwargs['device'])

    acq_func = qNegIntegratedPosteriorVariance(
        model=model,
        mc_points = mc_points,
        sampler=sampler,
        objective = objective
        ).to(device=tkwargs['device'])

    return acq_func


def optimise_expected_improvement(input_dataset, scores_dataset, config):

    x_dimensions = len(config['experiment']['solvents'])
    y_dimensions = len(config['detectors']['specific']['thing_classes'])

    target = config['strategy']['params']['target']
    target_idx = config['detectors']['specific']['thing_classes'].index(target)

    print(f"Generating for expected improvement")
    print(f"Number of previous reactions: {len(scores_dataset.keys())*config['experiment']['gen_size']}")
    print(f"Input parameters: {x_dimensions} ({config['experiment']['solvents']}).")
    print(f"Output parameters: {y_dimensions} ({config['detectors']['specific']['thing_classes']}).")
    print(f"Target improvement: {target}")

    X, Y = init_data(input_dataset, scores_dataset)
    optimise_Y = Y[:, target_idx].unsqueeze(-1)
    model, mll = initialize_model(X, optimise_Y)
    fit_gpytorch_model(mll).to(device=tkwargs['device'])
    best_Y = optimise_Y.max().to(device=tkwargs['device'])
    best_X = np.argmax(optimise_Y.cpu())
    # print(optimise_Y.cpu().max())
    # print(np.argmax(best_Y.cpu().flatten()))
    print('best Y:', best_Y)
    print('best experiment idx:', best_X)
    print("location of best X:", X[best_X])

    mc_samples = config['strategy']['params']['mc_samples']
    raw_samples = config['strategy']['params']['raw_samples']
    num_restarts = config['strategy']['params']['num_restarts']
    gen_size = config['experiment']['gen_size']

    mc_samples = 256
    raw_samples = 256
    num_restarts = 30
    gen_size = config['experiment']['gen_size']

    sampler = SobolQMCNormalSampler(num_samples=mc_samples)
    qEI = qExpectedImprovement(model=model, best_f=best_Y,  sampler=sampler)

    inequality_constriant = get_inequality_constraint(x_dimensions)

    bounds = get_bounds(x_dimensions)
    print("Generating Experiments..")
    candidates, acq_value  = optimize_acqf(
        acq_function=qEI,
        bounds=bounds,
        q=gen_size,
        num_restarts=num_restarts,
        inequality_constraints = [inequality_constriant],
        raw_samples=raw_samples, 
        options=   {"batch_limit": 24, 
                    "maxiter": 8, 
                    "nonnegative": True},
        sequential=False,
        verbose=2
    )

    # Xinit = gen_batch_initial_conditions(
    # qEI, bounds, q=3, num_restarts=25, raw_samples=500
    #     )
    print(candidates)
    candidates, batch_acq_values = gen_candidates_torch(
        initial_conditions=candidates,
        acquisition_function=qEI,
        lower_bounds=bounds[0],
        upper_bounds=bounds[1],
    )
    print(candidates)
    print()
    print("Finished generating experiments.")
    new_x =  unnormalize(candidates.detach(), bounds=bounds).cpu().numpy()

    new_x = get_final_dimension(new_x)
    new_x *= config['experiment']['volume']
    print(new_x)
    return new_x

def optimise_exploration(input_dataset, scores_dataset, config):

    x_dimensions = len(config['experiment']['solvents'])
    y_dimensions = len(config['detectors']['specific']['thing_classes'])

    print(f"Number of previous reactions: {len(scores_dataset.keys())*config['experiment']['gen_size']}")
    print(f"Input parameters: {x_dimensions} ({config['experiment']['solvents']}).")
    print(f"Output parameters: {y_dimensions} ({config['detectors']['specific']['thing_classes']}).")

    X, Y = init_data(input_dataset, scores_dataset)
    model, mll = initialize_model(X, Y)

    mc_samples = config['strategy']['params']['mc_samples']
    acq_func  = get_acquisition_function(model, x_dimensions, y_dimensions, mc_samples)

    inequality_constriant = get_inequality_constraint(x_dimensions)
    # set the min and max values for a each individual input parameter (always [0,1])
    bounds = get_bounds(x_dimensions) 
    print("Generating Experiments..")

    print(acq_func)
    print(bounds)
    print(config['experiment']['gen_size'])
    print(config['strategy']['params']['num_restarts'])
    print(inequality_constriant)
    print(config['strategy']['params']['raw_samples'])
    print(mc_samples)
    candidates, _ = optimize_acqf(
        acq_function=acq_func,
        bounds=bounds,
        q=config['experiment']['gen_size'],
        num_restarts=config['strategy']['params']['num_restarts'],
        inequality_constraints = [inequality_constriant],
        raw_samples=config['strategy']['params']['raw_samples'], 
        options={"batch_limit": 1, "maxiter": 100, "nonnegative": True},
        sequential=False,
    )
    print("Finished generating experiments.")

    new_x =  unnormalize(candidates.detach(), bounds=bounds).cpu().numpy()

    new_x = get_final_dimension(new_x)
    new_x *= config['experiment']['volume']
    return new_x

def create_optimisation_generation(config, input_dataset, scores_dataset):

    distribution = optimise_expected_improvement(input_dataset, scores_dataset, config)
    
    generation = []
    for item in distribution:
        xp = {s:v for s,v in zip(config['experiment']['solvents'], item)}
        generation.append(xp)
    generation = {f"xp_{i+1}": exp for i, exp in enumerate(generation)}
    
    return generation

def create_exploration_generation(config, input_dataset, scores_dataset):
    distribution = optimise_exploration(input_dataset, scores_dataset, config)
    
    generation = []
    for item in distribution:
        xp = {s:v for s,v in zip(config['experiment']['solvents'], item)}
        generation.append(xp)
    generation = {f"xp_{i+1}": exp for i, exp in enumerate(generation)}
    
    return generation

def make_generation(root_dir, optimisation_type='exploration'):

    configfile = os.path.join(root_dir, 'exp_config.json')
    config = json.load(open(configfile, 'r'))

    datasetfile = os.path.join(root_dir, 'dataset.json')
    input_dataset = json.load(open(datasetfile, 'r'))

    scores_path = os.path.join(root_dir, 'results.json')
    scores_dataset = json.load(open(scores_path, 'r'))
    if optimisation_type == 'exploration':
        generation = create_exploration_generation(config, input_dataset, scores_dataset)
    elif optimisation_type == 'optimisation':
        generation = create_optimisation_generation(config, input_dataset, scores_dataset)

    return generation

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument( 
        "-r", "--root", required=True, 
        help="path to experiment root directory")

    args = parser.parse_args()
    make_generation(args.root)
