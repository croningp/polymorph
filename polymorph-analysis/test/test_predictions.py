from scipy.stats import multivariate_normal
import os
import json
from botorch import fit_gpytorch_model
from botorch.acquisition.active_learning import qNegIntegratedPosteriorVariance
from botorch.acquisition.objective import ScalarizedObjective
from botorch.models.gp_regression import SingleTaskGP
from botorch.optim.optimize import optimize_acqf
from botorch.sampling.samplers import SobolQMCNormalSampler
from botorch.utils.sampling import sample_simplex

from gpytorch.mlls.exact_marginal_log_likelihood import ExactMarginalLogLikelihood
from botorch.acquisition.monte_carlo import qExpectedImprovement, qNoisyExpectedImprovement
from scipy.stats import entropy

import numpy as np
import torch
import matplotlib.pyplot as plt

import scipy as sp
from scipy.stats import norm
from scipy.stats import multivariate_normal
from scipy.stats import linregress

from pprint import pprint
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

np.set_printoptions(precision=2, suppress=True)

import plotting

def to_np(X):
    return X.cpu().detach().numpy().T

def random(batchsize, x_dimensions=1):
    return np.random.uniform(0,np.pi*2,(batchsize, x_dimensions))


def fit_model(all_xs, all_ys):
    all_xs = np.concatenate(all_xs)
    all_ys = np.concatenate(all_ys)

    X = torch.tensor(all_xs).cuda()
    Y = torch.tensor(all_ys).cuda()
    ###fit model
    model = SingleTaskGP(X, Y)
    mll = ExactMarginalLogLikelihood(model.likelihood, model)
    fit_gpytorch_model(mll)
    return model

def qNIPV(model, params):

    x_dims = params['x_dimensions']

    bounds = torch.stack([torch.ones(x_dims)*params['min_x'], torch.ones(x_dims)*params['max_x']]).cuda()               
    objective = ScalarizedObjective(sample_simplex(params['y_dimensions']).cuda().double().squeeze())
    mc_points = torch.tensor(np.random.uniform(0, np.pi*2,(params['mc_points'], x_dims))).cuda()
    inequality_constraint = (torch.tensor(range(x_dims)), torch.tensor([-1.0]*(x_dims-1)+[0.0]),-1.0)

    acq_func = qNegIntegratedPosteriorVariance(
        model=model,
        mc_points = mc_points,
        objective=objective
        )
    
    X, _ = optimize_acqf(
        acq_function=acq_func,
        bounds= bounds,
        inequality_constraints = [inequality_constraint],
        q=params['batch_size'],
        num_restarts=params['num_restart'],
        raw_samples=params['raw_samples'], 
        options=   {"batch_limit": params['batch_limit'], 
                    "maxiter": params['maxiter'], 
                    "nonnegative": False},
        sequential=False
        )

    return to_np(X.T).squeeze()

def get_predictions(evaluation_points, model, y_dimensions, resolution=1):

    # operations in cuda done in batch

    predictions = np.empty((0, y_dimensions))
    variances = np.empty((0, y_dimensions))

    batch_size = resolution
    batches = int(evaluation_points.shape[0] / batch_size)
    for batch in range(batches):
        coords = evaluation_points[batch*batch_size:(batch+1)*batch_size]
        posterior = model.posterior(torch.tensor(coords).to(device='cuda'))
        prediction = to_np(posterior.mean.T).squeeze()
        variance = to_np(posterior.variance.T).squeeze()
        if y_dimensions == 1:
            prediction = [prediction]
            variance = [variance]
        predictions = np.append(predictions, [prediction], axis=0)
        variances = np.append(variances, [variance], axis=0)
    return predictions, variances

def unpack_generation(data, gen_name, params):
    
    xs = np.empty((0, params['x_dimensions']))
    for solvents in data['dataset'][gen_name].values():
        xs = np.append(xs, [list(solvents.values())], axis=0)
    ys = np.empty((0, params['y_dimensions']))
    for polymorphs in data['results'][gen_name].values():
        ys = np.append(ys, [list(polymorphs.values())], axis=0)    
    return xs, ys

def main(args, params, data):


    unshaped_variances = unpack_entropys(data['scores'])
    variances = unshaped_variances.reshape(int(unshaped_variances.shape[0]/params['batch_size']), params['batch_size'])
    all_xs = np.empty((0,params['batch_size'], params['x_dimensions']))
    all_ys = np.empty((0,params['batch_size'], params['y_dimensions']))
    all_models = np.empty(0)
    all_entropy_models = np.empty(0)

    outdir = os.path.join(args.outroot, args.outname)
    os.makedirs(outdir, exist_ok=True)

    max_gen = 8

    for idx, gen_name in enumerate(data['results']):
        print(f"Generation: {idx}")
        if idx < max_gen:
            ## get_new_points based on model
            xs, ys = unpack_generation(data, gen_name, params)
            all_xs = np.append(all_xs, [xs], axis=0)
            all_ys = np.append(all_ys, [ys], axis=0)

            # model = fit_model(all_xs, all_ys)
            # all_models = np.append(all_models, model)
            entropy_gen = np.array([variances[:idx+1]]).T
            entropy_model = fit_model(all_xs, entropy_gen)
            all_entropy_models = np.append(all_entropy_models, entropy_model)

    # variances = np.empty((0,max_gen*params['batch_size'], params['y_dimensions']))
    errors = np.empty((0, max_gen*params['batch_size'], params['y_dimensions']))
    no_model_prediction =  np.random.dirichlet([1]*params['y_dimensions'], max_gen*params['batch_size'])
    no_model_error = abs(no_model_prediction - np.concatenate(all_ys))
    errors = np.append(errors, [no_model_error], axis=0)
    

    entropy_errors = np.empty((0,max_gen*params['batch_size']))
    for idx,  model in enumerate(all_entropy_models):
        print(f'Model Generation: {idx}')
        prediction, variance = get_predictions(np.concatenate(all_xs), model, 1)
        actual = unshaped_variances[:params['batch_size']*max_gen].T
        error = abs(prediction.squeeze() - actual)
        entropy_errors = np.append(entropy_errors, [error], axis=0)
    outpath = os.path.join(outdir, 'variance_error.png')
    print(entropy_errors)

    plt.plot(entropy_errors.mean(axis=1), label='entropy error')

    plt.legend(loc='upper right')
    plt.xlabel('Generation')
    plt.ylabel('Score error (|predicted-observed|)')
    plt.title('Prediction error for each polymorph for\nmodels in subsequent generations')
    plt.show()
    errors = np.array([errors.mean(axis=1)])
    variances = np.array([variances.mean(axis=1)])
    plotting.plot_error_change(variances.T, errors.T, outpath)

    return errors, variances
def normalise(data):
    normalised = np.empty((0,data.shape[1]))
    for row in data:
        normalised = np.append(normalised, [row/np.sum(row)], axis=0)
    return normalised

def unpack_entropys(reactions):

    import sys
    vars = np.empty((0,1))
    res = np.empty((0,2))
     
    for reaction in reactions:
        data = json.load(open(reaction))
        scores = np.array([list(s.values()) for s in data.values()]) 
        scores = normalise(scores)
        
        nan_rows =  ~np.isnan(scores).any(axis=1)
        scores = scores[nan_rows]
        var = np.var(scores, axis=0)
        ent = np.array([entropy(i) for i in scores])
        vars = np.append(vars, [var.sum()]) 
        res = np.append(res, ent.mean()+var.mean())
    return res

if __name__ == '__main__':
    import argparse
    import glob
    parser = argparse.ArgumentParser()
    parser.add_argument('-p', '--params', default='', type=str)

    parser.add_argument('-o', '--outname', default='0')
    parser.add_argument('-r', '--root_directory', default='./')

    parser.add_argument('--seed', default=1701, type=int)
    parser.add_argument('--outroot', default='Z:\group\Edward Lee\Projects\polymorph cracker\code\polymorph-analysis-plots')

    args = parser.parse_args()

    data = {
        'dataset': json.load(open(os.path.join(args.root_directory, 'dataset.json'))),
        'results': json.load(open(os.path.join(args.root_directory, 'results.json'))),
        'config': json.load(open(os.path.join(args.root_directory, 'exp_config.json'))),
        'scores':glob.glob(args.root_directory+'/*/*/specific-scores.json') 
    }


    params = {
        'batch_size': data['config']['experiment']['gen_size'],
        'x_dimensions': len(data['config']['experiment']['solvents']),
        'y_dimensions': len(data['config']['detectors']['specific']['thing_classes']),
        'solvents': data['config']['experiment']['solvents'],
        'polymorphs': data['config']['detectors']['specific']['thing_classes']

    }

    main(args, params, data)

    # json.dump(args.__dict__, open('test.json', 'w'), indent=1)