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

import numpy as np
import torch
import matplotlib.pyplot as plt

import scipy as sp
from scipy.stats import norm
from scipy.stats import multivariate_normal
from pprint import pprint
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

np.set_printoptions(precision=2, suppress=True)

def to_np(X):
    return X.cpu().detach().numpy().T

def random(batchsize, dimensions=1):
    return np.random.uniform(0,np.pi*2,(batchsize, dimensions))

def plot_generation_2d(all_xs, all_ys, objective, prediction, variance, error, meshgrid, show=False, outpath=None):

    fig, axes = plt.subplots(2,2, figsize=(10,10))

    for ax, data in zip(fig.axes, ['objective', 'prediction', 'variance', 'error']):
        ax.tricontourf(*meshgrid.T, eval(data), levels=14, cmap='coolwarm')
        ax.tricontour(*meshgrid.T, eval(data), levels=14, linewidths=0.5, linestyles='solid', colors='k')
        ax.set_title(f'{data} heatmap')
        for idx, (xs, ys) in enumerate(zip(all_xs, all_ys)):
            ax.scatter(*xs.T, edgecolor='k', label= f"Generation {idx+1}")
        ax.set_aspect('equal')
    if outpath:
        plt.savefig(outpath)
    if show:
        plt.show()
    plt.close()

def plot_generation_1d(all_xs, all_ys, objective, posterior, variance, error, meshgrid, show=False, outpath=None):

    lower = to_np(posterior.mvn.confidence_region()[0])
    upper = to_np(posterior.mvn.confidence_region()[1])
    mean = to_np(posterior.mean).squeeze()

    fig = plt.figure(figsize=(16,8))

    gs = fig.add_gridspec(3,1)
    ax1 = fig.add_subplot(gs[0,0])
    ax1_ = ax1.twinx()
    ax1.plot(meshgrid, variance, color='b')
    ax1.tick_params(axis='y', labelcolor='b')
    ax1.set_ylabel('Variance')
    ax1_.plot(meshgrid, error, color='r')
    ax1_.tick_params(axis='y', labelcolor='r')
    ax1_.set_ylabel('Error')

    ax2 = fig.add_subplot(gs[1:,0])
    ax2.set_ylim(-2,2)

    ax2.plot(meshgrid, mean, label='Prediction')
    ax2.plot(meshgrid, objective, c='k', label='objective')
    ax2.fill_between(meshgrid, lower,upper, alpha=0.1, label="Variance")

    for idx, (xs, ys) in enumerate(zip(all_xs, all_ys)):
        ax2.scatter(xs, ys, label= f"Generation {idx+1}")
    ax2.legend(loc=1)

    if outpath:
        plt.savefig(outpath)
    if show:
        plt.show()
    plt.close()

def plot_error_change(variances, errors, outpath=None):

    fig, ax1 = plt.subplots(1,1, figsize=(12,8))
    ax1_ = ax1.twinx()

    ax1.plot(variances, color='b')

    ax1.tick_params(axis='y', labelcolor='b')
    ax1.set_yscale('log')
    ax1.set_ylabel('Variance', color='b')
    ax1.annotate("Initial variance: {:.3f}".format(variances[0]), 
        xy=(0, variances[0]), xycoords='data',
        xytext= (0.2,0.95), textcoords='axes fraction',
        arrowprops=dict(arrowstyle="->", connectionstyle="arc3"))
    ax1.annotate("Final variance: {:.3f}".format(variances[-1]), 
        xy=(params['generations']-1, variances[-1]), xycoords='data',
        xytext= (0.2,0.05), textcoords='axes fraction',
        arrowprops=dict(arrowstyle="->", connectionstyle="arc3"))

    ax1_.plot(errors, color='r')
    ax1_.set_yscale('log')
    ax1_.tick_params(axis='y', labelcolor='r')
    ax1_.set_ylabel('Error', color='r')
    ax1_.annotate("Initial error: {:.3f}".format(errors[0]), 
            xy=(0, errors[0]), xycoords='data',
            xytext= (0.2,0.90), textcoords='axes fraction',
            arrowprops=dict(arrowstyle="->", connectionstyle="arc3"))
    ax1_.annotate("Final error: {:.3f}".format(errors[-1]), 
            xy=(params['generations']-1, errors[-1]), xycoords='data',
            xytext= (0.2,0.10), textcoords='axes fraction',
            arrowprops=dict(arrowstyle="->", connectionstyle="arc3"))
    if outpath:
        plt.savefig(outpath)
    plt.close()

def plot_best(best_ys, outpath=None):
    plt.plot(best_ys, label='mean')
    plt.legend(loc=0)
    if outpath:
        plt.savefig(outpath)
    plt.close()

def integrated_variance(x1, x2, model):
    posterior = model.posterior(torch.tensor([[x1, x2]]).to(device='cuda'))
    var = to_np(posterior.variance)[0][0]
    return var

def integrated_error(x1, x2, model):
    posterior = model.posterior(torch.tensor([[x1, x2]]).to(device='cuda'))
    mean = to_np(posterior.mean).squeeze()
    obj = obj_func(np.array([[x1, x2]])).squeeze()
    return abs(mean-obj)

def fit_model(all_xs, all_ys):
    all_xs = np.concatenate(all_xs)
    X = torch.tensor(all_xs).cuda()
    Y = torch.tensor(all_ys.flatten()).cuda().unsqueeze(-1)
    ###fit model
    model = SingleTaskGP(X, Y)
    mll = ExactMarginalLogLikelihood(model.likelihood, model)
    fit_gpytorch_model(mll)
    return model

def qNIPV(model, bounds, params):
    mc_points = torch.tensor(np.random.uniform(0, np.pi*2,(params['mc_points'], params['dimensions']))).cuda()
    acq_func = qNegIntegratedPosteriorVariance(
        model=model,
        mc_points = mc_points,
        )
    X, _ = optimize_acqf(
        acq_function=acq_func,
        bounds= bounds,
        q=params['batch_size'],
        num_restarts=params['num_restart'],
        raw_samples=params['raw_samples'], 
        options=   {"batch_limit": params['batch_limit'], 
                    "maxiter": params['maxiter'], 
                    "nonnegative": False},
        sequential=False
        )
    xs = to_np(X.T).squeeze()
    return xs


def qEI(model, bounds, params, best):
    sampler = SobolQMCNormalSampler(num_samples=params['raw_samples']*5, resample=True)  
    qEI = qExpectedImprovement(
        model=model, 
        best_f=best,
        # sampler=qmc_sampler, 
    )

    X, _ = optimize_acqf(
        acq_function=qEI,
        bounds=bounds,
        q=params['batch_size'],
        num_restarts=params['num_restart'],
        raw_samples=params['raw_samples'],
        )
    xs = to_np(X.T).squeeze()
    return xs

# bunch of functions to simulate an arbitrary objective function
def obj_func(x):
    y = + np.sin(x[:, 0].T)   + np.cos(x[:, 1].T)         \
        - multivariate_normal.cdf(x, [np.pi*0.1]*x.shape[1],0.1)  \
        + multivariate_normal.cdf(x, [np.pi*0.6]*x.shape[1], 0.1) \
        - multivariate_normal.cdf(x, [np.pi*0.7]*x.shape[1],0.1)  \
        + multivariate_normal.cdf(x, [np.pi*1.4]*x.shape[1],0.1) \
        - multivariate_normal.cdf(x, [np.pi*1.1]*x.shape[1], 0.6) \
        + multivariate_normal.cdf(x, [np.pi*1.0]*x.shape[1],0.6) 
    return -y

def obj_func_noisy(x, noise=0.05):
    y = obj_func(x) + np.random.normal(0, noise, x.shape[0])
    return y

def main(params, outdir='./'):
    # set seed for reproducibility
    np.random.seed(params['seed'])

    #function parameters
    min_x, max_x = 0, torch.pi*2
    bounds = torch.stack([torch.ones(params['dimensions'])*min_x, torch.ones(params['dimensions'])*max_x]).cuda()

    #plotting function  
    resolution = 10            # number of points for objective function
    linspace = np.linspace(min_x,max_x, resolution) # x values for objective function
    xs = np.meshgrid(*[linspace]*params['dimensions'])

    meshgrid = np.dstack([x.flatten() for x in xs]).squeeze()
    objective = obj_func(meshgrid) # y values for objective function 
    variances = np.array([])
    errors = np.array([])

    all_xs = np.empty((0,params['batch_size'], params['dimensions']))
    all_ys = np.empty((0,params['batch_size']))

    best_ys = []

    #saving
    os.makedirs(outdir, exist_ok=True)
    json.dump(params, open(os.path.join(outdir, 'params.json'), 'w'), indent=1)

    for idx in range(0,params['generations']):
        print(f"Iteration: {idx}")
        ## get_new_points based on model

        if idx == 0:
            xs = random(params['batch_size'], params['dimensions'])
        else:
            if params['random']:
                xs =random(params['batch_size'], params['dimensions'])
            elif params['acquisition_function'] == 'qNIPV':
                xs = qNIPV(model, bounds, params)
            elif params['acquisition_function'] == 'qEI':
                xs = qEI(model, bounds, params, all_ys.max())

        ys = obj_func_noisy(xs)
        all_xs = np.append(all_xs, [xs], axis=0)
        all_ys = np.append(all_ys, [ys], axis=0)
        best_ys.append(all_ys.max())

        model = fit_model(all_xs, all_ys)
        posterior = model.posterior(torch.tensor(meshgrid).to(device='cuda'))

        prediction = to_np(posterior.mean).squeeze()
        variance = to_np(posterior.variance).squeeze()
        error = abs(prediction-objective)

        outpath = os.path.join(outdir, f'gen{idx}.png')
        if params['dimensions'] == 1:
            plot_generation_1d(all_xs, all_ys, objective, prediction, variance, error, meshgrid=meshgrid, outpath=outpath)
        if params['dimensions'] == 2:
            plot_generation_2d(all_xs, all_ys, objective, prediction, variance, error, meshgrid=meshgrid, outpath=outpath)

        # very slow to compute. mean of error and variance taken and locatins in the meshgrid instead
        # variance, _ = sp.integrate.nquad(integrated_variance, [[0, 6.28]]*x_dimensions, opts=({'limit':4}), args=([model])) 
        # error, _ = sp.integrate.nquad(integrated_error, [[0, 6.28]]*x_dimensions, opts=({'limit':4}), args=([model]))

        variances = np.append(variances, [variance.mean()], axis=0)
        errors = np.append(errors, [error.mean()], axis=0)

    outpath = os.path.join(outdir, 'variance_error.png')
    plot_error_change(variances, errors, outpath)
    outpath = os.path.join(outdir, 'improvement.png')
    plot_best(best_ys, outpath)

    return errors, variances

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()

    parser.add_argument('-o', '--outdir', default='./')
    parser.add_argument('-b', '--batch_size', default=5)
    parser.add_argument('-m', '--mc_points', default=64)
    parser.add_argument('-n', '--noise', default=64)
    parser.add_argument('-r', '--num_restart', default=40)
    parser.add_argument('-s', '--raw_samples', default=40)
    parser.add_argument('-l', '--batch_limit', default=40)
    parser.add_argument('-i', '--maxiter', default=40)
    parser.add_argument('-g', '--generations', default=10)
    parser.add_argument('-a', '--acquisition_function', default='qEI')
    parser.add_argument('-d', '--dimensions', default=2, type=int)
    parser.add_argument('-p', '--params', default='')
    parser.add_argument('--random', default=False, action='store_true')
    parser.add_argument('--seed', default=0, type=int)

    args = parser.parse_args()

    if args.params:
        params = json.read(open(args.params, 'r'))
    else:
        params = {
            'random': args.random,
            'batch_size': args.batch_size,
            'mc_points': args.mc_points,
            'num_restart': args.num_restart,
            'raw_samples': args.raw_samples,
            'batch_limit': args.batch_limit,
            'maxiter': args.maxiter, 
            'generations': args.generations,
            'seed':args.seed,
            'dimensions':args.dimensions,
            'acquisition_function':args.acquisition_function,
            'noise':args.noise
            }

    random_params = {'batch_size': params['batch_size'],
                     'generations': params['generations'],
                     'seed': params['seed']}
    test_params = [('random', True),('baseline', True),('mc_points', 1024), ('raw_samples', 160), ('batch_limit', 160), ('maxiter', 160)]
    test_params = [('maxiter', 5),('maxiter', 10),('maxiter', 20), ('maxiter', 40), ('maxiter', 80), ('maxiter', 160)]
    test_params = [('baseline', True)]
    all_errors = np.empty((0, len(test_params)))
    all_variances = np.empty((0, len(test_params)))

    df_err = pd.DataFrame()
    df_var = pd.DataFrame()

    for idx, (k, v) in enumerate(test_params):
        print(f'{k}: {v}')
        new_params = dict(params)
        if k != 'baseline':
            new_params[k] = v
        name = f'{args.outdir}_{k}'
        if k not in ['random', 'baseline']:
            name += f'-{v}'
        outdir = os.path.join(args.outdir, name)
        errors, variances = main(new_params, outdir)
        df_err = pd.concat([df_err, pd.DataFrame({k:list(errors)})], axis=1)
        df_var = pd.concat([df_var, pd.DataFrame({k:list(variances)})], axis=1)
        print()
    df_err.to_csv(os.path.join(args.outdir, 'error.csv'))
    df_var.to_csv(os.path.join(args.outdir,'variance.csv'))