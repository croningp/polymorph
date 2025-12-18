import matplotlib.pyplot as plt
import numpy as np


def to_np(X):
    return X.cpu().detach().numpy().T

def plot_generation_2d(all_xs, all_ys, objective, prediction, variance, error, y_dimensions, meshgrid,  show=False, outpath=None):

    fig, axes = plt.subplots(2,2*y_dimensions, figsize=(8*y_dimensions,10))
    exp_name, gen = os.path.split(outpath)
    k, v, n = *exp_name.split('-')[1:], ''.join(gen.split('.')[0][3:])
    fig.suptitle(f'{k}: {v}\nGeneration {n}')
    headers = [['objective', 'prediction'], ['variance', 'error']]
    for idx in range(y_dimensions):
        for jdx, row in enumerate(headers):
            for kdx, name in enumerate(row):
                data = eval(f"{name}.T[idx]")
                im = axes[jdx, idx*2+kdx].tricontourf(*meshgrid.T, data, levels=14, cmap='coolwarm')
                axes[jdx, idx*2+kdx].tricontour(*meshgrid.T, data, levels=14, linewidths=0.5, linestyles='solid', colors='k')
                axes[jdx, idx*2+kdx].set_title(f'Y{idx}\n{name} heatmap')
                for ldx, (xs, ys) in enumerate(zip(all_xs, all_ys)):
                    axes[jdx, idx*2+kdx].scatter(*xs.T, edgecolor='k', label= f"Generation {ldx+1}")
                axes[jdx, idx*2+kdx].set_aspect('equal')
                fig.colorbar(im, ax=axes[jdx, idx*2+kdx], location='bottom')
                # axes[jdx, idx*2+kdx].colorbar(data) #THIS LINE
    if outpath:
        plt.savefig(outpath)
    if show:
        plt.show()
    plt.close('all')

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
    plt.close('all')

def plot_error_change(variances, errors, outpath=None):

    fig, axes = plt.subplots(2, variances.shape[1], figsize=(variances.shape[1]*3,8))
    fig = plt.figure(figsize=(16,8))

    gs = fig.add_gridspec(2,variances.shape[1])

    n_gens = variances.shape[0]
    for idx, (variance, error) in enumerate(zip(variances.T, errors.T)):
        ax1 = fig.add_subplot(gs[0,idx])
        ax1.plot(error, color='r')
        ax1.set_title(f'y{idx} error')
        ax1.tick_params(axis='y')
        ax1.set_ylabel('Error (log)')
        ax1.set_xlabel('Generation')
        ax1.annotate("Initial error: {:.3f}".format(error[0]), 
                xy=(0, error[0]), xycoords='data',
                xytext= (0.2,0.95), textcoords='axes fraction',
                arrowprops=dict(arrowstyle="->", connectionstyle="arc3"))
        ax1.annotate("Final error: {:.3f}".format(error[-1]), 
                xy=(n_gens-1, error[-1]), xycoords='data',
                xytext= (0.5,0.05), textcoords='axes fraction',
                arrowprops=dict(arrowstyle="->", connectionstyle="arc3"))

        ax2 = fig.add_subplot(gs[1,idx])
        ax2.plot(np.log(variance), color='b')
        ax2.tick_params(axis='y')
        ax2.set_title(f'y{idx} variance')
        ax2.set_ylabel('Variance  (log)')
        ax2.set_xlabel('Generation')
        ax2.annotate("Initial variance: {:.3f}".format(variance[0]), 
            xy=(0, np.log(variance[0])), xycoords='data',
            xytext= (0.2,0.95), textcoords='axes fraction',
            arrowprops=dict(arrowstyle="->", connectionstyle="arc3"))
        ax2.annotate("Final variance: {:.3f}".format(variance[-1]), 
            xy=(n_gens-1, np.log(variance[-1])), xycoords='data',
            xytext= (0.5,0.05), textcoords='axes fraction',
            arrowprops=dict(arrowstyle="->", connectionstyle="arc3"))

    plt.tight_layout()
    if outpath:
        plt.savefig(outpath)
    plt.close('all')

def plot_best(best_ys, outpath=None):
    fig, axes = plt.subplots(1, best_ys.shape[1], figsize=(12,4))
    for idx, (ax, y_dim) in enumerate(zip(fig.axes, best_ys.T)):
        ax.plot(y_dim)
        ax.set_xlabel('Generation number')
        ax.set_ylabel('Best score')
        ax.set_title(f'Best scores for y{idx}')
    plt.tight_layout()
    if outpath:
        plt.savefig(outpath)
    plt.close('all')
