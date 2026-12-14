"""Finite-output MI for path mixtures and optional Gaussian neighborhoods.

Outputs have equal empirical mass. Each output selects its neighboring path
conditionals uniformly; this induces nonuniform marginal path weights. Integrate
the output-posterior KL against that same marginal with Gauss-Hermite quadrature.
This evaluates a finite surrogate distribution, not the exact continuous GP EIG.
"""
from functools import lru_cache
import itertools

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.special import logsumexp, ndtri
from scipy.stats import qmc


@lru_cache(maxsize=16)
def normal_quadrature(order, dimension):
    nodes, weights = hermgauss(order)
    combinations = np.array(list(itertools.product(range(order), repeat=dimension)))
    points = np.sqrt(2.)*nodes[combinations]
    joint_weights = np.prod(weights[combinations]/np.sqrt(np.pi), axis=1)
    joint_weights /= joint_weights.sum()
    return points, joint_weights


@lru_cache(maxsize=16)
def normal_qmc(samples, dimension):
    """Fixed scrambled Sobol normal nodes for 3/4 simultaneous observables."""
    uniform = qmc.Sobol(dimension, scramble=True, seed=1977).random_base2(
        int(np.ceil(np.log2(samples))))[:samples]
    return ndtri(np.clip(uniform, np.finfo(float).eps, 1-np.finfo(float).eps)), np.full(samples, 1/samples)


def mixture_information(means, variances, neighborhoods, *, order=16, qmc_samples=512):
    """Arrays have shape (path, query, observable); widths and optional charges.

    Positive quadrature weights integrate KL(p(output|y) || uniform(output)).
    Each integrand is in [0, log(number of outputs)], so the approximation
    preserves this bound without clipping negative scores or an upper bound.
    Repeated output values have identical neighborhoods and add no label info.
    """
    means, variances = np.asarray(means), np.asarray(variances)
    if (means.ndim != 3 or means.shape != variances.shape or means.shape[-1] not in (1, 2, 3, 4)
            or not np.all(np.isfinite(means)) or not np.all(np.isfinite(variances))
            or np.any(variances <= 0) or type(order) is not int or order < 2
            or type(qmc_samples) is not int or qmc_samples < 32):
        raise ValueError('Finite means, positive variances, 1–4 observables, order >= 2 and QMC samples >= 32 required')
    paths, queries, dimension = means.shape
    outputs = len(neighborhoods)
    if not outputs:
        raise ValueError('Output neighborhoods cannot be empty')
    weights = np.zeros(paths)
    grouped = {}
    for group in neighborhoods:
        group = np.asarray(group)
        if (group.ndim != 1 or not len(group) or not np.issubdtype(group.dtype, np.integer)
                or np.any(group < 0) or np.any(group >= paths) or len(np.unique(group)) != len(group)):
            raise ValueError('Invalid output neighborhood')
        weights[group] += 1./(outputs*len(group))
        key = tuple(sorted(group.tolist()))
        grouped[key] = grouped.get(key, 0)+1
    # Identical conditionals carry no information about their duplicate labels.
    # Collapse them with their prior masses, including ties in sampled outputs.
    if len(grouped) == 1:
        return np.zeros(queries)
    groups = [np.array(key) for key in grouped]
    log_prior = np.log(np.array(list(grouped.values()))/outputs)
    nodes, node_weights = (normal_quadrature(order, dimension) if dimension <= 2
                           else normal_qmc(qmc_samples, dimension))
    result = np.zeros(queries)
    # Bound the temporary density arrays for many paths or two-plane quadrature.
    source_block = min(8, paths)
    query_block = max(1, min(queries, 262144//(source_block*len(nodes)*max(paths, outputs))))
    for start in range(0, queries, query_block):
        stop = min(queries, start+query_block)
        location = means[:, start:stop].transpose(1, 0, 2)
        variance = variances[:, start:stop].transpose(1, 0, 2)
        log_norm = np.log(2*np.pi*variance).sum(axis=-1)
        for source in range(0, paths, source_block):
            end = min(paths, source+source_block)
            points = location[:, source:end, None, :]+np.sqrt(variance[:, source:end, None, :])*nodes
            difference = points[:, :, :, None, :]-location[:, None, None, :, :]
            log_density = -.5*(np.sum(difference**2/variance[:, None, None, :, :], axis=-1)
                                +log_norm[:, None, None, :])
            conditional = np.stack([logsumexp(log_density[..., group], axis=-1)-np.log(len(group))
                                    for group in groups], axis=-1)
            normalizer = logsumexp(conditional+log_prior, axis=-1, keepdims=True)
            log_posterior = conditional+log_prior-normalizer
            posterior = np.exp(log_posterior)
            kl = np.sum(posterior*(log_posterior-log_prior), axis=-1)
            result[start:stop] += np.einsum('qsn,s,n->q', kl, weights[source:end], node_weights)
    return result


def gaussian_output_information(means, covariances, *, order=16):
    """MI for equally weighted Gaussian output conditionals, including xy covariance.

    The marginal is their mixture, not a Gaussian moment projection. Smoothing
    each output neighborhood suppresses finite-path identity information, at the
    cost of discarding non-Gaussian shape within that neighborhood.
    """
    means, covariances = np.asarray(means), np.asarray(covariances)
    if (means.ndim != 3 or means.shape[-1] not in (1,2) or not len(means)
            or covariances.shape != (*means.shape,means.shape[-1])
            or not np.all(np.isfinite(means)) or not np.all(np.isfinite(covariances))
            or type(order) is not int or order < 2):
        raise ValueError('Finite output means/covariances and quadrature order >= 2 required')
    count, queries, dimension = means.shape
    factors = np.linalg.cholesky(covariances)
    if np.all(means == means[:1]) and np.all(covariances == covariances[:1]):
        return np.zeros(queries)
    precision = np.linalg.solve(covariances,np.broadcast_to(np.eye(dimension),covariances.shape))
    log_norm = dimension*np.log(2*np.pi)+2*np.log(np.diagonal(factors,axis1=-2,axis2=-1)).sum(axis=-1)
    nodes, weights = normal_quadrature(order,dimension)
    result = np.zeros(queries)
    source_block = min(8,count)
    query_block = max(1,min(queries,262144//(source_block*len(nodes)*count)))
    for start in range(0,queries,query_block):
        stop = min(queries,start+query_block)
        location = means[:,start:stop].transpose(1,0,2)
        factor = factors[:,start:stop].transpose(1,0,2,3)
        inverse = precision[:,start:stop].transpose(1,0,2,3)
        normalization = log_norm[:,start:stop].T
        for source in range(0,count,source_block):
            end = min(count,source+source_block)
            points = location[:,source:end,None,:]+np.einsum('qsij,nj->qsni',factor[:,source:end],nodes)
            difference = points[:,:,:,None,:]-location[:,None,None,:,:]
            distance = np.einsum('qsnki,qkij,qsnkj->qsnk',difference,inverse,difference)
            density = -.5*(distance+normalization[:,None,None,:])
            log_posterior = density-logsumexp(density,axis=-1,keepdims=True)
            kl = np.sum(np.exp(log_posterior)*(log_posterior+np.log(count)),axis=-1)
            result[start:stop] += np.einsum('qsn,n->q',kl,weights)/count
    return result
