"""The factorized model: volume = daily level x quarter-hour shape x movement split."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split

from .baselines import HGB_PARAMS, HGB_VALIDATION
from .counts import COUNT_KAPPA, count_scales
from .features import SECTOR_COLUMNS
from .metrics import divide, mean_known

QUARTERS = 96
PERIOD_START_HOURS = (0, 6, 10, 15, 19)
QUARTER_PERIOD = np.searchsorted(np.array(PERIOD_START_HOURS) * 4, np.arange(QUARTERS), side="right") - 1
N_PERIODS = len(PERIOD_START_HOURS)
SPLIT_KAPPA = 30
EXIT_ROADKM = len(SECTOR_COLUMNS) + SECTOR_COLUMNS.index("sector_roadkm_2000")


def normalise_split(values, support):
    existing = support[..., None, None, :]
    values = np.where(existing, np.nan_to_num(values, nan=0), 0)
    total = values.sum(axis=-1, keepdims=True)
    uniform = divide(existing.astype(float), existing.sum(axis=-1, keepdims=True))
    return np.where(existing, np.where(total > 0, divide(values, total), uniform), np.nan)


def decompose(profile, support):
    """Extract the factors of a mean local-day profile."""
    profile = np.where(support[..., None, None, :], profile, np.nan)
    quarter = np.nansum(profile, axis=-1)
    level = np.where(np.isfinite(profile).any(axis=(-1, -2)), quarter.sum(axis=-1), np.nan)
    shape = divide(quarter, level[..., None])
    period_movement = np.stack([np.nansum(profile[..., QUARTER_PERIOD == p, :], axis=-2)
                                for p in range(N_PERIODS)], axis=-2)
    split = normalise_split(period_movement, support)
    return level, shape, split, period_movement.sum(axis=-1)


def compose(level, shape, split):
    return level[..., None, None] * shape[..., None] * split[..., QUARTER_PERIOD, :]


def level_rows(panel, indices, site, day):
    return np.column_stack((day, panel.site_features[indices[site]]))


def split_rows(panel, indices, site, day, period, movement, *, sectors):
    selected = indices[site]
    extra, directional = panel.factor_features
    columns = [day, period, panel.movement_features[selected, movement],
               panel.site_features[selected], extra[selected, movement]]
    if sectors:
        columns.append(directional[selected, movement])
    return np.column_stack(columns)


def fit_hgb(x, y, x_val, y_val, x_test, categorical, seed, weight=None, val_weight=None):
    keep = np.isfinite(x).any(axis=0)
    categorical = np.isin(np.flatnonzero(keep), categorical)
    model = HistGradientBoostingRegressor(**HGB_PARAMS, random_state=seed, categorical_features=categorical)
    model.fit(x[:, keep], y, sample_weight=weight, X_val=x_val[:, keep], y_val=y_val,
              sample_weight_val=val_weight)
    return model.predict(x_test[:, keep])


def predict_levels(source, train, target, test, seed, level, fit, val):
    fit_level, val_level = (np.nonzero(np.isfinite(level[indices])) for indices in (fit, val))
    test_level = np.indices((len(test), level.shape[1])).reshape(2, -1)
    return fit_hgb(level_rows(source, train[fit], *fit_level), level[fit][fit_level],
                   level_rows(source, train[val], *val_level), level[val][val_level],
                   level_rows(target, test, *test_level), (0,), seed).reshape(len(test), -1)


def predict_splits(source, train, target, test, seed, split, weights, fit, val, sector_options):
    fit_split, val_split = (np.nonzero(np.isfinite(split[indices]) & (weights[indices, ..., None] > 0))
                            for indices in (fit, val))
    splits = np.full((len(test), split.shape[1], N_PERIODS, target.support.shape[1]), np.nan)
    test_split = np.nonzero(np.broadcast_to(target.support[test, None, None, :], splits.shape))
    predictions = []
    for sectors in sector_options:
        raw = splits.copy()
        if len(test_split[0]):
            raw[test_split] = fit_hgb(
                split_rows(source, train[fit], *fit_split, sectors=sectors), split[fit][fit_split],
                split_rows(source, train[val], *val_split, sectors=sectors), split[val][val_split],
                split_rows(target, test, *test_split, sectors=sectors), (0, 1, 2), seed,
                weights[fit][fit_split[:3]], weights[val][val_split[:3]],
            )
        predictions.append(normalise_split(raw, target.support[test]))
    return predictions


def predict(source, train, target, test, seed):
    """Level, shape and split at target intersections, from training profiles of continuous counters."""
    level, shape, split, weights = decompose(source.train_profile[train], source.support[train])
    fit, val = train_test_split(np.arange(len(train)), test_size=HGB_VALIDATION, random_state=seed)
    levels = predict_levels(source, train, target, test, seed, level, fit, val)
    regional = mean_known(shape, 0)
    (splits,) = predict_splits(source, train, target, test, seed, split, weights, fit, val, (True,))
    return levels, regional, splits


def predict_counted(source, train, target, test, seed, levels, shapes):
    """The same factors when the training intersections have only short counts, as in Toronto."""
    _, _, split, weights = decompose(source.train_profile[train, :1], source.support[train])
    fit, val = train_test_split(np.arange(len(train)), test_size=HGB_VALIDATION, random_state=seed)
    fitted = predict_levels(source, train, target, test, seed, levels[train, None], fit, val)
    (splits,) = predict_splits(source, train, target, test, seed, split, weights, fit, val, (True,))
    return fitted, mean_known(shapes[train], 0)[None, :], splits


def count_split(split, counts, slots, support, kappa=SPLIT_KAPPA):
    period = QUARTER_PERIOD[slots]
    counted = np.unique(period)
    totals = np.stack([np.nansum(counts[:, period == p], axis=(0, 1)) for p in counted])
    totals = np.where(support, totals, 0)
    prior = split[0, counted]
    updated = (totals + kappa * prior) / (totals.sum(axis=-1, keepdims=True) + kappa)
    ratio = np.divide(updated, prior, out=np.ones_like(prior), where=prior > 0)
    nearest = np.abs(np.arange(N_PERIODS)[:, None] - counted).argmin(axis=1)
    adjusted = normalise_split(split * ratio[nearest], support)
    adjusted[0, counted] = updated
    return adjusted


def calibrate(level, shape, split, support, counts, slots, weight=1):
    """Correct level and split with the counts. The weight multiplies both shrinkage constants."""
    base = compose(level, shape, split)
    scale = count_scales(counts, base[0, slots], site_level=True, kappa=weight * COUNT_KAPPA)
    adjusted = count_split(split, counts, slots, support, kappa=weight * SPLIT_KAPPA)
    return compose(level * scale, shape, adjusted)


def route_design(fit, target, *, sectors=False):
    """Impute exit-leg attributes using the fitting alternatives only."""
    rank, lanes, speed = fit[:, :3].T
    dest_rank = target[..., 0]
    capacity = np.ones(target.shape[:-1])
    for column, observed, default in ((1, lanes, 2), (2, speed, 50)):
        valid = np.isfinite(observed) & (observed > 0)
        fallback = np.median(observed[valid]) if valid.any() else default
        imputed = np.full(dest_rank.shape, fallback)
        for road_class in np.unique(rank[valid & np.isfinite(rank)]):
            imputed[dest_rank == road_class] = np.median(observed[valid & (rank == road_class)])
        values = target[..., column]
        capacity *= np.where(np.isfinite(values) & (values > 0), values, imputed)
    turn = np.arange(target.shape[1]) % 3
    columns = [np.broadcast_to(turn == column, capacity.shape) for column in (0, 1)]
    columns.append(np.log(capacity / 50))
    if sectors:
        valid = fit[np.isfinite(fit[:, 3]), 3]
        density = np.where(np.isfinite(target[..., 3]), target[..., 3], np.median(valid) if valid.size else 0)
        columns.append(np.log1p(density))
    return np.stack(columns, axis=-1)


def route_scores(design, coef, support):
    scores = np.where(support, design @ coef, -np.inf)
    # An approach with no inventory contributes neither utility nor probability.
    return np.where(support.any(axis=-1, keepdims=True), scores, 0)


def route_split(source, train, target, test, volumes, *, sectors=False):
    """Exit-capacity logit: turning proportions from the roads that each movement leads to.

    volumes: total training volume, (site, movement).
    """
    def attributes(panel, indices):
        road = panel.movement_features[indices, :, 6:9]
        if sectors:
            density = panel.factor_features[1][indices, :, EXIT_ROADKM]
            road = np.concatenate((road, density[..., None]), axis=-1)
        return road

    train_support = source.support[train]
    fit_attributes = attributes(source, train)
    fit_alternatives = fit_attributes[train_support]
    x = route_design(fit_alternatives, fit_attributes, sectors=sectors)
    x = x.reshape(-1, 3, x.shape[-1])
    counts = np.where(train_support, volumes[train], 0).reshape(-1, 3)
    totals = counts.sum(axis=-1, keepdims=True)
    positive = totals[:, 0] > 0
    if not positive.any():
        raise ValueError("Route choice requires positive training movement volumes")
    x, totals, counts = x[positive], totals[positive], counts[positive]
    train_support = train_support.reshape(-1, 3)[positive]
    weight = counts.sum()

    def loss(coef):
        scores = route_scores(x, coef, train_support)
        logp = scores - logsumexp(scores, axis=-1, keepdims=True)
        objective = -(counts * np.where(train_support, logp, 0)).sum() / weight
        residual = np.exp(logp) * totals - counts
        gradient = np.einsum("st,stf->f", residual, x) / weight
        return objective, gradient

    fitted = minimize(loss, np.zeros(x.shape[-1]), jac=True, method="L-BFGS-B",
                      options={"ftol": 1e-12, "gtol": 1e-9})
    if not fitted.success:
        raise RuntimeError(f"Route-choice fit failed: {fitted.message}")
    design = route_design(fit_alternatives, attributes(target, test), sectors=sectors)
    support = target.support[test].reshape(-1, 3)
    scores = route_scores(design.reshape(-1, 3, x.shape[-1]), fitted.x, support)
    shares = np.exp(scores - logsumexp(scores, axis=-1, keepdims=True))
    return np.where(support, shares, np.nan).reshape(target.support[test].shape)
