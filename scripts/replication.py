###########################################################################
####  REPLICATION SCRIPT (PYTHON)                                       ####
####  BUAN / ECON 381 project: benchmarking regression and             ####
####  classification models in sample and out of sample                ####
####                                                                    ####
####  Reproduces every coefficient and error in the page's two          ####
####  benchmark tables (Parts 3 and 7) and two tuning tables (Parts 4    ####
####  and 8), then compares each value with the page's.                 ####
####                                                                    ####
####  Requires numpy, pandas and scipy. Run from the project folder:    ####
####      python scripts/replication.py                                 ####
###########################################################################
#
# Inputs (all in data/):
#   clean/realestate_clean.csv, clean/hotels_clean.csv      the cleaned data
#   partition/<task>_partition_seed10_train70_K5.csv        training / holdout
#        rows and folds, exported from the page (Parts 3 and 7). The page
#        draws them with its own random number generator, so the scripts load
#        them instead of re-drawing the split.
#   partition/page_values_seed10_train70_K5.csv             the page's values
#        (Replication section, "Download this page's values")
#
# Conventions, the same as the page:
#   * Inputs are standardized with the mean and SD (n - 1) of the rows a model
#     is fitted on: the training partition for in-sample and holdout errors,
#     the K - 1 fitting folds inside cross-validation.
#   * Cross-validated error = the average of the K fold errors.
#   * kNN: Euclidean distance on standardized inputs; ties in distance go to
#     the row that comes first in the data file.
#   * Logit and probit: iteratively reweighted least squares from beta = 0,
#     stopping when no coefficient moves by more than 1e-10 (relative).
#   * Ridge / lasso: cost (1/n) sum of squared errors (or the average
#     cross-entropy for the logit) + lambda * sum b_j^2 (ridge) or
#     + lambda * sum |b_j| (lasso); the intercept is not penalized.

import os
import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SETTING = "seed10_train70_K5"            # change to match another export
KNOTS, K_REG, K_CLS = 3, 10, 15          # page defaults: interior knots, kNN k
TIE = 0.01                               # "nearly tied": within 1% of the lowest CV RMSE

###########################################################################
## 0. LOAD THE DATA, THE PARTITIONS AND THE PAGE'S VALUES                ##
###########################################################################
def path(*p):
    return os.path.join(ROOT, *p)

def load(task, clean_file):
    d = pd.read_csv(path("data", "clean", clean_file))
    part = pd.read_csv(path("data", "partition", f"{task}_partition_{SETTING}.csv"))
    assert (d["row_id"].values == part["row_id"].values).all(), "row order differs"
    fold = part["fold"].values                     # 1..K for training rows, 0 for holdout
    train = np.where(fold > 0)[0]                  # positions, ascending
    hold = np.where(fold == 0)[0]
    return d, fold, train, hold

re_d, re_fold, re_train, re_hold = load("realestate", "realestate_clean.csv")
ho_d, ho_fold, ho_train, ho_hold = load("hotels", "hotels_clean.csv")
page = pd.read_csv(path("data", "partition", f"page_values_{SETTING}.csv")).set_index("key")["value"].astype(float).to_dict()

REG_INPUTS = ["trans_date", "house_age", "mrt_distance", "n_stores", "latitude", "longitude"]
CLS_INPUTS = ["lead_time", "adr", "special_requests", "prev_cancellations",
              "total_nights", "adults", "repeated_guest", "online_ta"]
rx = re_d["mrt_distance"].values.astype(float)     # key input
ry = re_d["price"].values.astype(float)            # regression output
rX = re_d[REG_INPUTS].values.astype(float)
cy = ho_d["canceled"].values.astype(float)         # classification output
cX = ho_d[CLS_INPUTS].values.astype(float)

def folds(fold, train):
    """(fitting rows, validation rows) for each fold 1..K, as the page deals them."""
    K = fold.max()
    for f in range(1, K + 1):
        yield train[fold[train] != f], np.where(fold == f)[0]

mean = lambda v: sum(v) / len(v)                   # plain left-to-right sum, as the page

###########################################################################
## 1. SHARED HELPERS                                                      ##
###########################################################################
def standardizer(X, rows):
    """Mean and SD (n - 1) of the given rows; returns a function applying them."""
    mu = X[rows].mean(axis=0)
    sd = X[rows].std(axis=0, ddof=1)
    sd[sd == 0] = 1.0
    return lambda A: (A - mu) / sd

def lstsq(A, y):
    """Least squares by QR (numpy's SVD-based solver gives the same answer)."""
    return np.linalg.lstsq(A, y, rcond=None)[0]

def rmse(pred, y):
    return float(np.sqrt(np.mean((y - pred) ** 2)))

def poly_design(z, d):
    """Columns 1, z, z^2, ..., z^d."""
    return np.column_stack([z ** k for k in range(d + 1)])

def ns_design(z, knots):
    """Natural cubic spline features (truncated power form, Hastie, Tibshirani
    and Friedman, Elements of Statistical Learning, eq. 5.4-5.5):
    1, z, and N_k(z) = d_k(z) - d_{K-1}(z), with
    d_k(z) = [(z - knot_k)^3_+ - (z - knot_K)^3_+] / (knot_K - knot_k)."""
    last = knots[-1]
    p3 = lambda t: np.where(t > 0, t ** 3, 0.0)
    d = lambda k: (p3(z - knots[k]) - p3(z - last)) / (last - knots[k])
    cols = [np.ones_like(z), z] + [d(k) - d(len(knots) - 2) for k in range(len(knots) - 2)]
    return np.column_stack(cols)

def spline_knots(zfit, m):
    """Boundary knots at the min and max; m interior knots at quantiles j/(m+1)
    (type 7, numpy's default, the same as R's)."""
    ks = [zfit.min()] + [np.quantile(zfit, j / (m + 1)) for j in range(1, m + 1)] + [zfit.max()]
    return np.unique(ks)                           # sorted; duplicate knots dropped

def knn_predict(X, y, fit, query, k):
    """Average output of the k nearest fitting rows. Ties in distance go to the
    row that comes first in the file (np.lexsort sorts by distance, then row)."""
    S = standardizer(X, fit)
    Zf, Zq = S(X[fit]), S(X[query])
    out = np.empty(len(query))
    for r, q in enumerate(Zq):
        dist = ((Zf - q) ** 2).sum(axis=1)
        order = np.lexsort((fit, dist))[:k]
        out[r] = y[fit][order].mean()
    return out

###########################################################################
## 2. REGRESSION: THE SEVEN CANDIDATES AND THE BENCHMARK (PARTS 2-3)     ##
###########################################################################
def fit_reg(spec, rows):
    """Fit one regression model on `rows`; return (coefficients, predict, extra)."""
    kind = spec[0]
    if kind in ("poly", "spline"):
        mu, sd = rx[rows].mean(), rx[rows].std(ddof=1)         # standardize the key input
        z = lambda x: (x - mu) / sd
        if kind == "poly":
            design = lambda x: poly_design(z(x), spec[1])
            extra = None
        else:
            knots = spline_knots(z(rx[rows]), spec[1])
            design = lambda x: ns_design(z(x), knots)
            extra = mu + sd * knots                               # knots in meters
        b = lstsq(design(rx[rows]), ry[rows])
        return b, (lambda idx: design(rx[idx]) @ b), extra
    if kind == "linear":
        S = standardizer(rX, rows)
        A = lambda idx: np.column_stack([np.ones(len(idx)), S(rX[idx])])
        b = lstsq(A(rows), ry[rows])
        return b, (lambda idx: A(idx) @ b), None
    if kind == "knn":
        return np.array([]), (lambda idx: knn_predict(rX, ry, rows, idx, spec[1])), None

def bench_reg(spec):
    b, pred, extra = fit_reg(spec, re_train)
    e_in = rmse(pred(re_train), ry[re_train])
    e_hold = rmse(pred(re_hold), ry[re_hold])
    e_cv = mean([rmse(fit_reg(spec, fi)[1](va), ry[va]) for fi, va in folds(re_fold, re_train)])
    return dict(coef=b, extra=extra, err_in=e_in, err_cv=e_cv, err_hold=e_hold)

REG_SPECS = {"deg1": ("poly", 1), "deg2": ("poly", 2), "deg3": ("poly", 3), "deg4": ("poly", 4),
             "spline": ("spline", KNOTS), "linear": ("linear",), "knn": ("knn", K_REG)}
REG = {name: bench_reg(spec) for name, spec in REG_SPECS.items()}

# Optimal degree: lowest cross-validated RMSE; prefer a simpler degree within 1%.
cv_deg = {d: REG[f"deg{d}"]["err_cv"] for d in range(1, 5)}
best = min(cv_deg.values())
OPT_DEG = min(d for d in cv_deg if cv_deg[d] <= best * (1 + TIE))

###########################################################################
## 3. CLASSIFICATION: LPM, LOGIT, PROBIT AND kNN (PARTS 6-7)             ##
###########################################################################
logistic = lambda s: 1.0 / (1.0 + np.exp(-s))

def irls(A, y, link, tol=1e-10, max_iter=100, start=None):
    """Logit (Newton) or probit (Fisher scoring) by iteratively reweighted least
    squares. The page uses the same updates, so the iteration counts agree."""
    beta = np.zeros(A.shape[1]) if start is None else start.copy()
    F = logistic if link == "logit" else norm.cdf
    for it in range(1, max_iter + 1):
        eta = A @ beta
        mu = np.clip(F(eta), 1e-15, 1 - 1e-15)
        dmu = mu * (1 - mu) if link == "logit" else np.maximum(norm.pdf(eta), 1e-300)
        w = dmu ** 2 / (mu * (1 - mu))
        z = eta + (y - mu) / dmu
        new = np.linalg.solve(A.T @ (w[:, None] * A), A.T @ (w * z))
        step = np.max(np.abs(new - beta))
        beta = new
        if step < tol * (1 + np.max(np.abs(beta))):
            return beta, it
    return beta, max_iter

def fit_cls(kind, rows, start=None):
    """Fit one classifier on `rows`; return (coefficients, score, iterations).
    The score is the predicted probability (the fitted value for the LPM)."""
    S = standardizer(cX, rows)
    A = lambda idx: np.column_stack([np.ones(len(idx)), S(cX[idx])])
    if kind == "lpm":
        b = lstsq(A(rows), cy[rows])
        return b, (lambda idx: A(idx) @ b), None
    if kind in ("logit", "probit"):
        b, it = irls(A(rows), cy[rows], kind, start=start)
        F = logistic if kind == "logit" else norm.cdf
        return b, (lambda idx: F(A(idx) @ b)), it
    return np.array([]), (lambda idx: knn_predict(cX, cy, rows, idx, K_CLS)), None

def accuracy(score, y, t=0.5):
    return float(np.mean((score >= t) == (y == 1)))

def auc(score, y):
    """Mann-Whitney AUC with average ranks for ties."""
    r = rankdata(score)
    n1 = (y == 1).sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))

def bench_cls(kind):
    b, score, it = fit_cls(kind, ho_train)
    out = dict(coef=b, iters=it,
               acc_in=accuracy(score(ho_train), cy[ho_train]), auc_in=auc(score(ho_train), cy[ho_train]),
               acc_hold=accuracy(score(ho_hold), cy[ho_hold]), auc_hold=auc(score(ho_hold), cy[ho_hold]))
    accs, aucs, pool_s, pool_y = [], [], [], []
    for fi, va in folds(ho_fold, ho_train):
        s = fit_cls(kind, fi, start=b if it else None)[1](va)  # folds start from the full-training estimates
        accs.append(accuracy(s, cy[va])); aucs.append(auc(s, cy[va]))
        pool_s += list(s); pool_y += list(cy[va])
    out["acc_cv"] = mean(accs)
    # A fold with one class has no AUC (always so with leave-one-out): pool the predictions.
    out["auc_cv"] = auc(np.array(pool_s), np.array(pool_y)) if any(np.isnan(aucs)) else mean(aucs)
    return out

CLS = {kind: bench_cls(kind) for kind in ["lpm", "logit", "probit", "knn"]}

###########################################################################
## 4. TUNING AND REGULARIZATION (PARTS 4 AND 8)                          ##
###########################################################################
N_LAMBDA = 30
def ridge_grid():
    return np.r_[0.0, 10.0 ** (-4 + 6 * np.arange(N_LAMBDA) / (N_LAMBDA - 1))]
def lasso_grid(lmax):
    return np.r_[0.0, lmax * 10.0 ** (-3 + 3 * np.arange(N_LAMBDA) / (N_LAMBDA - 1))]
soft = lambda a, t: np.sign(a) * max(abs(a) - t, 0.0)

def raw_features(kind, rows, idx, d=None):
    """Features before the penalty's standardization. Polynomial: powers of
    z = (x - mean) / SD of the fitted rows. Linear: the inputs themselves."""
    if kind == "poly":
        mu, sd = rx[rows].mean(), rx[rows].std(ddof=1)
        z = (rx[idx] - mu) / sd
        return np.column_stack([z ** k for k in range(1, d + 1)])
    X = rX if kind == "linear_reg" else cX
    return X[idx]

def penalized_fit(F_fit, y, ptype, lam, loss, warm=None):
    """Minimize the penalized cost on standardized features. Returns
    (b0, g, standardize, warm start for the next lambda)."""
    mu, sd = F_fit.mean(axis=0), F_fit.std(axis=0, ddof=1)
    S = lambda F: (F - mu) / sd
    X = S(F_fit); n, p = X.shape
    if loss == "mse":
        ybar = mean(list(y))
        G = X.T @ X / n; c = X.T @ (y - ybar) / n
        if ptype == "ridge" or lam == 0:
            g = np.linalg.solve(G + (lam if ptype == "ridge" else 0) * np.eye(p), c)   # (G + lambda I) g = c
        else:                                                                           # lasso: coordinate descent
            g = np.zeros(p) if warm is None else warm.copy()
            for _ in range(10000):
                maxd = 0.0
                for j in range(p):
                    s = c[j] - G[j] @ g + G[j, j] * g[j]
                    new = soft(s, lam / 2) / G[j, j]
                    maxd = max(maxd, abs(new - g[j])); g[j] = new
                if maxd < 1e-13:
                    break
        return ybar, g, S, g
    # logit: Newton steps on the penalized cross-entropy (ridge), or IRLS with
    # coordinate descent inside (lasso)
    if warm is None:
        b0, g = np.log(y.mean() / (1 - y.mean())), np.zeros(p)
    else:
        b0, g = warm[0], warm[1:].copy()
    for _ in range(200):
        eta = b0 + X @ g; m = logistic(eta); w = np.maximum(m * (1 - m), 1e-12)
        z = eta + (y - m) / w
        old = np.r_[b0, g]
        if ptype == "ridge" or lam == 0:
            D = np.column_stack([np.ones(n), X])
            A = D.T @ (w[:, None] * D) / n
            A[1:, 1:] += (2 * lam if ptype == "ridge" else 0) * np.eye(p)
            sol = np.linalg.solve(A, D.T @ (w * z) / n); b0, g = sol[0], sol[1:]
        else:
            r = z - b0 - X @ g; xx = (w[:, None] * X ** 2).sum(axis=0) / n
            for _ in range(5000):
                nb0 = b0 + (w * r).sum() / w.sum(); r -= nb0 - b0; maxd = abs(nb0 - b0); b0 = nb0
                for j in range(p):
                    new = soft((w * X[:, j] * r).sum() / n + xx[j] * g[j], lam) / xx[j]
                    dj = new - g[j]
                    if dj != 0:
                        r -= dj * X[:, j]; g[j] = new
                    maxd = max(maxd, abs(dj))
                if maxd < 1e-13:
                    break
        if np.max(np.abs(np.r_[b0, g] - old)) < 1e-11:
            break
    return b0, g, S, np.r_[b0, g]

def lasso_max(F_fit, y, loss):
    """Smallest lambda that sets every lasso coefficient to zero."""
    X = (F_fit - F_fit.mean(axis=0)) / F_fit.std(axis=0, ddof=1)
    c = np.abs(X.T @ (y - y.mean())) / len(y)
    return (2 if loss == "mse" else 1) * c.max()

def evaluate(task, pred, y):
    if task == "reg":
        return dict(err=rmse(pred, y))
    a = accuracy(pred, y)
    return dict(err=1 - a, acc=a, auc=auc(pred, y))

def tune_penalized(task, kind, ptype, loss, d=None):
    """Error of every lambda in sample, by cross-validation and on the holdout."""
    X, y, fold, train, hold = (None, ry, re_fold, re_train, re_hold) if task == "reg" else (None, cy, ho_fold, ho_train, ho_hold)
    Ftr = raw_features(kind, train, train, d)
    grid = ridge_grid() if ptype == "ridge" else lasso_grid(lasso_max(Ftr, y[train], loss))
    to_score = lambda v: v if loss == "mse" else logistic(v)
    path, warm = [], None
    for lam in grid:
        b0, g, S, warm = penalized_fit(Ftr, y[train], ptype, lam, loss, warm)
        pred = lambda idx: to_score(b0 + S(raw_features(kind, train, idx, d)) @ g)
        path.append(dict(value=lam, coef=np.r_[b0, g], hold=evaluate(task, pred(hold), y[hold]), folds=[], pool=([], [])))
    for fi, va in folds(fold, train):
        Ff, w = raw_features(kind, fi, fi, d), None
        for row, lam in zip(path, grid):
            b0, g, S, w = penalized_fit(Ff, y[fi], ptype, lam, loss, w)
            pr = to_score(b0 + S(raw_features(kind, fi, va, d)) @ g)
            row["folds"].append(evaluate(task, pr, y[va])); row["pool"][0].extend(pr); row["pool"][1].extend(y[va])
    for row in path:
        row["cv"] = cv_summary(task, row)
    return path

def cv_summary(task, row):
    out = dict(err=mean([f["err"] for f in row["folds"]]))
    if task == "cls":
        out["acc"] = mean([f["acc"] for f in row["folds"]])
        aucs = [f["auc"] for f in row["folds"]]
        out["auc"] = auc(np.array(row["pool"][0]), np.array(row["pool"][1])) if any(np.isnan(aucs)) else mean(aucs)
    return out

def tune_knn(task, ks):
    X, y, fold, train, hold = (rX, ry, re_fold, re_train, re_hold) if task == "reg" else (cX, cy, ho_fold, ho_train, ho_hold)
    path = []
    for k in ks:
        row = dict(value=k, hold=evaluate(task, knn_predict(X, y, train, hold, k), y[hold]), folds=[], pool=([], []))
        for fi, va in folds(fold, train):
            pr = knn_predict(X, y, fi, va, k)
            row["folds"].append(evaluate(task, pr, y[va])); row["pool"][0].extend(pr); row["pool"][1].extend(y[va])
        row["cv"] = cv_summary(task, row)
        path.append(row)
    return path

def tune_knots():
    path = []
    for m in range(1, 6):
        r = bench_reg(("spline", m))
        path.append(dict(value=m, cv=dict(err=r["err_cv"]), hold=dict(err=r["err_hold"])))
    return path

def tuned_index(path, simpler_is_later):
    """Lowest cross-validated error; exact ties go to the simpler setting
    (larger lambda or k, fewer knots)."""
    best = 0
    for i, row in enumerate(path):
        e, b = row["cv"]["err"], path[best]["cv"]["err"]
        if e < b or (e == b and simpler_is_later and i > best):
            best = i
    return best

TUNE = {}
TUNE["reg.poly_ridge"] = (tune_penalized("reg", "poly", "ridge", "mse", OPT_DEG), True, 0)
TUNE["reg.poly_lasso"] = (tune_penalized("reg", "poly", "lasso", "mse", OPT_DEG), True, 0)
TUNE["reg.spline_knots"] = (tune_knots(), False, KNOTS)
TUNE["reg.linear_ridge"] = (tune_penalized("reg", "linear_reg", "ridge", "mse"), True, 0)
TUNE["reg.linear_lasso"] = (tune_penalized("reg", "linear_reg", "lasso", "mse"), True, 0)
TUNE["reg.knn_k"] = (tune_knn("reg", list(range(1, 31))), True, K_REG)
TUNE["cls.lpm_ridge"] = (tune_penalized("cls", "linear_cls", "ridge", "mse"), True, 0)
TUNE["cls.lpm_lasso"] = (tune_penalized("cls", "linear_cls", "lasso", "mse"), True, 0)
TUNE["cls.logit_ridge"] = (tune_penalized("cls", "linear_cls", "ridge", "logit"), True, 0)
TUNE["cls.logit_lasso"] = (tune_penalized("cls", "linear_cls", "lasso", "logit"), True, 0)
TUNE["cls.knn_k"] = (tune_knn("cls", list(range(1, 52, 2))), True, K_CLS)
# The probit is not regularized: penalized probit is not offered by glmnet or
# scikit-learn, so the page marks it "not applicable".

###########################################################################
## 5. COMPARE WITH THE PAGE                                               ##
###########################################################################
mine = {"reg.select.optimal_degree": OPT_DEG}
for name, r in REG.items():
    for j, b in enumerate(r["coef"]):
        mine[f"reg.coef.{name}.{j}"] = b
    for s in ["in", "cv", "hold"]:
        mine[f"reg.err.{name}.{s}"] = r[f"err_{s}"]
for j, k in enumerate(REG["spline"]["extra"]):
    mine[f"reg.knot_m.{j}"] = k
for kind, r in CLS.items():
    for j, b in enumerate(r["coef"]):
        mine[f"cls.coef.{kind}.{j}"] = b
    for s in ["in", "cv", "hold"]:
        mine[f"cls.acc.{kind}.{s}"] = r[f"acc_{s}"]; mine[f"cls.auc.{kind}.{s}"] = r[f"auc_{s}"]
for key, (path_, later, default) in TUNE.items():
    t = path_[tuned_index(path_, later)]
    before = path_[0] if default == 0 else next(r for r in path_ if r["value"] == default)
    pre = "tune." + key
    mine[pre + ".value"] = t["value"]
    if key.startswith("reg"):
        mine[pre + ".cv"] = t["cv"]["err"]; mine[pre + ".hold_before"] = before["hold"]["err"]; mine[pre + ".hold_after"] = t["hold"]["err"]
    else:
        mine[pre + ".cv_acc"] = t["cv"]["acc"]
        mine[pre + ".acc_before"] = before["hold"]["acc"]; mine[pre + ".acc_after"] = t["hold"]["acc"]
        mine[pre + ".auc_before"] = before["hold"]["auc"]; mine[pre + ".auc_after"] = t["hold"]["auc"]
    if "coef" in t:
        for j, b in enumerate(t["coef"]):
            mine[f"{pre}.coef.{j}"] = b

# A difference "beyond three significant digits": more than half a unit in the
# third significant digit of the page's value (relative difference > 0.0005).
rows, flagged = [], 0
for key, pv in page.items():
    if key.startswith("settings."):
        continue
    sv = mine.get(key, float("nan"))
    diff = sv - pv
    bad = not np.isfinite(sv) or (abs(diff) > 5e-4 * abs(pv) and abs(diff) > 1e-9)
    flagged += bad
    rows.append((key, sv, pv, diff, "CHECK" if bad else ""))
table = pd.DataFrame(rows, columns=["quantity", "python", "page", "difference", "flag"])
pd.set_option("display.max_rows", None); pd.set_option("display.width", 140)
print(table.to_string(index=False, float_format=lambda v: f"{v:.8g}"))
print(f"\n{len(rows)} values compared; {flagged} differ from the page beyond three significant digits.")
print(f"Largest absolute difference: {table['difference'].abs().max():.3g}")
print(f"Iterations to converge: logit {CLS['logit']['iters']}, probit {CLS['probit']['iters']}")
table.to_csv(path("data", "partition", f"replication_check_python_{SETTING}.csv"), index=False)

# R and Python agree with each other (acceptance test 5): if the R script has
# been run, compare the two scripts' values directly.
r_file = path("data", "partition", f"replication_check_R_{SETTING}.csv")
if os.path.exists(r_file):
    rv = pd.read_csv(r_file).set_index("quantity")["R"]
    d_rp = table.set_index("quantity")["python"] - rv
    pvals = table.set_index("quantity")["page"]
    n_bad = int(((d_rp.abs() > 5e-4 * pvals.abs()) & (d_rp.abs() > 1e-6)).sum())
    print(f"Python against R: largest absolute difference {d_rp.abs().max():.3g}; {n_bad} values beyond three significant digits.")
