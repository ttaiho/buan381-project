###########################################################################
####  REPLICATION SCRIPT (R)                                            ####
####  BUAN / ECON 381 project: benchmarking regression and             ####
####  classification models in sample and out of sample                ####
####                                                                    ####
####  Reproduces every coefficient and error in the page's two          ####
####  benchmark tables (Parts 3 and 7) and two tuning tables (Parts 4    ####
####  and 8), then compares each value with the page's.                 ####
####                                                                    ####
####  Base R only: no packages needed. Run from the project folder:     ####
####      Rscript scripts/replication.R                                 ####
####  (or open it in RStudio, set the working directory to the project  ####
####  folder, and run it section by section)                            ####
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

SETTING <- "seed10_train70_K5"     # change to match another export
KNOTS <- 3; K_REG <- 10; K_CLS <- 15
TIE <- 0.01                        # "nearly tied": within 1% of the lowest CV RMSE

###########################################################################
## 0. LOAD THE DATA, THE PARTITIONS AND THE PAGE'S VALUES                ##
###########################################################################
load_task <- function(task, clean_file){
  d <- read.csv(file.path("data", "clean", clean_file), stringsAsFactors = FALSE)
  part <- read.csv(file.path("data", "partition", paste0(task, "_partition_", SETTING, ".csv")))
  stopifnot(all(d$row_id == part$row_id))            # same row order
  list(d = d, fold = part$fold,                       # 1..K for training rows, 0 for holdout
       train = which(part$fold > 0), hold = which(part$fold == 0))
}
RE <- load_task("realestate", "realestate_clean.csv")
HO <- load_task("hotels", "hotels_clean.csv")
pv <- read.csv(file.path("data", "partition", paste0("page_values_", SETTING, ".csv")), stringsAsFactors = FALSE)
page <- setNames(as.numeric(pv$value), pv$key)

REG_INPUTS <- c("trans_date", "house_age", "mrt_distance", "n_stores", "latitude", "longitude")
CLS_INPUTS <- c("lead_time", "adr", "special_requests", "prev_cancellations",
                "total_nights", "adults", "repeated_guest", "online_ta")
rx <- RE$d$mrt_distance                    # key input
ry <- RE$d$price                           # regression output
rX <- as.matrix(RE$d[, REG_INPUTS])
cy <- HO$d$canceled                        # classification output
cX <- as.matrix(HO$d[, CLS_INPUTS])

# (fitting rows, validation rows) for each fold 1..K, as the page deals them
folds <- function(T){
  lapply(seq_len(max(T$fold)), function(f) list(fit = T$train[T$fold[T$train] != f], val = which(T$fold == f)))
}

###########################################################################
## 1. SHARED HELPERS                                                      ##
###########################################################################
# Standardize with the mean and SD (n - 1) of the given rows
standardizer <- function(X, rows){
  mu <- colMeans(X[rows, , drop = FALSE]); sd <- apply(X[rows, , drop = FALSE], 2, sd); sd[sd == 0] <- 1
  function(A) sweep(sweep(A, 2, mu, "-"), 2, sd, "/")
}
lstsq <- function(A, y) qr.solve(A, y)     # least squares by QR
rmse <- function(pred, y) sqrt(mean((y - pred)^2))
poly_design <- function(z, d) outer(z, 0:d, "^")       # columns 1, z, ..., z^d

# Natural cubic spline features (truncated power form, Hastie, Tibshirani and
# Friedman, Elements of Statistical Learning, eq. 5.4-5.5):
# 1, z, and N_k(z) = d_k(z) - d_{K-1}(z), with
# d_k(z) = [(z - knot_k)^3_+ - (z - knot_K)^3_+] / (knot_K - knot_k)
ns_design <- function(z, knots){
  K <- length(knots); last <- knots[K]
  p3 <- function(t) ifelse(t > 0, t^3, 0)
  dk <- function(k) (p3(z - knots[k]) - p3(z - last)) / (last - knots[k])
  cbind(1, z, sapply(seq_len(K - 2), function(k) dk(k) - dk(K - 1)))
}
# Boundary knots at the min and max; m interior knots at quantiles j/(m+1), type 7
spline_knots <- function(zfit, m){
  sort(unique(c(min(zfit), quantile(zfit, (1:m) / (m + 1), type = 7, names = FALSE), max(zfit))))
}
# Average output of the k nearest fitting rows; ties in distance go to the
# row that comes first in the file (order() by distance, then row position)
knn_predict <- function(X, y, fit, query, k){
  S <- standardizer(X, fit); Zf <- S(X[fit, , drop = FALSE]); Zq <- S(X[query, , drop = FALSE])
  sapply(seq_len(nrow(Zq)), function(r){
    dist <- colSums((t(Zf) - Zq[r, ])^2)
    mean(y[fit][order(dist, fit)[1:k]])
  })
}

###########################################################################
## 2. REGRESSION: THE SEVEN CANDIDATES AND THE BENCHMARK (PARTS 2-3)     ##
###########################################################################
fit_reg <- function(spec, rows){
  kind <- spec$kind
  if (kind %in% c("poly", "spline")){
    mu <- mean(rx[rows]); s <- sd(rx[rows]); z <- function(x) (x - mu) / s   # standardize the key input
    if (kind == "poly"){ design <- function(x) poly_design(z(x), spec$d); extra <- NULL }
    else { knots <- spline_knots(z(rx[rows]), spec$m); design <- function(x) ns_design(z(x), knots); extra <- mu + s * knots }
    b <- lstsq(design(rx[rows]), ry[rows])
    return(list(coef = b, pred = function(idx) drop(design(rx[idx]) %*% b), extra = extra))
  }
  if (kind == "linear"){
    S <- standardizer(rX, rows); A <- function(idx) cbind(1, S(rX[idx, , drop = FALSE]))
    b <- lstsq(A(rows), ry[rows])
    return(list(coef = b, pred = function(idx) drop(A(idx) %*% b), extra = NULL))
  }
  list(coef = numeric(0), pred = function(idx) knn_predict(rX, ry, rows, idx, spec$k), extra = NULL)
}
bench_reg <- function(spec){
  m <- fit_reg(spec, RE$train)
  cv <- mean(sapply(folds(RE), function(f) rmse(fit_reg(spec, f$fit)$pred(f$val), ry[f$val])))
  list(coef = m$coef, extra = m$extra, err_in = rmse(m$pred(RE$train), ry[RE$train]), err_cv = cv,
       err_hold = rmse(m$pred(RE$hold), ry[RE$hold]))
}
REG_SPECS <- list(deg1 = list(kind = "poly", d = 1), deg2 = list(kind = "poly", d = 2), deg3 = list(kind = "poly", d = 3),
                  deg4 = list(kind = "poly", d = 4), spline = list(kind = "spline", m = KNOTS),
                  linear = list(kind = "linear"), knn = list(kind = "knn", k = K_REG))
REG <- lapply(REG_SPECS, bench_reg)

# Optimal degree: lowest cross-validated RMSE; prefer a simpler degree within 1%
cv_deg <- sapply(1:4, function(d) REG[[paste0("deg", d)]]$err_cv)
OPT_DEG <- min(which(cv_deg <= min(cv_deg) * (1 + TIE)))

###########################################################################
## 3. CLASSIFICATION: LPM, LOGIT, PROBIT AND kNN (PARTS 6-7)             ##
###########################################################################
logistic <- function(s) 1 / (1 + exp(-s))
# Logit (Newton) or probit (Fisher scoring) by iteratively reweighted least squares.
# glm() would give the same estimates; this loop also reproduces the page's iteration counts.
irls <- function(A, y, link, tol = 1e-10, max_iter = 100, start = NULL){
  beta <- if (is.null(start)) rep(0, ncol(A)) else start
  F <- if (link == "logit") logistic else pnorm
  for (it in 1:max_iter){
    eta <- drop(A %*% beta); mu <- pmin(pmax(F(eta), 1e-15), 1 - 1e-15)
    dmu <- if (link == "logit") mu * (1 - mu) else pmax(dnorm(eta), 1e-300)
    w <- dmu^2 / (mu * (1 - mu)); z <- eta + (y - mu) / dmu
    new <- drop(solve(crossprod(A, w * A), crossprod(A, w * z)))
    step <- max(abs(new - beta)); beta <- new
    if (step < tol * (1 + max(abs(beta)))) return(list(beta = beta, iters = it))
  }
  list(beta = beta, iters = max_iter)
}
fit_cls <- function(kind, rows, start = NULL){
  S <- standardizer(cX, rows); A <- function(idx) cbind(1, S(cX[idx, , drop = FALSE]))
  if (kind == "lpm"){ b <- lstsq(A(rows), cy[rows]); return(list(coef = b, iters = NA, score = function(idx) drop(A(idx) %*% b))) }
  if (kind %in% c("logit", "probit")){
    f <- irls(A(rows), cy[rows], kind, start = start); F <- if (kind == "logit") logistic else pnorm
    return(list(coef = f$beta, iters = f$iters, score = function(idx) F(drop(A(idx) %*% f$beta))))
  }
  list(coef = numeric(0), iters = NA, score = function(idx) knn_predict(cX, cy, rows, idx, K_CLS))
}
accuracy <- function(score, y, t = 0.5) mean((score >= t) == (y == 1))
auc <- function(score, y){                 # Mann-Whitney AUC, average ranks for ties
  r <- rank(score, ties.method = "average"); n1 <- sum(y == 1); n0 <- length(y) - n1
  if (n1 == 0 || n0 == 0) return(NA)
  (sum(r[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}
bench_cls <- function(kind){
  m <- fit_cls(kind, HO$train); out <- list(coef = m$coef, iters = m$iters)
  out$acc_in <- accuracy(m$score(HO$train), cy[HO$train]); out$auc_in <- auc(m$score(HO$train), cy[HO$train])
  out$acc_hold <- accuracy(m$score(HO$hold), cy[HO$hold]); out$auc_hold <- auc(m$score(HO$hold), cy[HO$hold])
  accs <- c(); aucs <- c(); ps <- c(); py <- c()
  for (f in folds(HO)){
    s <- fit_cls(kind, f$fit, start = if (is.na(m$iters)) NULL else m$coef)$score(f$val)   # folds start from the full-training estimates
    accs <- c(accs, accuracy(s, cy[f$val])); aucs <- c(aucs, auc(s, cy[f$val])); ps <- c(ps, s); py <- c(py, cy[f$val])
  }
  out$acc_cv <- mean(accs)
  out$auc_cv <- if (any(is.na(aucs))) auc(ps, py) else mean(aucs)   # one-class folds (leave-one-out): pool
  out
}
CLS <- lapply(c(lpm = "lpm", logit = "logit", probit = "probit", knn = "knn"), bench_cls)

###########################################################################
## 4. TUNING AND REGULARIZATION (PARTS 4 AND 8)                          ##
###########################################################################
N_LAMBDA <- 30
ridge_grid <- function() c(0, 10^(-4 + 6 * (0:(N_LAMBDA - 1)) / (N_LAMBDA - 1)))
lasso_grid <- function(lmax) c(0, lmax * 10^(-3 + 3 * (0:(N_LAMBDA - 1)) / (N_LAMBDA - 1)))
soft <- function(a, t) sign(a) * max(abs(a) - t, 0)

# Features before the penalty's standardization. Polynomial: powers of
# z = (x - mean) / SD of the fitted rows. Linear: the inputs themselves.
raw_features <- function(kind, rows, idx, d = NULL){
  if (kind == "poly"){ z <- (rx[idx] - mean(rx[rows])) / sd(rx[rows]); return(outer(z, 1:d, "^")) }
  if (kind == "linear_reg") rX[idx, , drop = FALSE] else cX[idx, , drop = FALSE]
}
# Minimize the penalized cost on standardized features
penalized_fit <- function(F_fit, y, ptype, lam, loss, warm = NULL){
  mu <- colMeans(F_fit); s <- apply(F_fit, 2, sd); S <- function(F) sweep(sweep(F, 2, mu, "-"), 2, s, "/")
  X <- S(F_fit); n <- nrow(X); p <- ncol(X)
  if (loss == "mse"){
    ybar <- mean(y); G <- crossprod(X) / n; cc <- drop(crossprod(X, y - ybar)) / n
    if (ptype == "ridge" || lam == 0){
      g <- solve(G + (if (ptype == "ridge") lam else 0) * diag(p), cc)       # (G + lambda I) g = c
    } else {                                                                  # lasso: coordinate descent
      g <- if (is.null(warm)) rep(0, p) else warm
      for (sweep_ in 1:10000){
        maxd <- 0
        for (j in 1:p){ s_j <- cc[j] - sum(G[j, -j] * g[-j]); new <- soft(s_j, lam / 2) / G[j, j]; maxd <- max(maxd, abs(new - g[j])); g[j] <- new }
        if (maxd < 1e-13) break
      }
    }
    return(list(b0 = ybar, g = drop(g), S = S, warm = drop(g)))
  }
  # logit: Newton steps on the penalized cross-entropy (ridge), or IRLS with coordinate descent (lasso)
  if (is.null(warm)){ b0 <- log(mean(y) / (1 - mean(y))); g <- rep(0, p) } else { b0 <- warm[1]; g <- warm[-1] }
  for (outer_ in 1:200){
    eta <- b0 + drop(X %*% g); m <- logistic(eta); w <- pmax(m * (1 - m), 1e-12); z <- eta + (y - m) / w
    old <- c(b0, g)
    if (ptype == "ridge" || lam == 0){
      D <- cbind(1, X); A <- crossprod(D, w * D) / n
      diag(A)[-1] <- diag(A)[-1] + (if (ptype == "ridge") 2 * lam else 0)
      sol <- drop(solve(A, crossprod(D, w * z) / n)); b0 <- sol[1]; g <- sol[-1]
    } else {
      r <- z - b0 - drop(X %*% g); xx <- colSums(w * X^2) / n
      for (sweep_ in 1:5000){
        nb0 <- b0 + sum(w * r) / sum(w); r <- r - (nb0 - b0); maxd <- abs(nb0 - b0); b0 <- nb0
        for (j in 1:p){
          new <- soft(sum(w * X[, j] * r) / n + xx[j] * g[j], lam) / xx[j]; dj <- new - g[j]
          if (dj != 0){ r <- r - dj * X[, j]; g[j] <- new }
          maxd <- max(maxd, abs(dj))
        }
        if (maxd < 1e-13) break
      }
    }
    if (max(abs(c(b0, g) - old)) < 1e-11) break
  }
  list(b0 = b0, g = g, S = S, warm = c(b0, g))
}
# Smallest lambda that sets every lasso coefficient to zero
lasso_max <- function(F_fit, y, loss){
  X <- scale(F_fit); cmax <- max(abs(crossprod(X, y - mean(y)))) / length(y)
  (if (loss == "mse") 2 else 1) * cmax
}
evaluate <- function(task, pred, y){
  if (task == "reg") return(list(err = rmse(pred, y)))
  a <- accuracy(pred, y); list(err = 1 - a, acc = a, auc = auc(pred, y))
}
cv_summary <- function(task, folds_eval, pool_s, pool_y){
  out <- list(err = mean(sapply(folds_eval, `[[`, "err")))
  if (task == "cls"){
    out$acc <- mean(sapply(folds_eval, `[[`, "acc")); aucs <- sapply(folds_eval, `[[`, "auc")
    out$auc <- if (any(is.na(aucs))) auc(pool_s, pool_y) else mean(aucs)
  }
  out
}
tune_penalized <- function(task, kind, ptype, loss, d = NULL){
  T <- if (task == "reg") RE else HO; y <- if (task == "reg") ry else cy
  Ftr <- raw_features(kind, T$train, T$train, d)
  grid <- if (ptype == "ridge") ridge_grid() else lasso_grid(lasso_max(Ftr, y[T$train], loss))
  to_score <- function(v) if (loss == "mse") v else logistic(v)
  path <- list(); warm <- NULL
  for (i in seq_along(grid)){
    f <- penalized_fit(Ftr, y[T$train], ptype, grid[i], loss, warm); warm <- f$warm
    pred <- to_score(f$b0 + drop(f$S(raw_features(kind, T$train, T$hold, d)) %*% f$g))
    path[[i]] <- list(value = grid[i], coef = c(f$b0, f$g), hold = evaluate(task, pred, y[T$hold]), folds = list(), ps = c(), py = c())
  }
  for (fo in folds(T)){
    Ff <- raw_features(kind, fo$fit, fo$fit, d); w <- NULL
    for (i in seq_along(grid)){
      f <- penalized_fit(Ff, y[fo$fit], ptype, grid[i], loss, w); w <- f$warm
      pr <- to_score(f$b0 + drop(f$S(raw_features(kind, fo$fit, fo$val, d)) %*% f$g))
      path[[i]]$folds[[length(path[[i]]$folds) + 1]] <- evaluate(task, pr, y[fo$val])
      path[[i]]$ps <- c(path[[i]]$ps, pr); path[[i]]$py <- c(path[[i]]$py, y[fo$val])
    }
  }
  lapply(path, function(r){ r$cv <- cv_summary(task, r$folds, r$ps, r$py); r })
}
tune_knn <- function(task, ks){
  T <- if (task == "reg") RE else HO; y <- if (task == "reg") ry else cy; X <- if (task == "reg") rX else cX
  lapply(ks, function(k){
    fe <- list(); ps <- c(); py <- c()
    for (fo in folds(T)){ pr <- knn_predict(X, y, fo$fit, fo$val, k); fe[[length(fe) + 1]] <- evaluate(task, pr, y[fo$val]); ps <- c(ps, pr); py <- c(py, y[fo$val]) }
    list(value = k, hold = evaluate(task, knn_predict(X, y, T$train, T$hold, k), y[T$hold]), cv = cv_summary(task, fe, ps, py))
  })
}
tune_knots <- function() lapply(1:5, function(m){ r <- bench_reg(list(kind = "spline", m = m)); list(value = m, cv = list(err = r$err_cv), hold = list(err = r$err_hold)) })
# Lowest cross-validated error; exact ties go to the simpler setting (larger lambda or k, fewer knots)
tuned_index <- function(path, simpler_is_later){
  best <- 1
  for (i in seq_along(path)){ e <- path[[i]]$cv$err; b <- path[[best]]$cv$err
    if (e < b || (e == b && simpler_is_later && i > best)) best <- i }
  best
}

TUNE <- list(
  "reg.poly_ridge"   = list(path = tune_penalized("reg", "poly", "ridge", "mse", OPT_DEG), later = TRUE, default = 0),
  "reg.poly_lasso"   = list(path = tune_penalized("reg", "poly", "lasso", "mse", OPT_DEG), later = TRUE, default = 0),
  "reg.spline_knots" = list(path = tune_knots(), later = FALSE, default = KNOTS),
  "reg.linear_ridge" = list(path = tune_penalized("reg", "linear_reg", "ridge", "mse"), later = TRUE, default = 0),
  "reg.linear_lasso" = list(path = tune_penalized("reg", "linear_reg", "lasso", "mse"), later = TRUE, default = 0),
  "reg.knn_k"        = list(path = tune_knn("reg", 1:30), later = TRUE, default = K_REG),
  "cls.lpm_ridge"    = list(path = tune_penalized("cls", "linear_cls", "ridge", "mse"), later = TRUE, default = 0),
  "cls.lpm_lasso"    = list(path = tune_penalized("cls", "linear_cls", "lasso", "mse"), later = TRUE, default = 0),
  "cls.logit_ridge"  = list(path = tune_penalized("cls", "linear_cls", "ridge", "logit"), later = TRUE, default = 0),
  "cls.logit_lasso"  = list(path = tune_penalized("cls", "linear_cls", "lasso", "logit"), later = TRUE, default = 0),
  "cls.knn_k"        = list(path = tune_knn("cls", seq(1, 51, 2)), later = TRUE, default = K_CLS))
# The probit is not regularized: penalized probit is not offered by glmnet or
# scikit-learn, so the page marks it "not applicable".

###########################################################################
## 5. COMPARE WITH THE PAGE                                               ##
###########################################################################
mine <- c(reg.select.optimal_degree = OPT_DEG)
for (nm in names(REG)){ r <- REG[[nm]]
  if (length(r$coef)) mine[paste0("reg.coef.", nm, ".", seq_along(r$coef) - 1)] <- r$coef
  mine[paste0("reg.err.", nm, c(".in", ".cv", ".hold"))] <- c(r$err_in, r$err_cv, r$err_hold) }
mine[paste0("reg.knot_m.", seq_along(REG$spline$extra) - 1)] <- REG$spline$extra
for (nm in names(CLS)){ r <- CLS[[nm]]
  if (length(r$coef)) mine[paste0("cls.coef.", nm, ".", seq_along(r$coef) - 1)] <- r$coef
  for (s in c("in", "cv", "hold")){ mine[paste0("cls.acc.", nm, ".", s)] <- r[[paste0("acc_", s)]]; mine[paste0("cls.auc.", nm, ".", s)] <- r[[paste0("auc_", s)]] } }
for (key in names(TUNE)){ X <- TUNE[[key]]; path <- X$path; t <- path[[tuned_index(path, X$later)]]
  before <- if (X$default == 0) path[[1]] else path[[which(sapply(path, `[[`, "value") == X$default)]]
  pre <- paste0("tune.", key); mine[paste0(pre, ".value")] <- t$value
  if (startsWith(key, "reg")) mine[paste0(pre, c(".cv", ".hold_before", ".hold_after"))] <- c(t$cv$err, before$hold$err, t$hold$err)
  else mine[paste0(pre, c(".cv_acc", ".acc_before", ".acc_after", ".auc_before", ".auc_after"))] <- c(t$cv$acc, before$hold$acc, t$hold$acc, before$hold$auc, t$hold$auc)
  if (!is.null(t$coef)) mine[paste0(pre, ".coef.", seq_along(t$coef) - 1)] <- t$coef }

# A difference "beyond three significant digits": more than half a unit in the
# third significant digit of the page's value (relative difference > 0.0005).
keys <- names(page)[!startsWith(names(page), "settings.")]
sv <- unname(mine[keys]); pv_ <- unname(page[keys]); diff <- sv - pv_
flag <- is.na(sv) | (abs(diff) > 5e-4 * abs(pv_) & abs(diff) > 1e-9)
check <- data.frame(quantity = keys, R = signif(sv, 8), page = signif(pv_, 8), difference = signif(diff, 3), flag = ifelse(flag, "CHECK", ""))
options(width = 140); print(check, row.names = FALSE)
cat(sprintf("\n%d values compared; %d differ from the page beyond three significant digits.\n", length(keys), sum(flag)))
cat(sprintf("Largest absolute difference: %.3g\n", max(abs(diff), na.rm = TRUE)))
cat(sprintf("Iterations to converge: logit %d, probit %d\n", CLS$logit$iters, CLS$probit$iters))
write.csv(data.frame(quantity = keys, R = sv, page = pv_, difference = diff, flag = check$flag),   # full precision on disk
          file.path("data", "partition", paste0("replication_check_R_", SETTING, ".csv")), row.names = FALSE)

# R and Python agree with each other (acceptance test 5): if the Python script has
# been run, compare the two scripts' values directly.
py_file <- file.path("data", "partition", paste0("replication_check_python_", SETTING, ".csv"))
if (file.exists(py_file)){
  py <- read.csv(py_file, stringsAsFactors = FALSE); py_v <- setNames(py$python, py$quantity)
  d_rp <- sv - unname(py_v[keys])
  cat(sprintf("R against Python: largest absolute difference %.3g; %d values beyond three significant digits.\n",
              max(abs(d_rp), na.rm = TRUE), sum(abs(d_rp) > 5e-4 * abs(pv_) & abs(d_rp) > 1e-9, na.rm = TRUE)))
}
