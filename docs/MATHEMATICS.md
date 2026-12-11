# Mathematical specification

## 1. Multivariate exponential Hawkes process

Let there be d event types. The conditional intensity of event type i is

\[
\lambda_i(t)=\mu_i+\sum_{j=1}^{d}\alpha_{ij}\beta
\sum_{t_k<t,\,m_k=j}\exp[-\beta(t-t_k)].
\]

The parameter convention is target-by-source:

- \(\mu_i\) is the baseline intensity of type i.
- \(\alpha_{ij}\) is the integrated increase in type-i intensity caused by one type-j event.
- \(\beta\) is the common exponential decay rate.
- \(m_k\) is the mark of event k.

The branching matrix is \(A=[\alpha_{ij}]\). For a linear Hawkes process with nonnegative kernels, the standard subcriticality condition is

\[
\rho(A)<1,
\]

where \(\rho\) denotes spectral radius. Under this condition, the unconstrained process has finite stationary mean intensity

\[
\bar{\lambda}=(I-A)^{-1}\mu.
\]

The simulator validates this condition when parameters are constructed.

## 2. Recursive state

Define the source-history vector

\[
h_j(t)=\sum_{t_k<t,\,m_k=j}\exp[-\beta(t-t_k)].
\]

Then

\[
\lambda(t)=\mu+\beta A h(t).
\]

Between events, over a time increment \(\Delta\),

\[
h(t+\Delta)=e^{-\beta\Delta}h(t).
\]

After an event of type j,

\[
h(t^+)=h(t^-)+e_j.
\]

These updates avoid rescanning the event history.

## 3. Ogata thinning

At the current time, let the active event types be the types permitted by the current book. Their total intensity is an upper bound until the next accepted event because all excitation terms decay between events.

1. Draw a candidate waiting time from an exponential distribution with rate equal to the current active total intensity.
2. Advance the Hawkes state to the candidate time.
3. Recompute the active total intensity.
4. Accept with probability equal to the candidate total divided by the bound.
5. On acceptance, draw the event mark in proportion to the active component intensities.
6. Excite the state only after an accepted event.

The book mask disables market buys when the ask side is empty, market sells when the bid side is empty, and cancellations on an empty side. Limit orders remain available.

This mask makes the integrated order-book process state-dependent. The spectral-radius condition applies to the unconstrained linear Hawkes kernel; it is not a stationarity proof for the complete book process.

## 4. Point-process likelihood

For observed event times \(t_k\) and marks \(m_k\) over \([0,T]\), the log likelihood is

\[
\ell(\theta)=
\sum_k\log\lambda_{m_k}(t_k)
-\sum_{i=1}^{d}\int_0^T\lambda_i(t)\,dt.
\]

For the shared exponential decay kernel, the compensator is

\[
\sum_i\int_0^T\lambda_i(t)\,dt
=
T\sum_i\mu_i+
\sum_j\left(\sum_i\alpha_{ij}\right)
\sum_{k:m_k=j}\left(1-e^{-\beta(T-t_k)}\right).
\]

The implementation evaluates this expression exactly for a fixed beta.

## 5. Stable parameterization in the fitter

The optimizer uses a nonnegative matrix B and maps it to

\[
A=\frac{B}{1+\rho(B)}.
\]

Since \(\rho(A)=\rho(B)/(1+\rho(B))\), the fitted branching matrix is strictly subcritical. Baseline rates are represented as exponentials of unconstrained optimizer variables.

The common decay rate is fixed during estimation. Joint estimation of all decay and excitation parameters is not attempted.

## 6. Time-rescaling diagnostic

For consecutive event times, compute the integrated total conditional intensity over each inter-event interval:

\[
z_k=\int_{t_{k-1}}^{t_k}\sum_i\lambda_i(s)\,ds.
\]

Under a correctly specified simple point process, these values should behave as independent Exp(1) random variables. The code reports their sample mean, variance and a one-sample Kolmogorov-Smirnov statistic against Exp(1).

Apply this diagnostic to an unconstrained Hawkes sequence or to a model that explicitly accounts for the state-dependent observation mechanism. Applying the unconstrained likelihood directly to book-masked events is a model-misspecification check, not a valid test of the constrained book process.
