# Validation protocol

The project uses synthetic data so that implementation checks can be made against known ground truth. Synthetic performance is not evidence of live-market profitability.

## Required checks

### Parameter validity

- Reject negative rates and excitation coefficients.
- Reject non-finite parameters.
- Reject branching matrices with spectral radius greater than or equal to one.
- Check the target-by-source convention with a hand-computed intensity update.

### Event simulation

- Verify reproducibility under a fixed seed.
- Verify sorted event times and marks inside the configured dimension.
- Verify that rejected thinning candidates do not trigger excitation.
- Verify that disabled event types are never emitted.

### Book invariants

- Bid and ask quantities remain positive.
- Best bid is strictly below best ask whenever both sides exist.
- Market orders consume price levels in price order.
- Cancellation never removes more quantity than rests at the selected level.
- An infeasible market order or cancellation is rejected.

### Calibration

- Compare the implemented likelihood against a hand-calculated one-dimensional example.
- Fit a long univariate synthetic sequence with known baseline, branching coefficient and decay.
- Check parameter recovery over multiple seeds rather than relying on one realization.
- Verify that every fitted branching matrix is nonnegative and subcritical.
- Inspect optimizer convergence and report failures instead of silently accepting them.

### Goodness of fit

- Evaluate time-rescaled intervals on unconstrained Hawkes samples generated from known parameters.
- Compare empirical mean and variance with the Exp(1) reference.
- Use the KS statistic as a diagnostic, not as proof that a model is correct.
- Do not apply the unconstrained Hawkes goodness-of-fit test to the book-masked stream without accounting for the state-dependent intensity mask.

## Reproducible experiment

\`\`\`bash
hawkeslob simulate-process --horizon 2000 --seed 7 --output-dir runs/process-7
hawkeslob fit runs/process-7/events.csv --decay 2.0 --output runs/process-7/fit.json
hawkeslob simulate --horizon 120 --seed 7 --output-dir runs/book-7
python -m pytest
\`\`\`

For parameter recovery, use the unconstrained point-process helper with a fixed parameter set, simulate a long sequence, fit with the same fixed decay rate, and repeat across seeds. Report bias and dispersion across replications.

## Claims the project does not make

- It does not claim to reproduce a specific exchange.
- It does not claim exact queue position or individual order matching.
- It does not claim a Hawkes process is the correct model for every order-flow stream.
- It does not claim fitted parameters are identifiable from short samples.
- It does not claim predictive trading power or positive net returns.
