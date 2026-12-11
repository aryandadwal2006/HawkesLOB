# HawkesLOB

A synthetic limit-order-book simulator driven by a multivariate exponential Hawkes process.

The project studies how self-exciting order flow interacts with book state. It includes a six-event order-flow model, a price-time-agnostic aggregate book, fixed-decay maximum-likelihood calibration, time-rescaling diagnostics, a command-line interface, and tests with known synthetic ground truth.

It is a research simulator, not an exchange emulator and not evidence of a profitable trading strategy.

## Model

The event types are:

| Index | Event | Book action |
|---:|---|---|
| 0 | `limit_bid` | Add a bid limit order |
| 1 | `limit_ask` | Add an ask limit order |
| 2 | `market_buy` | Consume ask liquidity |
| 3 | `market_sell` | Consume bid liquidity |
| 4 | `cancel_bid` | Cancel resting bid quantity |
| 5 | `cancel_ask` | Cancel resting ask quantity |

For event type \(i\), the conditional intensity is

\[
\lambda_i(t)=\mu_i+\sum_{j=1}^{d}\alpha_{ij}\beta
\sum_{t_k<t,\,m_k=j}e^{-\beta(t-t_k)}.
\]

Here \(\mu_i>0\) is the baseline rate, \(\alpha_{ij}\geq0\) is the integrated excitation from event type \(j\) to type \(i\), and \(\beta>0\) is the common exponential decay rate. The process is stationary when the spectral radius of the branching matrix \(A=[\alpha_{ij}]\) is below one.

The simulator uses Ogata thinning. Event types that are impossible in the current book state have zero effective intensity. This state-dependent feasibility mask is an explicit modelling choice: the resulting marked event process is not an unconstrained stationary Hawkes process.

## Install

Python 3.10 or newer is required.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

On Windows, activate the environment with `.venv\\Scripts\\activate`.

## Run a simulation

```bash
hawkeslob simulate --horizon 120 --seed 7 --output-dir runs/example
```

This writes:

- `events.csv`: event time, type, quantity, execution/addition price, and before/after book state.
- `summary.json`: event counts and basic book statistics.
- `parameters.json`: the parameters used by the simulation.

Generate an unconstrained marked Hawkes sequence for calibration and parameter-recovery experiments:

```bash
hawkeslob simulate-process --horizon 2000 --seed 7 --output-dir runs/process
hawkeslob fit runs/process/events.csv --decay 2.0 --output runs/process/fit.json
```

The fitter estimates baseline rates and a stable nonnegative branching matrix. The common decay parameter is fixed because estimating all excitation and decay parameters jointly can be poorly conditioned on short event sequences. The unconstrained process command is the appropriate input for the point-process likelihood.

The separate `simulate` command generates a book-masked event stream. Fitting the unconstrained likelihood to that stream is only a diagnostic baseline because the book mask changes the observation intensities.

The same commands are available through `python -m hawkeslob`.

## Tests

```bash
python -m pytest
```

Tests cover parameter validation, branching-matrix stability, exponential intensity decay, book invariants, reproducibility, likelihood evaluation, calibration, and time-rescaling calculations.

## Repository layout

```text
src/hawkeslob/
  book.py          Aggregate limit order book
  calibration.py   Fixed-decay Hawkes maximum likelihood
  cli.py           simulate and fit commands
  config.py        Validated parameter and simulation settings
  diagnostics.py   Time-rescaling and model diagnostics
  events.py        Event types and event records
  hawkes.py        Exponential Hawkes state and Ogata thinning
  metrics.py       Simulation summaries
  simulator.py     Hawkes/book integration
tests/
docs/
examples/
```

## Scope and limitations

- The book is an aggregate price-level book. It does not model individual order IDs, FIFO queue position, hidden liquidity, exchange-specific matching rules, or network latency.
- Limit-order prices are placed at the current best level or at a configurable number of ticks behind it. Market orders sweep available levels.
- Order sizes and limit offsets are synthetic marks. The default mark distributions are deliberately simple and configurable.
- The common exponential decay rate is used for all event-type interactions.
- The Hawkes branching matrix is constrained to be stable during fitting. The book feasibility mask makes the integrated book simulator state-dependent.
- Synthetic parameter recovery validates implementation under the specified data-generating process. It does not establish that the model describes a live venue or produces positive net returns.

## References

1. Bacry, E., Mastromatteo, I., and Muzy, J.-F. (2015). *Hawkes processes in finance*. Market Microstructure and Liquidity, 1(1). [DOI](https://doi.org/10.1142/S2382626615500057).
2. Huang, W., Lehalle, C.-A., and Rosenbaum, M. (2015). *Simulating and Analyzing Order Book Data: The Queue-Reactive Model*. Journal of the American Statistical Association, 110(509). [DOI](https://doi.org/10.1080/01621459.2014.982278).
3. Cont, R., Kukanov, A., and Stoikov, S. (2014). *The Price Impact of Order Book Events*. Journal of Financial Econometrics, 12(1), 47-88. [DOI](https://doi.org/10.1093/jjfinec/nbt003).
4. Ogata, Y. (1981). *On Lewis' simulation method for point processes*. IEEE Transactions on Information Theory, 27(1), 23-31. [DOI](https://doi.org/10.1109/TIT.1981.1056305).
