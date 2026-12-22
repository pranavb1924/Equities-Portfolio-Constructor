# Equities Portfolio Constructor

**Build, explain and verify portfolios from real market data.** Pick any stocks and any period, and the app computes three classic portfolios in closed form: Minimum-Norm, Global Minimum-Variance and Mean-Variance Optimal. It guides you through every step of the math, checks each result on the server, and shows you the code that produced it.

![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-pandas-013243?logo=numpy&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![React 19](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)
![TypeScript](https://img.shields.io/badge/TypeScript-strict-3178C6?logo=typescript&logoColor=white)
![PostgreSQL 16](https://img.shields.io/badge/PostgreSQL-16-4169E1?logo=postgresql&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)

![Step 5 of the app: the mean-variance problem, its closed-form solution and the risk-aversion slider, next to the six-step guide](docs/screenshots/hero-mean-variance.webp)

<sub>The final project of the Equities team in INFO 7374 Trading System Engineering, Fall 2026. Everything runs locally in a few minutes: see <a href="#run-it-locally">Run it locally</a>.</sub>

## Highlights

- **Exact solutions.** Each portfolio comes from its closed-form solution, computed with linear solves. No optimisation library is involved: SciPy appears only in the tests, to cross-check the formulas.
- **Every result verified.** The server tests each portfolio against the property that defines it, using the real numbers: the weights sum to 1, the first-order condition holds, the factor exposures are exact. On the default data every check passes to within about 10⁻¹⁵.
- **Guided from tickers to weights.** Six steps, each saying what is computed and why. Every formula is on screen, every term has a hover definition, and every chart can switch to a table.
- **The code next to the result.** "Show the code" opens the Python that ran on the server, served by the live API. Beside it, an animation steps through the same computation with your own numbers.
- **One request, every answer.** A single `POST /api/analysis` returns the GMVP, the mean-variance portfolio for 81 values of λ and the Minimum-Norm portfolio for each of the five factors, so changing the method or λ afterwards is instant.
- **Production-shaped.** Accounts with bcrypt and JWT, expiring reviewer links, an audit trail and a PostgreSQL price cache; Docker and Caddy (automatic HTTPS) on AWS, the interface on Netlify; 169 automated tests.
- **A lean front end.** React and TypeScript with no chart, math or component library: the charts are hand-written SVG, and the formulas and syntax highlighting are built in.

**Contents:** [The three portfolios](#the-three-portfolios) · [A tour of the app](#a-tour-of-the-app) · [Architecture](#architecture) · [Run it locally](#run-it-locally) · [Tests](#tests-and-quality-checks) · [Deployment](#deployment) · [Data, conventions and limits](#data-conventions-and-limits) · [Repository layout](#repository-layout) · [Credits](#credits)

## The three portfolios

With N stocks and K = 5 factors: μ is the vector of mean daily returns (N), Σ the covariance matrix of daily returns (N × N), **1** the vector of ones, B the factor-loading matrix (K × N, one row per factor) and e<sub>k</sub> the k-th unit vector.

| Portfolio | The question it answers | Problem | Solution |
|---|---|---|---|
| **Global Minimum-Variance (GMVP)** | Of all fully invested portfolios, which one has the least risk? | $`\min_w\; w^\top\Sigma w \;\;\text{s.t.}\;\; w^\top\mathbf{1}=1`$ | $`w=\dfrac{\Sigma^{-1}\mathbf{1}}{\mathbf{1}^\top\Sigma^{-1}\mathbf{1}}`$ |
| **Mean-Variance Optimal** | Which portfolio gives the best trade-off between return and risk for my risk aversion λ? | $`\max_w\; w^\top\mu-\tfrac{\lambda}{2}\,w^\top\Sigma w \;\;\text{s.t.}\;\; w^\top\mathbf{1}=1`$ | $`w=\tfrac{1}{\lambda}\,\Sigma^{-1}(\mu-\gamma\mathbf{1}),\;\;\gamma=\tfrac{A-\lambda}{C}`$ |
| **Minimum-Norm** | What is the smallest portfolio exposed to exactly one factor and to no other? | $`\min_w\; w^\top w \;\;\text{s.t.}\;\; Bw=e_k`$ | $`w=B^\top(BB^\top)^{-1}e_k`$ |

Here $`A=\mathbf{1}^\top\Sigma^{-1}\mu`$ and $`C=\mathbf{1}^\top\Sigma^{-1}\mathbf{1}`$; this γ makes the weights sum to 1 for every λ. Substituting it splits the mean-variance portfolio into the GMVP plus a zero-cost tilt:

```math
w(\lambda) = w_{\mathrm{GMVP}} + \frac{z}{\lambda}, \qquad z = \Sigma^{-1}\mu - \frac{A}{C}\,\Sigma^{-1}\mathbf{1}, \qquad \mathbf{1}^\top z = 0
```

A small λ is aggressive; as λ grows, the portfolio slides down the efficient frontier towards the GMVP. The Minimum-Norm portfolio has exposure 1 to the chosen factor k and 0 to the other four (Bw = e<sub>k</sub>). It has no budget constraint, so its weights need not sum to 1.

No inverse matrix is ever formed: every Σ⁻¹v is a call to `np.linalg.solve`, made after checking that Σ is square, symmetric, finite and not numerically singular. Short selling is allowed, so negative weights are short positions. The formulas live in [`src/portfolio_lib/portfolios.py`](src/portfolio_lib/portfolios.py).

### Verified on the actual numbers

Every analysis runs these checks on the server and shows them in the interface:

| Portfolio | Checks |
|---|---|
| GMVP | The weights sum to 1 · every stock adds the same marginal risk, (Σw)<sub>i</sub> = 1/C · its variance is below that of all 600 random fully invested portfolios |
| Mean-Variance | The weights sum to 1 · the first-order condition μ − λΣw = γ**1** holds for every stock · the portfolio lies on the analytic efficient frontier |
| Minimum-Norm | The exposure to the target factor is exactly 1 · the exposure to every other factor is 0 · the weights equal the minimum-norm solution of an independent solver (`np.linalg.lstsq`) |

On the default data every residual is at the level of floating-point rounding: for example, the first-order condition holds to 4 × 10⁻¹⁹, and the Minimum-Norm weights match the independent solver to 3 × 10⁻¹⁵.

### Example: the default eight stocks, 2021–2025

| | Minimum-Norm (Mkt-RF) | GMVP | Mean-Variance (λ = 10) | Equal weight |
|---|---:|---:|---:|---:|
| Expected return, per year | 17.5% | 14.2% | 32.2% | 23.1% |
| Volatility, per year | 25.2% | 12.1% | 18.1% | 15.7% |
| Sharpe ratio | 0.65 | 0.90 | 1.60 | 1.26 |
| Value-at-Risk (1 day, 95%) | 2.51% | 1.15% | 1.77% | 1.53% |
| Expected shortfall (1 day, 95%) | 3.33% | 1.68% | 2.44% | 2.21% |
| Maximum drawdown | 33.7% | 13.5% | 19.7% | 20.7% |
| Gross leverage | 2.26× | 1.06× | 1.66× | 1.00× |
| Net exposure | 32.8% | 100% | 100% | 100% |

AAPL, MSFT, JPM, XOM, JNJ, PG, KO and NVDA from 5 January 2021 to 31 December 2025 (1,254 trading days), as the app's step 6 reports them. The figures are in-sample: each portfolio is measured on the same returns it was fitted to, which flatters the optimised ones. The GMVP has the lowest risk on every measure. The mean-variance portfolio buys its higher return with leverage. The Minimum-Norm portfolio is a pure factor position rather than a fully invested portfolio, so its net exposure is only 33%.

## A tour of the app

The interface is a guide of six steps. Steps 3 to 6 open once the portfolios are built, and every step begins with what it does and why it matters.

| Step | What you do and see |
|---|---|
| **1 · Choose the stocks** | Type tickers (several at once), remove them, or quick-add common ones: 2 to 30 stocks. |
| **2 · Choose the period** | Set the dates or pick a preset (2021–2025, or the last 3, 5 or 10 years), then build the portfolios. |
| **3 · Look at the data** | How adjusted prices become daily returns, and the growth of \$1, \$100, \$1,000 or \$10,000 in each stock; any stock opens in full. |
| **4 · Estimate the inputs** | μ and volatility for each stock, the correlation heatmap, the condition number of Σ, the risk-free rate, and the Fama-French loadings B with robust t-statistics and R². |
| **5 · Build the portfolio** | Switch between the three methods: the formula, the weights, eight risk measures, each stock's share of the risk, the efficient frontier and the checks. A slider sets λ, and buttons pick the Minimum-Norm target factor. |
| **6 · Compare and verify** | All three portfolios side by side with an equal-weight benchmark: the measures, the weights, the frontier and every check. |

<table>
  <tr>
    <td width="50%"><img src="docs/screenshots/data-growth.webp" alt="Step 3: the growth of one dollar in each of the eight default stocks"></td>
    <td width="50%"><img src="docs/screenshots/estimates-correlations.webp" alt="Step 4: the correlation heatmap of the eight stocks"></td>
  </tr>
  <tr>
    <td align="center"><sub>Step 3 · the growth of &#36;1 in each stock</sub></td>
    <td align="center"><sub>Step 4 · how the stocks move together</sub></td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/screenshots/compare-efficient-frontier.webp" alt="Step 6: the efficient frontier with the GMVP, the mean-variance portfolio, equal weight and 600 random portfolios"></td>
    <td width="50%"><img src="docs/screenshots/compare-checks.webp" alt="Step 6: every verification check passing for all three portfolios"></td>
  </tr>
  <tr>
    <td align="center"><sub>Step 6 · the efficient frontier</sub></td>
    <td align="center"><sub>Step 6 · every check, for every portfolio</sub></td>
  </tr>
</table>

### Show the code

Every result has a **Show the code** button. It opens a full-screen window with two halves. On the left is the Python function that computed the result, with its file and line numbers. The running API reads it with `inspect` and serves it at `GET /api/source/{topic}`, so the window always shows the code that is actually deployed. On the right, an animation runs the same computation with your own numbers and highlights the line behind each step. There are eight topics: the request pipeline, prices to returns, μ and Σ, the factor regressions, the GMVP, the mean-variance family, the Minimum-Norm portfolio and the verification checks.

![The code window for the GMVP: the server's Python on the left, the linear solve animated with the default stocks on the right](docs/screenshots/show-the-code.webp)

### The Architecture page

The **Architecture** link opens two diagrams of the application itself. *Components* shows what runs where. *Requests and method calls* draws each of the six requests the interface makes as a sequence diagram, with one arrow per method call. Select a call to see its code in two halves: where the call is made, and how it is handled. A test ([`sources.test.ts`](frontend/src/content/architecture/sources.test.ts)) copies that code from the repository and fails whenever a function it shows changes.

![The Architecture page tracing the "Build the portfolios" request call by call, from the button to the database](docs/screenshots/architecture-requests.webp)

### Also in the app

- **Guideline window.** Lists every requirement of the course's project guideline, each with a link to the step and the code that meets it.
- **Reviewer links.** Instructors open a personal, expiring link and are signed in with the `reviewer` role. No password is needed.
- **Light and dark themes**, candlesticks of made-up prices behind the sign-in page, and a step guide that docks to a rail of step numbers.

<details>
<summary><b>More screenshots</b></summary>
<br>
<table>
  <tr>
    <td width="50%"><img src="docs/screenshots/estimates-factor-loadings.webp" alt="Step 4: the Fama-French factor loadings with t-statistics and R squared"></td>
    <td width="50%"><img src="docs/screenshots/portfolio-minimum-norm.webp" alt="Step 5: the Minimum-Norm portfolio with its target-factor buttons"></td>
  </tr>
  <tr>
    <td align="center"><sub>Step 4 · the factor loadings B</sub></td>
    <td align="center"><sub>Step 5 · the Minimum-Norm portfolio</sub></td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/screenshots/compare-side-by-side.webp" alt="Step 6: the three portfolios and equal weight compared on eight measures"></td>
    <td width="50%"><img src="docs/screenshots/guideline.webp" alt="The Guideline window listing each requirement and where the app meets it"></td>
  </tr>
  <tr>
    <td align="center"><sub>Step 6 · side by side</sub></td>
    <td align="center"><sub>The Guideline window</sub></td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/screenshots/dark-theme.webp" alt="Step 5 in the dark theme"></td>
    <td width="50%"><img src="docs/screenshots/sign-in.webp" alt="The sign-in page over moving candlesticks"></td>
  </tr>
  <tr>
    <td align="center"><sub>The dark theme</sub></td>
    <td align="center"><sub>Sign-in</sub></td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/screenshots/architecture-components.webp" alt="The Architecture page's components diagram: browser, Netlify, Caddy, FastAPI, the engine, the factor file, PostgreSQL and Yahoo Finance"></td>
    <td width="50%"></td>
  </tr>
  <tr>
    <td align="center"><sub>Architecture · what runs where</sub></td>
    <td></td>
  </tr>
</table>
</details>

## Architecture

```mermaid
flowchart TB
    netlify["Netlify<br/>static build"]
    subgraph browser["Browser"]
        ui["React + TypeScript<br/>six-step guide"]
    end
    subgraph ec2["AWS EC2 · Docker Compose"]
        caddy["Caddy<br/>HTTPS · Let's Encrypt"]
        api["FastAPI<br/>portfolio_api"]
        engine["Portfolio engine<br/>portfolio_lib · NumPy · pandas"]
        db[("PostgreSQL 16<br/>users · prices · runs · audit")]
        ff[("Fama-French<br/>five-factor file")]
    end
    yahoo["Yahoo Finance<br/>via yfinance"]

    netlify -- "app files" --> ui
    ui -- "HTTPS · JSON · Bearer token" --> caddy
    caddy -- "reverse proxy" --> api
    api -- "calls" --> engine
    api -- "SQL" --> db
    engine -- "reads" --> ff
    engine -- "missing prices only" --> yahoo
```

| Layer | Where | What it does |
|---|---|---|
| **Engine** | [`src/portfolio_lib/`](src/portfolio_lib) | Prices, returns, estimation, the factor regressions, the three portfolios, risk measures and the frontier. Pure Python with NumPy and pandas: it knows nothing about the web and is tested on its own. |
| **API** | [`backend/portfolio_api/`](backend/portfolio_api) | A FastAPI service: sign-in and reviewer links, the analysis endpoint, the source endpoint behind the code windows, the price cache, the audit trail, and a command-line tool for accounts and cache warming. |
| **Interface** | [`frontend/`](frontend) | React 19 and TypeScript in strict mode, built with Vite. All the explanatory text lives in `frontend/src/content/`. |

### API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/health` | Health check (no sign-in needed) |
| `POST` | `/api/auth/sign-in` | A username or email and a password, exchanged for a 12-hour session token |
| `POST` | `/api/auth/review` | A reviewer link, exchanged for a session |
| `GET` | `/api/auth/me` | The signed-in user |
| `GET` | `/api/meta` | The defaults and limits the interface starts from |
| `POST` | `/api/analysis` | Every portfolio for the chosen stocks and period, with the intermediate steps and checks |
| `GET` | `/api/analysis/runs` | The signed-in user's 20 most recent analyses |
| `GET` | `/api/source/{topic}` | The source of the functions behind a result |

FastAPI serves interactive documentation at `/docs`. The database has four tables: `users`, `prices`, `analysis_runs` and `audit_events`.

### Security

- Passwords are stored only as bcrypt hashes (12 rounds). Sessions are JWTs (HS256) that last 12 hours.
- A reviewer link is a signed token that expires (after 30 days by default). It sits after the `#` in the URL, so browsers never send it to a server or write it to a log. Changing `APP_SECRET_KEY` revokes every link at once.
- Every route other than the health check and the two sign-in routes needs a valid token, and the tests check each of them. Sign-ins, reviewer links and analyses are recorded in the audit trail.
- In production the API refuses to start with the development key, or with any key shorter than 32 bytes.
- CORS admits only the interface's origin. Caddy adds HSTS; Netlify adds anti-framing, `nosniff`, referrer and permissions headers.
- The API container runs as an unprivileged user, and only Caddy can reach it. Dependencies are locked in `uv.lock` (which also ignores package releases newer than a set date) and `package-lock.json`.

## Run it locally

You need Python 3.11+ with [uv](https://docs.astral.sh/uv/), and Node 22. No database server is needed: without `APP_DATABASE_URL`, the API keeps its data in a local SQLite file (`data/app.db`). Point `APP_DATABASE_URL` at PostgreSQL to use that instead.

```bash
# 1. The API, on http://127.0.0.1:8000 (interactive docs at /docs)
uv sync
cp .env.example .env      # works as it is for local development
uv run uvicorn portfolio_api.main:create_app --factory --reload

# 2. An account (asks for a password of at least 10 characters)
uv run python -m portfolio_api.cli create-user --username demo --name "Demo User"

# 3. The interface, on http://localhost:5173 (in a second terminal)
cd frontend
npm ci
npm run dev
```

Open http://localhost:5173 and sign in with the account from step 2. The first analysis downloads prices from Yahoo Finance; later ones read them from the database.

**Reviewer link.** `uv run python -m portfolio_api.cli review-link --name "Course Reviewer" --days 30` prints a link that signs its holder in with the `reviewer` role, with no password.

**Notebooks.** The research notebooks run from top to bottom on a fresh clone:

```bash
uv run --with jupyter --with matplotlib jupyter lab notebooks/
```

Pick the Python 3 kernel when Jupyter asks: the notebooks were saved with a custom kernel name.

## Tests and quality checks

```bash
uv run pytest                                  # engine and API: 94 tests, no network or database server needed
uv run ruff check src backend tests            # lint
uv run ruff format --check src backend tests   # formatting

cd frontend
npm run typecheck                              # TypeScript in strict mode
npm test                                       # interface: 75 tests (Vitest)
npm run format:check                           # Prettier
npm run build
```

All of these pass. The tests cover:

- **the formulas:** each closed form against a numerical optimiser (SciPy), and each optimality condition: the GMVP's equal marginal risk, the mean-variance budget and first-order condition, and the Minimum-Norm portfolio's exact exposures and smallest norm;
- **the frontier:** its formulas, the GMVP-plus-tilt decomposition, and the frontier lying above every random portfolio;
- **the factor model:** parsing the French file, recovering known loadings, rejecting collinear factors, and periods that run past the factor data;
- **the data pipeline:** ticker cleaning, invalid tickers, the sample-size guards, the price cache, and refreshes that replace a whole history;
- **the API:** sign-in, reviewer links, access control on every route, the analysis response and the source endpoint;
- **the interface:** the API client, the code-window tours and syntax highlighting, the architecture flows and their copies of the code, and the number-formatting and scale helpers.

After changing a function that the Architecture page shows, refresh its copy with `npx vitest run -u src/content/architecture` (in `frontend/`), and check that its explanation in `src/content/architecture/blocks.ts` still describes it.

## Deployment

For the class presentation the app ran on AWS and Netlify. It was live for two days, cost about \$0.34 in total, and was then shut down.

- **API.** One EC2 `t4g.small` instance (ARM, Ubuntu 24.04) ran Docker Compose with three containers: the API image (Python 3.12, two Uvicorn workers, an unprivileged user), PostgreSQL 16, and Caddy. Caddy obtained a Let's Encrypt certificate by itself for the instance's `sslip.io` hostname, so no domain was needed.
- **Interface.** It was built locally with `VITE_API_URL` set to the API's address and uploaded to Netlify. [`netlify.toml`](netlify.toml) adds single-page routing, security headers, and long-lived caching for fingerprinted files.

To deploy it again:

```bash
# On an EC2 instance with Docker (security group: ports 80 and 443 open, 22 for your own address)
git clone https://github.com/pranavb1924/Equities-Portfolio-Constructor.git
cd Equities-Portfolio-Constructor/deploy
cp .env.example .env    # set API_DOMAIN=<a-b-c-d>.sslip.io (the public IP with dashes), APP_SECRET_KEY,
                        # LOCAL_DB_PASSWORD, APP_DATABASE_URL (host "db"), APP_CORS_ORIGINS, APP_FRONTEND_URL
docker compose --profile local-db up -d --build
docker compose exec api python -m portfolio_api.cli create-user --username <name> --name "<Full Name>"
docker compose exec api python -m portfolio_api.cli warm-cache    # pre-load prices: Yahoo throttles cloud servers

# On your own machine, from the repository root
(cd frontend && VITE_API_URL=https://<a-b-c-d>.sslip.io npm run build)
netlify deploy --prod --no-build --dir frontend/dist
```

To use Amazon RDS and a domain of your own instead, set `APP_DATABASE_URL` to the RDS database and `API_DOMAIN` to a DNS name that points at the instance, and leave out `--profile local-db`. [`deploy/docker-compose.yml`](deploy/docker-compose.yml) and [`deploy/.env.example`](deploy/.env.example) describe every setting.

## Data, conventions and limits

- **Prices.** Adjusted daily closes from Yahoo Finance via yfinance, cached in the `prices` table (the notebooks use `data/prices.csv`). When a ticker is refreshed, its whole history is replaced, never spliced, because adjusted prices are re-based after every dividend.
- **Factors.** Kenneth French's daily five-factor file in [`data/factors/`](data/factors) (1 July 1963 to 31 August 2026), converted from percent to decimals. A period that runs past the file uses the overlapping days for the loadings, and the app says so.
- **Returns.** Daily simple returns for μ and Σ, because a portfolio's simple return is exactly the weighted sum of its stocks'. Raw daily log returns, ln(1 + r), with an intercept, for the factor regressions; the risk-free rate is neither subtracted nor used as a regressor.
- **Estimates.** The sample mean and covariance, and ordinary least squares for the factor loadings, with heteroskedasticity-robust (HC1) t-statistics. Everything is computed on daily data and annualised only for display (× 252, × √252).
- **Risk measures.** The Sharpe ratio above the average one-month T-bill rate, charging that rate on the money invested (RF · 1ᵀw), so that it also suits the Minimum-Norm portfolio; 1-day historical Value-at-Risk and expected shortfall at 95%; maximum drawdown; gross leverage; net exposure; and each stock's share of the risk.
- **Guards.** 2 to 30 stocks, at least 60 trading days, and more days than stocks. Σ must be symmetric, finite and not singular; above a condition number of 10¹⁰ a notice warns that the weights are sensitive. B needs at least as many stocks as factors, and loadings that are not collinear.
- **Grids.** 81 values of λ, spaced logarithmically from 1 to 10,000 (the default is 10), and 600 random fully invested portfolios for the frontier chart.

**Limits.** All the figures are in-sample: there is no out-of-sample backtest, and no transaction costs. Expected returns are estimated far less precisely than covariances, so the mean-variance weights change much more than the GMVP's when the window moves; step 4 points this out. Short selling is unconstrained, as the closed forms assume.

## Repository layout

```
src/portfolio_lib/       engine: prices, returns, estimation, factors, portfolios, metrics, frontier
backend/portfolio_api/   FastAPI service: settings, models, security, routers, audit trail, CLI
frontend/src/            React app: steps/, charts/, code/ (code windows), architecture/, content/ (all text)
tests/                   pytest suite for the engine and the API
notebooks/               research notebooks: 01 data, 02 GMVP, 03 mean-variance
data/factors/            Fama-French five-factor daily file
deploy/                  Docker Compose and Caddy configuration for AWS
docs/screenshots/        the images in this README
Dockerfile               the API image
netlify.toml             the interface's build, routing and headers
```

## Credits

The final project of the Equities team in INFO 7374 Trading System Engineering, Fall 2026.

- **Pranav B** ([@pranavb1924](https://github.com/pranavb1924)) built the web application: the engine package, the FastAPI service, the React interface, the tests and the deployment on AWS and Netlify.
- **Krittivasan VJ** ([@KrittivasanVJ](https://github.com/KrittivasanVJ)) wrote the research notebooks 01 to 03 and the first engine module, `src/portfolio_lib.py`. The package replaced that module but kept its interface, so notebook 01 still runs on it. His later work, more notebooks and a Streamlit app, is in the [team repository](https://github.com/KrittivasanVJ/Equities_PortFolioConstruction_Optimization).

Market data comes from Yahoo Finance through [yfinance](https://github.com/ranaroussi/yfinance); factor data from the [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html).
