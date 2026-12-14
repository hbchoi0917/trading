# Options Trading Automation

**End-to-end automated pipeline for selling vertical put credit spreads — from screening to execution to position management.**

[![CI](https://github.com/hbchoi0917/trading/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/hbchoi0917/trading/actions/workflows/ci.yml)
[![Streamlit](https://img.shields.io/badge/Streamlit-Live-FF4B4B?logo=streamlit&logoColor=white)](https://options-trading-dash.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/)
[![Tastytrade](https://img.shields.io/badge/Tastytrade-SDK%20v12-purple.svg)](https://tastytrade.com)
[![License](https://img.shields.io/badge/license-Personal%20Use-red.svg)](LICENSE)

**English** | [한국어](README.ko.md)

---

## What's in this repo

| Folder | Description |
|--------|-------------|
| [`options-screener/`](options-screener/) | **Demo screener** — scans a watchlist for put credit spread entry signals using RSI, Bollinger Bands, IV Rank, IV/HV ratio, and an earnings blackout before and after announcements. Ranks passing signals, flags same-day clusters, and outputs a signals CSV. |
| [`options-analysis/`](options-analysis/) | **Trade analysis** — pipeline + charts for analyzing personal options trade history (P&L, ticker breakdown, strategy split, efficiency). See its own [README](options-analysis/README.md). |
| [`options-dbt/streamlit_app/`](options-dbt/streamlit_app/) | **Live dashboard** — interactive 3-page Streamlit app (DuckDB + Plotly). [**→ Open Dashboard**](https://options-trading-dash.streamlit.app/) |
| [`deploy/`](deploy/) | **Server setup** — one-command Ubuntu EC2 setup, cron wrappers, log rotation. |

---

## Overview

This pipeline automates the full lifecycle of a put credit spread strategy:

1. **Screen** — identify high-probability entry candidates using 10+ technical and volatility indicators
2. **Execute** — place vertical spread orders on Tastytrade during peak intraday liquidity windows, when bid-ask spreads are tightest (market-open and near-close entries are avoided — inflated IV and wide spreads degrade fill quality)
3. **Monitor** — auto-close positions at profit target or DTE threshold
4. **Alert** — send Gmail notifications on every entry, close, and error event
5. **Covered Calls** — separate alert module for manual CC management on Fidelity positions

```mermaid
flowchart LR
    A[📡 Screen] --> B[⚡ Execute]
    B --> C[👁 Monitor]
    C -->|profit target<br/>or DTE hit| D[✅ Close]
    C -->|still open| C
    B --> E[🔔 Alert]
    D --> E
```

Designed to run unattended on a cloud server (AWS EC2).

> **Project status:** the strategy ran for 18 months as a manual, discretionary
> book and is now automated. Automation is rolling out to real money through a
> deliberate **minimal-size gate** (single lowest-risk name, one contract, a hard
> cap on concurrent positions and on risk concentrated in any single name) that
> validates one full entry → hold → close lifecycle before any scaling — a
> milestone the system has now reached, with multiple unattended cycles
> completed. The tradeable name set and risk budget have since scaled up
> gradually, each expansion checked against real trading history rather than
> assumed. See [Live-Trading Safety](#broker-environments--live-trading-safety).

> **Note:** The screener in this repo is a **demo / educational baseline**. The full production system (broker integration, order execution, position monitoring, cron-scheduled deployment) runs in a private repository. See the [customization notes](options-screener/screener.py) at the top of `screener.py` for what's needed to build a complete system.

---

## Screening Logic

Tickers are organized into tiers by liquidity and volatility profile, and
RSI and Bollinger Band thresholds shift automatically across four VIX regimes
(LOW / NORMAL / ELEVATED / HIGH). Which entry path a name takes depends on
whether it is cleared for trading:

```mermaid
flowchart TD
    T[Candidate ticker] --> Q{Status}
    Q -->|Cleared for trading| S["Simple condition:<br/>volatility + IV dual-pass<br/>+ earnings, overheat, risk-cap gates"]
    Q -->|Under observation| H["Full pattern:<br/>oversold dip in an uptrend<br/>(screened and priced, never ordered)"]
    Q -->|Broad-market index| I["Trend confirmation<br/>+ IV dual-pass only"]
```

- **Names cleared for trading (most of the tradable list)** — enter on a
  volatility condition plus the premium (IV dual-pass), earnings, overheat and
  risk-cap gates. This was a deliberate trade of directional selectivity for
  entry frequency, and it means the live book behaves close to an always-on
  premium-selling position in the tradable list. Whether to restore a trend or
  selloff gate is an open question under review, not a settled design.
- **Names under observation** — the full directional-timing pattern (hourly
  RSI oversold, Bollinger position, long-term trend) on top of the same gates.
  They are screened and priced but never ordered; each refusal records what
  would have been traded, so the cost of excluding a name is measurable.
- **Broad-market indices** — European-style, cash-settled options carry no early
  assignment risk, so RSI timing is dropped as an entry gate; entries require
  only long-term trend confirmation plus the IV dual-pass filter. For a premium
  seller on an index, IV Rank (not RSI position) is what determines whether there
  is edge to capture.

### Methodology Notes

- **Hourly RSI, not daily** — on large down days, daily RSI can read neutral
  (~50) while hourly RSI correctly shows oversold. Daily RSI reflects
  yesterday's close; hourly reflects what the market is doing right now. For
  intraday entry decisions, hourly is the right timeframe (falls back to
  daily if intraday data is unavailable).
- **Real-time intraday patch** — today's OHLCV bar is updated with live
  intraday data before screening, so signals reflect current prices rather
  than yesterday's close.
- **Index screening differs from equities** — for broad-market indices with
  European-style, cash-settled options (no early assignment risk), RSI is
  not used as an entry gate. RSI is a directional-trader tool; for premium
  sellers, IV Rank determines whether there is edge to capture. Index
  entries require only trend confirmation (long-term moving average) plus
  the IV dual-pass filter.
- **IV dual-pass filter, and its limits** — Pass 1 compares today's implied
  volatility with a 52-week range; Pass 2 compares it with recent realized
  volatility (IV/HV ratio). Two limits are stated plainly. First, the free
  data source has no history of implied volatility, so the 52-week range is
  that of *realized* volatility: the "rank" is an approximation and reads
  higher than a true IV Rank. Second, in practice the IV/HV ratio does most
  of the filtering; after a selloff the rank passes almost everywhere. If IV
  data is unavailable the filter fails open for single names and fails
  closed for the index product, whose only quality gate it is. Replacing the
  proxy with the broker's own IV metrics is planned.
- **Data-driven ticker selection, re-weighted by realized return per
  trade** — the tradeable ticker set is periodically re-evaluated against
  the owner's own multi-quarter trading history, ranked by **realized P&L
  per trade** rather than by trade frequency or total P&L alone — both of
  which reward high-volume, thin-margin names over fewer, more efficient
  ones. Names confirmed to be structurally weak performers (not just
  temporarily out of favor) stay excluded even after conditions loosen
  elsewhere; a single bad month is distinguished from a sustained pattern
  before either confirming an exclusion or admitting a new name. The list
  is not fixed: names put on hold after losses stay observe-only and come
  back a few at a time, each limited to one open position until it has a
  record of its own.
- **Risk caps scale with the tradeable roster, not just with capital** — as
  more independently-vetted, largely uncorrelated names are added to the
  tradeable set, the total open-risk budget can reasonably increase (a
  book spread across more uncorrelated names carries less concentration
  risk per dollar), while the *share* of that budget any single name can
  claim is reduced in step, so growing the roster doesn't just grow how
  much one name can absorb.

---

## Order Sizing & Execution

Sizing and order placement are as deterministic as screening:

- **Adaptive per-name sizing** — the highest-conviction core name uses a
  closer-to-the-money delta while its trend is intact, and switches to a
  two-layer strike ladder (collecting premium at two different strikes in the
  same expiry) when it pulls back into a downtrend, where elevated IV is exactly
  the premium-selling edge. Established, high-conviction names that trade
  outside a confirmed trend get the same defensive-ladder treatment (a lower,
  more out-of-the-money delta range) rather than their normal calm-market
  target. Other names use conservative, further-OTM targets.
- **Per-instrument-class credit/width floor** — spreads that don't collect
  enough premium relative to their width are skipped as low return-on-risk.
  The minimum is calibrated per instrument class rather than being a single
  fixed number or a full exemption for any class: broad-market index products
  get a lower floor than single-name equities (reflecting their structurally
  thinner but still worthwhile premium and lower assignment risk), but even
  they have a floor now, benchmarked against what comparably low-risk names
  actually collect — a full exemption turned out to mean genuinely unlimited,
  not just "looser."
- **Per-ticker daily entry limits** — most names are capped at a single entry
  per day; the laddering core name is allowed a small, explicit multiple. This
  stops overlapping scheduled runs from stacking unintended duplicates.
- **Peak-liquidity timing** — entries are placed inside the mid-session liquidity
  window when bid-ask spreads are tightest; market-open and near-close windows
  are avoided (inflated IV, widest spreads).
- **Market-calendar aware** — entry and monitor runs skip weekends and US market
  holidays automatically from an exchange calendar (no hardcoded date lists), and
  intraday retry loops respect real early-close (half) days.

---

## Risk Management

Every order passes through layered, deterministic safeguards before and after
entry. The guiding principle: a defined-risk credit spread only realizes a loss
if it's forced to close, so exits are driven by genuine risk to the position —
not by mark-to-market noise — while anything that could lead to assignment is
closed without hesitation.

```mermaid
flowchart TD
    subgraph PRE["Before Entry"]
        direction LR
        P1["Buying power +<br/>account value"] --> P2["Risk caps, as a share of account value:<br/>per-spread / total / per-name / sector"]
        P2 --> P3["Credit floor + quote ceiling<br/>+ netting guard + overheat filter"]
        P3 --> P4["Two-level loss limits<br/>+ earnings blackout"]
    end
    subgraph LIVE["While Open"]
        direction LR
        L1[Profit target]
        L2["Moneyness-aware stop<br/>+ volatility-scaled hold"]
        L3["Staged expiration<br/>handling"]
    end
    subgraph BOOK["Execution & Bookkeeping"]
        direction LR
        A1["Fill confirmation<br/>+ slippage tracking"]
        A2["Expiry / ledger<br/>reconciliation"]
    end
    PRE --> LIVE --> BOOK
```

<details>
<summary><strong>Full list of safeguards (click to expand)</strong></summary>

### Before entry

- **Pre-trade buying power check** — required margin is validated against
  available option buying power before any order is submitted; fails open
  to the broker's own enforcement on API errors
- **Per-spread risk cap** — maximum defined risk per position, with
  ticker-class-specific overrides (index vs. equity vs. high-beta names)
- **Layered open-risk caps** — beyond the per-position cap, the system
  enforces a cap on total risk across all open positions AND a cap on risk
  concentrated in any single underlying, so no one name can dominate the
  book. A third cap covers a group of names that move together (one sector),
  because a per-name cap does not stop one sector bet spread over several
  tickers. All of these caps are a share of the account's current value,
  read at the start of every entry run, so they shrink with the account
  after losses. If the account value can't be read, the run places nothing
- **Caps checked at the worst fill, not the opening quote** — an entry that
  is re-priced downward can fill for less credit, which means more risk.
  Every cap is checked against the risk at the lowest price the order is
  allowed to rest at
- **Caps re-checked before every single entry** — each entry re-reads the
  ledger and counts orders still working at the broker, so two overlapping
  runs, or an order resting unfilled from an earlier run, can't slip past a
  cap that each run alone would have respected. If the working-order lookup
  fails, the entry is refused (fails closed)
- **One position per name and expiration** — outside the few names designed
  for laddering, a name can hold only one spread in a given expiration. The
  same spread opened twice on different days is one position at double size
- **No entries from an unreadable or missing ledger** — the caps are computed
  from the ledger. If it can't be read, or the broker holds positions the
  ledger has no record of, the run places nothing for that account and
  alerts, instead of reading an empty book as room to trade. A fill that
  another run has made but not yet booked is matched to the broker position
  by contract and quantity, so it is not mistaken for a missing ledger
- **Cross-run entry lock** — the check-then-order step and each
  cancel-then-replace step run under a lock shared by all runs, and a fill
  another run hasn't booked yet still counts against the caps
- **Per-ticker contract limits** — high-volatility names are capped at
  reduced contract counts regardless of signal strength
- **Per-instrument-class credit floor** — every entry must collect a minimum
  premium relative to its defined risk; index/cash-settled products get their
  own floor calibrated against what comparably low-risk names actually
  collect, rather than an exemption. The floor applies to every re-price as
  an entry chases a fill, not only to the opening quote
- **Delta target and credit floor set together** — for a vertical spread,
  credit as a share of width roughly tracks the short strike's delta, so a
  delta target and a credit floor chosen separately can quietly contradict
  each other. That happened here: most of the tradable list could no longer
  clear the floor, and the book drifted into a single name. Entry delta is
  now set per instrument class at a level a live, read-only quote probe
  showed clears the floor, one step further out of the money in a
  downtrend; names whose daily price range dwarfs the spread width keep a
  lower delta and enter only when premium is unusually rich
- **Same-name stacking controls** — for the few names allowed more than one
  entry a day, a new short strike must sit a minimum distance from every
  open or working short in the same expiration, and further same-day entries
  are allowed only on a fresh dip below the day's earlier entry prices. A
  rising market can otherwise turn repeated signals into one position held
  several times over at ever-higher strikes
- **Quote sanity ceiling** — a vertical spread can never be worth more than
  its width. Any entry price computed above that bound (a sign of a wide or
  stale quote on a thinly traded option) is rejected locally instead of being
  sent to the broker
- **Entry netting guard** — a new position is refused if opening it would
  cancel out an existing position at the broker (brokers net identical option
  contracts together, so an overlapping book could otherwise create a
  position neither the ledger nor the broker can price or close). Shared
  strikes are still allowed when they don't net to zero
- **Two levels of loss limits** — a monthly circuit breaker pauses new
  entries once the month's losses pass a share of the account; it resets each
  month. A cumulative control, measured from a fixed starting point, spans
  months: at a first level it halves the open-risk caps until the account has
  recovered part of the loss; at a second level it stops new entries until
  the owner restarts them by hand. The loss of a position held past its stop
  counts toward the monthly breaker and the first level; the manual stop reads
  realized losses only, so a mark that later recovers can't trigger it
- **Earnings blackout** — entries are skipped from a few days before an
  earnings report through the first trading day after it, and no new position
  may expire on or after the next report. The date is looked up again at
  order time, and an unknown date blocks the entry rather than allowing it.
  The "after" side reads the company's report history: the public calendar
  switches to the next quarter as soon as a report is out, which had left the
  day after a report unprotected. When the source gives a date range instead
  of a confirmed day, the blackout and the expiry rules use both ends
- **Overheat filter** — no new put spread on a day when the underlying has
  spiked up by more than its own typical daily range, or closed above its
  upper volatility band. A short strike chosen on such a day sits just under
  a stretched price
- **Stale-data guards** — a signal older than a short time limit is dropped,
  and a ticker with no price bar dated today is skipped rather than screened
  on yesterday's close
- **Market-hours guard** — no run sends a first order after the session has
  closed, including on early-close days, which have their own pre-close
  monitoring run
- **Concentration guard** — simultaneous signals across correlated tickers
  are flagged as a single macro bet, not independent trades
- **Observe-only candidates, tradable names first** — names still under
  evaluation, or put on hold after losses, are screened and priced but never
  ordered; the refusal records exactly what would have been traded, expiry
  included, and a read-only report scores those would-be trades against real
  prices. When a run has more signals than slots, names cleared for trading
  are always processed before observe-only ones
- **Staged re-enable** — names come off hold a few at a time on a set date,
  each limited to one open position until it has a record of its own
- **Data-quality guards** — option quotes whose delta drifts too far from target
  (an incomplete streamer snapshot) or that are one-sided (missing bid or ask)
  are rejected before an order is ever built
- **Minimal-size live rollout gate** — an optional phase restricts real-money
  entries to a single lowest-risk name, caps concurrent open positions, and
  forces quantity to one contract, validating a full lifecycle at trivial size
  before any scaling (fail-safe: on a broker API error the open-position count
  reports "at cap" and blocks rather than over-opens)

### While open

- **Profit target close** — positions are closed automatically once a
  configured percentage of the collected credit has decayed, gated by a
  short minimum holding window to prevent same-day churn
- **Profit-target closes can't erode their own target** — if a profit-taking
  close doesn't fill at first and is re-priced to chase a fill, re-pricing
  stops before the realized profit would fall below the target that
  triggered it. An unfilled close waits for the next run instead of
  accepting a fill that no longer meets the target
- **Moneyness-aware stop loss** — positions are closed when the loss reaches
  a multiple of the credit collected, but only if the short strike is
  actually in the money. A mark-to-market spike on a position still out of
  the money is volatility noise, not assignment risk, and closing it would
  turn a likely max-profit expiry into a realized loss. Where that multiple
  is beyond the spread's maximum loss (a wide, low-credit spread), a share of
  the maximum loss is used instead, so every position has a reachable stop
- **Stop hold, scaled to volatility** — at the stop the spread is usually
  priced near fair value, so closing and holding have about the same expected
  result; holding mainly widens the range of outcomes. A due stop is
  therefore held only while plenty of time is left and the stock is a small
  fraction of its own expected move below the short strike, with
  safeguards: one held position at a time, a cap on its maximum loss as a
  share of the account, no report before expiry, its loss counted by the
  loss limits, and any missing input means the stop fires. A stop barely in
  the money waits one run for confirmation
- **Unknown price is not treated as danger** — if the underlying's price
  can't be read, the position is held and an alert is sent, and the check
  runs again on the next pass. Only on expiration day does an unknown price
  count as a reason to close
- **Impossible quotes are not acted on** — when the two legs' marks
  contradict each other (a spread priced below zero), profit and stop checks
  are skipped for that run and an alert is sent. A must-close on expiration
  day starts from the spread's intrinsic value rather than from the bad mark
- **Near-expiry profit lock** — an out-of-the-money position that has
  already reached its profit target close to expiration is taken rather than
  held for the last few cents of decaying premium
- **Staged expiration handling** — instead of one blunt force-close as
  expiration approaches, a threatened position first gets a window to
  recover, then daily observe-only alerts with a countdown (time to roll it
  manually), and is force-closed only once there is genuinely no runway
  left. Because defined-risk spreads cap max loss at the width, an early
  forced exit mostly just locks in a loss a roll might have avoided
- **Skipped-alert catch-up** — the staged handling never force-closes a
  position that hasn't received at least one warning first. If a gap between
  runs (a market holiday, an outage) jumps a position straight past its alert
  window, the system sends the alert and defers the close by one run —
  except on expiration day itself, when it closes immediately
- **Expiration-day guard** — the out-of-the-money buffer is switched off in
  the final day before expiration: there's no time left for a marginal breach
  to recover, and exchange auto-exercise treats anything a cent in the money
  as exercised. On expiration day itself a position must sit a clear margin
  beyond the strike to count as safe — a barely out-of-the-money short can
  still slip into the money before the bell or be exercised against on an
  after-hours move (pin risk). A final pre-close check catches positions
  that drift late in the last session
- **Earnings-span alerts** — a position whose life spans an earnings date
  (including a hand-placed roll) raises an observe-only alert when first
  seen and daily in the final week before the report
- **Unpriceable-position escalation** — if a position is ever missing a leg
  at the broker, it is never priced from the remaining leg alone (doing so
  can read a small position as a catastrophic loss). The system alerts and
  skips instead of guessing
- **Assignment blind-spot alerts** — the monitor scans all positions, not just
  options, and alerts on equity positions from short-put assignment and on any
  option position the ledger has no record of

### Execution & bookkeeping

- **Liquidity-aware opening price** — an entry's first limit is set by the
  name's liquidity class, but never more than a small fixed amount above the
  mid: on a wide quote, "most of the way to the ask" was far from any price
  that could fill. It then steps to the mid in a few re-prices and on toward
  the credit floor until it fills or the session ends
- **Orders the broker took despite an error** — when a submit call fails
  (timeout, dropped connection), the broker may still have accepted the
  order. The system looks for an order on exactly those legs, in the same
  direction, received after the failed call: a working one is cancelled, a
  filled one is booked
- **Per-close bookkeeping** — each close is written to the ledger the moment
  it happens, and one position's failure doesn't stop the others from being
  evaluated
- **Fill confirmation** — close orders are verified against live order status
  before being reported as filled; unfilled orders are re-priced toward the
  ask (price chasing), then cancelled and retried on the next run. Every
  close price, including the first attempt, is capped at the spread's width
- **Execution slippage tracking** — every close records what the live market
  implied it would cost alongside what it actually cost, so execution quality
  is measured from real fills rather than assumed
- **Expired-position reconciliation** — when a position reaches expiration
  and its legs disappear from the broker, it is booked as expired worthless
  only if that outcome is confirmed (no assigned stock, settled in shares,
  and the underlying closed on the safe side of the short strike). Anything
  ambiguous — including both legs expiring in the money, which leaves no
  stock but is the maximum loss — is escalated for manual review rather than
  recorded as a win
- **Root-symbol reconciliation for multi-convention index options** — some
  index option products trade under more than one contract root depending on
  the expiration (e.g. standard monthly vs. weekly). The correct root is
  derived from the expiration date itself rather than assumed, avoiding false
  mismatch alerts and blocked closes
- **Position ledger** — every entry and close is recorded to a ledger that
  drives realized-P&L statistics (month-to-date, prior month, quarter-to-date)
  in summary notifications — see Position Tracking below
- **Identifiers redacted** — account numbers appear only as their last four
  digits in every alert and log line; files the jobs write are owner-only
- **Double-fill prevention** — entry and close retry loops confirm a cancel
  actually succeeded before placing a replacement; a failed cancel usually means
  the order just filled, and blindly replacing it would double the position or
  leave a naked leg
- **Crash-safe ledger writes** — each fill is booked immediately and
  idempotently (keyed by order id) under a file lock with atomic replace, so a
  crash mid-run never corrupts or double-books the ledger
- **Connection / API retry** — transient broker and network failures are retried
  so a momentary blip doesn't abort an entire run
- **Fail-safe alerting** — shell wrappers trap pipeline errors into email alerts,
  and an optional dead-man switch pings an external monitor after each successful
  summary, so even a fully-down server surfaces (nothing left to email you)

</details>

---

## Position Tracking

The system keeps its own ledger of every position it opens, and treats that
ledger — not the broker's position list — as the source of truth for what a
spread *is*.

This is not redundancy. Brokers report **net quantity per strike**, so once
two spreads share a strike (a deliberate laddering pattern), which long
belongs to which short is no longer recoverable from broker data. Anything
derived from that ambiguity — position counts, close orders, P&L — inherits
it. The ledger records each spread as it was actually opened, and the broker
is consulted only for what it alone knows: live marks, assigned shares, and
positions the ledger has no record of.

```mermaid
flowchart LR
    L["📒 Ledger<br/>(source of truth for identity)"] -->|reconciled every run| B["🏦 Broker<br/>(source of truth for marks,<br/>assignment, untracked legs)"]
    B -.->|divergence| X[⚠️ Alert —<br/>P&L flagged unreliable]
```

- **Recorded at the fill, not the quote** — the entry retry loop steps its
  limit down over the session, so the credit finally collected is usually
  below the price quoted when the order was written. The fill is what gets
  booked.
- **Net of costs** — realized P&L deducts commissions and fees. The same
  number feeds the drawdown circuit breaker, and a gross figure would make
  the account look safer than it is, allowing more risk to run than intended.
- **Reconciled every run** — ledger and broker are compared as signed net
  quantity per strike across both legs, and any divergence raises an alert
  that explicitly marks all downstream P&L as unreliable until a human
  resolves it. Manual interventions (e.g. a hand-placed roll) surface here
  immediately and are booked back into the ledger as a close plus a new open,
  linked so the whole roll chain (realized plus still-open) can be judged as
  one decision. The booking tool warns when a roll leaves a risk cap exceeded,
  since a hand-placed order bypasses the entry checks.
- **Expirations are retired, not left dangling** — a position that expires
  is closed out of the ledger once its outcome is confirmed, so it stops
  holding risk budget and its result lands in realized P&L.
- **Fails closed** — a ledger row that cannot be parsed into a well-formed
  spread is skipped rather than guessed at, and an empty ledger closes
  nothing. A wrong leg here would become a wrong live order.

---

## Broker Environments & Live-Trading Safety

Going from backtest to real money is where quiet money-losing bugs live, so the
path to live orders is gated behind explicit, defaulted-safe flags:

- **Two safety flags, both default on** — a dry-run flag (log orders without
  submitting) and a paper-routing flag. Submitting a real order requires
  explicitly disabling dry-run *and* selecting the live endpoint; neither happens
  by accident.
- **Sandbox ≠ paper account** — a broker's certification / API-integration
  sandbox is **not** a persistent paper-trading account. It can reset
  periodically, silently dropping positions, and its fills are deterministic by
  rule rather than realistic — so it can validate wiring but never a multi-week
  strategy. The healthcheck now **hard-fails** if the system is configured to
  point at the sandbox while believing it is paper trading, and the client logs a
  loud warning on every connect in that state, so the misconfiguration cannot go
  unnoticed. *(This guard exists because the mistake was made the hard way.)*
- **Minimal-size rollout gate** — see [Risk Management](#risk-management); the
  first real-money phase is deliberately too small to matter.

---

## Quick Start

```bash
# 1. Install dependencies
cd options-screener
pip install -r requirements.txt

# 2. Run the screener
python screener.py
# → signals_YYYYMMDD.csv + console output
```

For full automation, additional setup is required:
- **Broker API** — integrate with Tastytrade, IBKR, or similar for order placement
- **Cloud server** — deploy to AWS EC2 (or equivalent) with cron scheduling in US/Eastern timezone
- **Notifications** — add Telegram / Gmail alert integration

---

## Cron Schedule (Production)

All jobs run Mon–Fri in US/Eastern; weekends and US market holidays are skipped
automatically via an exchange calendar.

| Time ET | Job |
|---------|-----|
| Pre-market | Healthcheck — credentials / dependencies / network; emails on failure |
| Late morning | Monitor — profit target / DTE checks after the open stabilizes |
| Midday | Entry — screener + order placement (peak liquidity window) |
| Early afternoon | Entry — afternoon re-screen within the liquidity window |
| Mid-afternoon | Monitor — catch profit targets hit during the trading day |
| Late afternoon | Covered call alert (manual execution in Fidelity) |
| After close | Summary — daily email; weekly email on the last trading day; optional dead-man ping |

---

## Design Decision: Rule-Based, Not AI-Driven

With brokerages launching AI-powered trading features — where models trade
on behalf of users and loss accountability remains a legal grey area — this
system deliberately takes the opposite architecture. This is a considered
engineering decision, not a limitation.

| | This system (rule-based) | Quant (statistics-driven) | AI (LLM/ML judgment) |
|--|--|--|--|
| Decision basis | Explicit thresholds | Data-derived formulas | Probabilistic model output |
| Reproducibility | Full | Full (same data → same result) | Not guaranteed |
| Explainability | Line-of-code level | Explicit formulas | Near-impossible |
| Accountability | 100% the owner's | 100% the owner's | Grey area |

**Why deterministic rules:**

1. **The edge is structural, not predictive.** Premium selling profits from
   the volatility risk premium (implied vol persistently exceeding realized
   vol) — closer to selling insurance than forecasting direction. A
   prediction model adds little to this edge.
2. **Sample size is too small for ML.** A handful of trades per month cannot
   train or even validate a model — overfitting is guaranteed.
3. **Auditability is the moat.** Every entry and exit traces to an explicit
   rule. Subtle execution bugs (leg mis-pairing across positions, same-day
   open/close churn, a close firing on volatility noise while the position was
   safely out of the money) were only findable *because* the logic is
   deterministic — with probabilistic judgment, "bug or model decision?"
   becomes unanswerable.
4. **Responsibility stays clear.** User-authored rules, user's account,
   user's risk caps. Losses are unambiguously the owner's responsibility —
   no broker-AI fiduciary ambiguity.

**Where AI would actually help — and why it's not here yet:**

Rule-based isn't a rejection of AI, it's a scoping call for where this
system's constraints (small sample, need for auditability, live capital)
make it the wrong tool. Some parts of the problem genuinely fit AI better,
and are candidates for later, separate from the entry/exit decision rule:

- **Earnings/news sentiment on watchlist tickers** — an NLP pass flagging
  unusual sentiment shifts to widen the earnings blackout window per ticker,
  instead of the fixed window used now.
- **Regime/anomaly detection on volatility or sector correlation** — an
  unsupervised model flagging "conditions unlike the training history" as
  an extra pause signal, on top of (not replacing) the deterministic gate.
- **Backtested threshold tuning** — searching the parameter space
  systematically instead of manual calibration from live data, while still
  producing a fixed, auditable rule as output.

None of these change *how* a trade decision is made once thresholds are
set — that stays deterministic, for the accountability reasons above.
They're about improving the inputs to the rules, a different and
lower-stakes place for a probabilistic model to sit than the trade
decision itself.

**The accepted evolution path is quant-style, not AI-style:** as the trade
ledger accumulates history, fixed thresholds can become data-derived
(volatility-rank-based delta adjustment, per-ticker sizing from realized win
rates, ATR-based width selection) — all explicit formulas, all backtestable,
all reproducible. The VIX regime-adjusted thresholds already in place are
the first step in that direction. LLM-based trade judgment is permanently
out of scope for this strategy.

---

## Change Management

The system trades live capital unattended, so every change to its behaviour
follows the same path:

1. **Evidence first** — the ledger, broker data or logs; no change on a guess.
   Where a change depends on live prices, a read-only probe measures them first.
   Rules that depend on outside data (calendars, quotes, order status) are
   checked against what that data actually returns, not against an assumption.
2. **Owner's explicit approval** — risk logic, caps and pricing change only
   with a deliberate decision by the account owner.
3. **Tests** — the full suite passes; cap values and the tradable list are
   pinned by tests, so a silent drift fails the suite.
4. **Independent review** — a separate reviewer, given only the code and the
   intent, looks for defects before merge; its findings are reported in full
   and fixed or explicitly deferred with a reason. Every change that touches
   risk logic also lists its failure scenarios (data outages, gaps, corporate
   actions, overlapping runs, corrupt state) and how each is handled.
5. **Records** — every change lands in a changelog and a decision log with its
   reason and the data behind it, including corrections when an earlier
   reading turns out wrong.
6. **Live dry-run before deploy** — the change runs end to end against the
   real broker in dry-run mode (orders are validated, never placed) from a
   separate checkout, so the scheduled jobs keep running the deployed code.
7. **Reviewed, then deployed** — merged after review and pulled on the
   server; schedule changes are re-installed separately.

Results are compared like with like: one change at a time where possible,
entries after a change reported as their own cohort, and nothing judged
before enough positions have closed.

**Evaluation criteria are fixed before the results are in.** After a period
with many rule changes, parameters were frozen for several weeks: bug fixes
only, no threshold changes. The criteria that will judge that period were
written down first: expectancy after fees, win rate against the breakeven
win rate implied by the actual average win and loss, drawdown, and a
comparison with simply holding the index on the same capital. A minimum
number of closed trades is required before any of it counts as decisive.

**The documentation is checked against the code.** A full read of the README
against the code found places where the text still described the original
design. The text was corrected to say what the code does.

---

## Verification

- **Automated tests** — several hundred unit and scenario tests cover entry
  gates, close triggers, ledger bookkeeping and the cron wrappers. Every
  change must pass the full suite. Cap values and the tradable list are
  pinned by tests.
- **Full-code audits** — the whole codebase was read against the written
  rules three times, in batches by severity. The audits found, among others:
  a window in which two overlapping runs could enter the same position
  twice; caps checked at an optimistic price; a failure alert that let a
  failed job finish as a success; a count fallback that sat below a larger
  cap and so let an entry through; and a risk whitelist that depended on an
  environment variable being set.
- **Pre-merge review of each change** — the review of one change found that
  its own new alert helper turned off error handling in the calling script.
  It was reproduced with a test and fixed before merge.
- **Read-only diagnostics on the live host** — changes that depend on the
  broker's real responses are checked with scripts that place no orders. One
  such run showed that a single malformed item in the broker's option-chain
  response made the client library reject the whole chain, which had been
  blocking one product's entries. The chain is now parsed item by item.
- **What tests can't show is said so** — a change verified only against a
  simulated broker is recorded as "not verified live" until a diagnostic or
  a real run confirms it.
- **Independent review before every risk change** — reviews of the stop-hold
  rule found, among others, a held position dropping out of the loss limits
  when a price lookup failed, and a hold kept without being recorded when a
  state write failed. All were fixed before merge; none would have held a
  position that should have been closed.
- **Outside-data assumptions are audited** — a read-only script checks, on the
  live host, what each rule assumes about calendars, report history, quotes,
  marks, order status and option chains, and counts how often each guard has
  actually fired. It was written after a live entry on the day after an
  earnings report showed that the post-report blackout had relied on a
  calendar behaviour that does not hold.

---

## Tech Stack

- **[yfinance](https://pypi.org/project/yfinance/)** — market data and option chains
- **[pandas](https://pandas.pydata.org/)** — data manipulation
- **[tastytrade](https://pypi.org/project/tastytrade/)** ≥ 12.0 — broker SDK (production)
- **[pandas-market-calendars](https://pypi.org/project/pandas-market-calendars/)** — NYSE holiday / early-close calendar (production)
- **[python-dotenv](https://pypi.org/project/python-dotenv/)** — credential management

Analytics side: **dbt** · **DuckDB** · **Streamlit** · **Plotly** (see [`options-dbt/`](options-dbt/)).

---

## Recent Updates

High-level themes from recent iterations (no thresholds, per-ticker parameters,
or account figures — those stay private):

- **Earnings blackout that can't switch itself off** — a change in the
  market-data library's response format made the earnings lookup quietly
  report "no earnings date" for every ticker, so the blackout looked active
  but never fired. The lookup now handles both formats and logs every
  failure instead of swallowing it. The blackout now runs from a few days
  before a report through the first trading day after it, and no new
  position may expire on or after the next report. The "after" side reads
  the company's report history, because the public calendar moves to the
  next quarter as soon as a report is out; a live entry on the day after a
  report is what exposed that.
- **Two levels of loss limits** — the monthly circuit breaker is now joined
  by a cumulative control that spans months: past a first level it halves the
  open-risk caps until part of the loss is recovered, and past a second level
  it stops new entries until the owner restarts them by hand.
- **Holds and staged re-enable** — names put on hold after losses keep being
  screened and priced as observe-only, and a read-only report scores those
  would-be trades against real prices. They come back a few at a time, each
  limited to one open position at first.
- **Independent review and outside-data audits** — every risk change gets a
  separate pre-merge review that lists its failure scenarios, and a read-only
  script checks on the live host what each rule assumes about calendars,
  quotes, order status and option chains.
- **Broker exports cross-checked** — quarterly exports can silently omit
  rows, and legitimate split fills look like duplicates. Monthly totals are
  reconciled against separate monthly exports and opening/closing legs are
  matched, so nothing is dropped or double-counted. The public analysis
  script now keeps split fills when combining overlapping exports instead
  of de-duplicating them away.
- **Analytics correctness** — two derived fee columns in the dbt marts
  subtracted fees a second time (the broker amount is already net of fees;
  the dashboard's headline P&L was unaffected). The dbt project now builds
  and passes all 48 data tests from a clean checkout, and the README is
  available in Korean as well.
- **Roster-scaled diversification** — the tradeable name set was widened
  substantially, with each addition checked against the owner's own
  multi-quarter trading history and ranked by realized return per trade
  rather than by how often a name traded — a metric that otherwise favors
  high-volume, thin-margin names. Names confirmed as structurally weak
  performers, not just temporarily out of favor, stay excluded. Open-risk
  caps were raised in step, with the per-name share of the total budget
  reduced rather than held flat, so a larger roster translates into real
  diversification rather than just a bigger ceiling for the same
  concentration.
- **Simple entry condition for the tradable list** — names cleared for trading
  enter on a volatility-and-premium-quality condition plus the earnings,
  overheat and risk-cap gates; the full directional-timing pattern now applies
  only to names under observation, which are screened and priced but never
  ordered. This trades selectivity for entry frequency, and whether to restore
  a trend or selloff gate is under review.
- **Moneyness-aware risk-management closes** — a time-based forced close
  now accounts for how far a position actually is from its strike, not just
  calendar proximity to expiration; a marginal, easily-reversible breach is
  no longer treated the same as a position genuinely at risk. Loss-limit
  closes follow the same principle: the stop fires only when the short strike
  is actually in the money. A due stop can still be held while the stock is
  a small fraction of its own expected move past the strike, under a set of
  safeguards, and a stop barely in the money waits one run for confirmation.
  If the underlying's price can't be read, the position is held and an alert
  is sent, except on expiration day.
- **Per-instrument-class credit floor** — the minimum acceptable premium
  relative to defined risk is no longer a full exemption for any instrument
  class; index/cash-settled products get their own floor, calibrated
  against what comparably low-risk names actually collect.
- **Root-symbol reconciliation fix** — index option products that settle
  under more than one contract root depending on the expiration chosen
  (e.g. standard monthly vs. weekly) previously used a single hardcoded
  root when reconciling the ledger against the broker, producing false
  divergence alerts for the affected expirations; the correct root is now
  derived from the expiration date itself.
- **Ledger-driven position identity** — the broker only reports net quantity
  per strike, which cannot distinguish overlapping positions that happen to
  share a strike. The system's own ledger, not broker state, is now the
  source of truth for what was actually opened; the broker is consulted only
  for live pricing and for anything the ledger has no record of. This
  resolved several defects that traced back to the same root cause —
  mis-sized risk caps, false alerts on a healthy book, and P&L distorted by
  an overlapping position.
- **Unattended lifecycle validation** — the minimal-size gate exists to
  validate a full entry → hold → close cycle with no manual intervention
  before any scaling; the system has now completed that cycle multiple times
  unattended.
- **Layered + concentration risk caps made permanent** — the open-risk caps
  no longer depend on which rollout phase is active; a dedicated cap now also
  bounds risk concentrated in any single underlying, closing a gap where the
  total cap alone did not prevent one name from dominating the book.
- **Entry-time safety guards** — a new position is refused if it would net an
  existing position's leg to zero at the broker (which would otherwise leave
  a position neither system can price or close), and a position missing a leg
  at the broker is escalated rather than priced off the leg that remains.
- **Execution-quality measurement** — every close now records what the market
  implied it would cost alongside what it actually cost, so execution
  slippage is measured from real fills instead of assumed; performance is
  compared per day of capital held, not just per trade, so exit-timing
  trade-offs can be judged on real numbers.
- **Live-trading transition** — moved from wiring/validation toward real money
  behind a minimal-size rollout gate, with explicit defaulted-safe dry-run and
  paper flags and a hard healthcheck failure when misconfigured against a broker
  sandbox that isn't a real paper account.
- **Ledger ↔ broker reconciliation** — every monitor run reconciles the local
  ledger against actual broker positions and alerts on any drift, flagging P&L
  and circuit-breaker numbers as unreliable until resolved.
- **Order-safety hardening** — double-fill prevention (cancel-confirmed reprice),
  cross-run duplicate-entry guard, crash-safe idempotent ledger writes, option
  data-quality guards, connection/API retries, and assignment blind-spot alerts.
- **Execution refinements** — credit/width ratio filter, adaptive per-name delta
  and strike laddering, per-ticker daily entry limits, and market-calendar-aware
  scheduling (weekends, holidays, and early-close days handled automatically).
- **Screening methodology** — hourly RSI with real-time intraday price patching,
  VIX-regime-adjusted thresholds, IV dual-pass premium gate, and index-specific
  screening (trend + IV only, no RSI gate).

---

## License

Personal use only — not for commercial use or redistribution. See [LICENSE](LICENSE).

---

## Disclaimer

For personal use and educational purposes only. Not financial advice. Options trading involves substantial risk of loss.
