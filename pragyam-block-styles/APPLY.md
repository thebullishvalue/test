# Pragyam — block-allocation styles

Two commits, on top of `v13.1.1` (`ae5c40e`).

| patch | commit | what |
|---|---|---|
| `0001-…` | `fix:` | pandas 3 compatibility. **Pre-existing bug**, unrelated to the feature — drop this one if you pin pandas 2. |
| `0002-…` | `feat:` | the three block styles + gross exposure + docs. |

## Apply

`--keep-cr` is **required** — the repo is CRLF throughout and `git am`
strips carriage returns without it:

```bash
cd /path/to/pragyam
git checkout -b block-allocation-styles ae5c40e   # or your current tip
git am --keep-cr /path/to/0001-*.patch /path/to/0002-*.patch
```

Verified: applied this way onto pristine `ae5c40e`, all four files come out
byte-identical (md5) to the tree I tested, CRLF intact.

## What lands

Three new entries in the weighting-method registry, selectable in the same
dropdown as Equal Weight / ERC / HRP:

- **Block Risk Parity** — risk parity across four exposure blocks
  (`india_broad`, `india_sector`, `metals`, `global_equity`),
  inverse-volatility within each. Caps applied by water-filling.
- **Block Risk Parity + Vol Target** — the same book scaled toward 10%
  annualised, capped at 1.0 (de-risk only, never lever).
- **Block Two-Layer** — adds a breadth gate: each block scaled by the
  fraction of its own members above their own 200-day MA.

Measured on the live 30-ETF book, 420 sessions to 2026-12-07:

| style | names | gross | ex-ante vol |
|---|---|---|---|
| Equal Weight | 30 | 100.0% | 14.91% |
| Equal Risk Contribution | 27 | 100.0% | 13.89% |
| Risk Parity (HRP) | 27 | 100.0% | 13.37% |
| **Block Risk Parity** | 27 | 100.0% | 15.27% |
| **Block RP + Vol Target** | 27 | 65.5% | 10.00% |
| **Block Two-Layer** | 25 | 51.2% | 7.32% |

The three pre-existing styles are unchanged — same numbers as before the patch.
Two-Layer currently gates `metals` to 0.0% (0 of 2 members above their MA).

## Two things worth knowing

**The styles are confined to the ETF book.** The block map describes *this*
universe, so they register `needs_blocks` and are gated exactly as ERC and HRP
are gated on `needs_covariance`. Below 80% block coverage the style refuses and
the app says why, rather than allocating off a map that does not describe the
universe. On *India Indexes* you get a clear message, not a portfolio.

**Gross exposure is new plumbing.** A vol-targeted book is deliberately
under-invested, which the frame could not previously express — every style was
fully invested and the only cash was integer-lot residue. Styles now declare
`holds_cash` and carry `nco_gross_exposure`, and the app separates cash held by
design from cash it failed to deploy. `nco_port_vol_ann` is now scaled by gross
so it describes the book actually held; `nco_port_vol_ann_invested` is kept
alongside for the invested sleeve.

## Honest limits

- 10% / 7.3% are **a structure, not an expectation.** The targets are ex-ante
  estimates from a 252-day covariance; realised vol will differ.
- **The breadth gate is unmeasurable on the available window.** There is no bear
  market in the usable history, so the one thing it exists for has never been
  tested. It is a risk control taken on its logic, not on evidence.
- Block membership is a judgement I made about this universe. It is a plain dict
  (`ETF_BLOCKS`) at the top of `nco.py` — change it and the styles follow.
