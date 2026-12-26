# What can machine learning still predict about stocks?

**[Read the paper (PDF, 11 pages)](paper/paper.pdf)** · [All results and methods](docs/DETAILS.md) · [Every experiment](log.md)

Two machine learning models, ridge and LightGBM, against simple rules, in a fair test with trading costs.
On S&P 500 stocks from 2013 to November 2026, they showed no sign of knowing which would rise the most. They
could tell which would swing the most, but only a little better than a simple guess.

<img src="docs/main.png" width="600" alt="Four bar charts of S&P 500 stocks, sorted by the model into five equal groups. Picking winners, from the group it liked least to the one it liked most: 16, 12, 11, 12 and 12% a year in 2013 to 2023, and 15, 15, 14, 10 and 13% in 2024 to November 2026, so its favourites did no better. Spotting danger, from the least to the most feared: swings of 19, 22, 25, 29 and 40%, then 19, 24, 28, 33 and 46%, so the stocks it feared most swung most.">

*The model in the picture is ridge. LightGBM leads to the same conclusions.*

## What I found

In all three tests, a simple rule came close to the models or beat them.

| Test | Period | Ridge | Simple rule | Owning everything equally |
|---|---|---:|---:|---:|
| **Winners**, S&P 500 (yearly return) | 2013 to 2023 | 8.1% | 11.1% | 12.2% |
| | 2024 to Nov 2026 | 8.0% | 15.6% | 13.3% |
| **Danger**, S&P 500 (score, 1 is perfect) | 2013 to 2023 | 0.70 | 0.66 | |
| | 2024 to Nov 2026 | 0.72 | 0.69 | |
| **Winners**, US industries (yearly return) | 1950 to 1999 | 17.4% | 17.8% | 12.9% |
| | 2000 to Oct 2026 | 9.2% | 11.1% | 10.2% |

Returns are after trading costs. The simple rule is momentum (buying what rose most lately, over 6 months for
stocks and 12 for industries) or, for danger, HAR, a standard formula that uses only a stock's past swings.
The 12-month rule was added after ridge's results were known.

1. **Picking winners fails in the S&P 500.** Most of 1,000 pickers who drew stocks at random did better than
   either model, before costs. Adding each company's profit, growth and debt showed no sign of helping.
2. **Danger can be ranked.** Danger means big moves, up or down. Most of the gain comes from giving the model
   more information, not from machine learning itself. In an exploratory test, the companies' quarterly reports
   explained roughly half to 78% of ridge's lead over HAR.
3. **An old edge faded.** On industries, the models found a real pattern from 1950 to 1999, but simple 12-month
   momentum earned as much. Since 2000, a faint pattern may remain, but it did not pay after costs.

## How the test was kept fair

- **The right companies.** Each day uses the companies that were really in the S&P 500, including those that later
  left. An early version used 40 of today's big stocks and looked far better than it should.
- **No looking ahead.** Each December, the models learn again from earlier months only. Tests check it.
- **Rules first.** What counts as a win was written down before each final run, and the newest years of each test
  were run once: the code refuses a second run. For danger, 2024 to 2026 had been used once before, by the models
  that pick winners.
- **Real costs.** 0.2% on everything bought or sold.
- **Nothing hidden.** All fourteen runs are listed in [log.md](log.md), including the ones that failed.

## Try it in about a minute

This repeats ridge's industry test for 1950 to 1999 on free data. It needs Python 3.11 or newer, and no keys:

    git clone https://github.com/JTamag/ml-vs-momentum
    cd ml-vs-momentum
    python -m venv .venv
    source .venv/bin/activate          # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    python demo.py

The S&P 500 tests need free API keys and hours of downloads: see
[how to reproduce them](docs/DETAILS.md#reproduce-it).

## Where things are

| | |
|---|---|
| `demo.py` | the one-minute demo |
| `mvm/sources/` | downloads and checks prices, index members and company reports |
| `mvm/engine/` | the models, the walk-forward test and the backtest |
| `mvm/experiments/` | one file for each question |
| `results/` | every saved run, with its settings and commit |
| `docs/` | the pictures, and [the details](docs/DETAILS.md) |
| `paper/` | [the paper](paper/paper.pdf) and its LaTeX source |
| `tests/` | the automatic tests, run on every push |

Built with Python, pandas, NumPy and LightGBM. Ridge is written from scratch in NumPy.

## Limits

This is research, not advice on what to buy or sell. Three years are too short to rule out bad luck, a small gain
could have gone unseen, and there are no unseen years left for new ideas. [All limits](docs/DETAILS.md#known-limitations).

I built this with AI help to learn quantitative research, a field I'd never touched before. The code is under the
[MIT license](LICENSE).
