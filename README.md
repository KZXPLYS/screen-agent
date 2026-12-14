# screen-agent

A Windows agent that watches one region of the screen, asks a vision model what is there, and works out locally what to click. The first thing I pointed it at is 6-max No-Limit Hold'em.

The vision model only reads the table. Every decision is made on my own machine: a lookup table preflop, a small network I trained for the flop, and a GPU solver on the turn and river. All three adjust to opponent stats, and everything is tested in a local simulator.

> Simulator only. This is a learning project and is not meant for online or real-money play, where this kind of assistance is against the rules.

## How a hand is played

| Street | What decides | Time per decision |
|---|---|---|
| Preflop | Tables solved ahead of time with GTOpen: one equilibrium table, plus one per seat solved against models of the five opponents. The two are blended. | under 1 ms |
| Flop | A network trained on 3,000 solved flops (14.3M rows) | about 1 s |
| Turn, river | GTOpen solves the spot live, then again with the opponent's tendencies locked in | under 4 s |

The preflop opponent models use three numbers any HUD shows: VPIP, PFR and 3-bet. After the flop, only heads-up pots go through the network and solver. Multiway pots fall back to simple equity rules.

## Results

Every strategy plays the same 6,000 hands against five scripted opponents: two who 3-bet far too often, two tight regulars and a calling station. Numbers are big blinds won per 100 hands with 95% intervals.

| Strategy | bb/100 |
|---|---|
| Preflop network, rule-based postflop | +54.1 ± 39.0 |
| Flop network and solver added postflop | +65.2 ± 39.8 |
| Preflop tables, equilibrium only | +115.6 ± 52.6 |
| Preflop tables, 30% opponent-specific | +166.3 ± 57.0 |

Compared hand by hand, the last row beats the second by 101.2 ± 51.7. Replacing the flop solve with the network cut the slowest decision from 45.7 s to about a second, with no measurable loss against the solver (5.1 ± 11.0).

The opponents are scripts and never adjust. These numbers describe this table, not play against people.

## What went wrong along the way

- My first solver-based strategy lost 39 bb/100 to the rule-based one. It kept bluffing a calling station that folds about one time in ten. Giving the solver that player's stats fixed it.
- I multiplied range weights twice when carrying ranges from one street to the next. I caught it by checking my numbers against the solver's own output.
- Most early "improvements" were inside the error bars. Dealing every strategy the same cards and subtracting hand by hand is what made real differences visible.

## Status

Working: screen capture and the model interface, the simulator, the decision stack.
Not built yet: a local table window, reading consecutive screenshots, clicking. The table reader has only been tested on generated images.

## Running it

Windows and Python 3.12. The solver parts need an NVIDIA GPU and [GTOpen](https://github.com/MatthewPDingle/GTOpen) built in WSL. Timings above are from an RTX 5090.

```powershell
conda create -n screen-agent python=3.12
conda activate screen-agent
pip install -e .
python scripts/sim_match.py --strategies 基线 基线+剥削 --hands 2000
```

The last line runs two rule-based strategies and needs no GPU. Trained models and solver data are not in the repo. The development log has the commands to rebuild them. Strategy names, code comments and script output are in Chinese.

## Built on

[pokerkit](https://github.com/uoftcprg/pokerkit) for the game engine, [GTOpen](https://github.com/MatthewPDingle/GTOpen) for solving, [PokerBench](https://huggingface.co/datasets/RZ412/PokerBench) ([paper](https://arxiv.org/abs/2501.08328)) for the preflop training data, and [noambrown/poker_solver](https://github.com/noambrown/poker_solver) for early river data. None of them are bundled here.

## More

The full [development log](docs/devlog.zh.md) has every experiment, including the ones that did not work. It is in Chinese.

MIT License. See [LICENSE](LICENSE).
