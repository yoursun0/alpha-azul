# Kiln

Kiln is a local two-player draft you play in the browser. Five dishes, a shared pool, pattern rows, and a fixed grid. The name, colors, and tile art are original. This project is not affiliated with the publisher of the commercial game those mechanics come from.

`packages/engine` owns the rules, the greedy player, and the search. The web app imports that package. The engine does not import the interface.

## Where the build is

Playable now:

- The rules engine, checked by Vitest: tile conservation, scoring, floor penalties, end bonuses, ties, and refilling the bag from the lid.
- A greedy player that beats uniform random drafts in at least 90 of 100 games.
- Monte Carlo tree search. At 200 simulations it beats the greedy player in the engine test.
- The board: two people at one table, or the left grid against chance, against greed, or against search. After a human draft, a noise-free search labels the move best, inaccuracy, mistake, or blunder. You can scrub the recorded game.

In the tree, not yet strong:

- A small PyTorch policy/value network, a self-play loop, and an arena that promotes a candidate only at 55% or better (a win counts 1, a shared finish counts 1/2). A short CPU run exports `packages/web/public/model.onnx`. That checkpoint does not beat the greedy player yet. The board tries to show its prior and value under Drafts once the wasm runtime loads.

Not in this build:

Accounts, matchmaking, online human-versus-human, ratings, billing, and a server that runs the strong search. Those wait until a checkpoint is worth serving.

## Test the rules

From the repo root:

```powershell
npm install
npm test
```

`npm test` runs the engine suite. It checks the rules, writes `fixtures/contract.json`, and plays the search-versus-greedy match. The search match is the slow part, on the order of a few seconds.

## Play the board

```powershell
npm run dev
```

Vite prints a local URL, normally `http://localhost:5173`. If that port is taken it picks the next one. Open that URL.

You are the left grid, except in hotseat, where you play both seats.

1. Leave **Who is sitting down** on **Against chance**.
2. Click one color on a dish, or a color in the pool.
3. Click a row on your grid, or the spill. Illegal rows stay disabled. The same choices also appear as buttons under Drafts, so a keyboard can complete the turn.
4. The other seat drafts on its own. Your move then gets a label in the log. **Deeper look** searches that position longer. **Read every draft** labels the whole game. The slider scrubs back through the record.
5. **New table** deals another game.

Switch the menu to try the other seats:

| Menu | What you get |
| --- | --- |
| Two at the table | Both seats are human. Pass the mouse. |
| Against chance | Uniform random legal drafts. |
| Against greed | The greedy player. |
| Against search | Tree search, 64 simulations. |

Bag and lid counts sit by the pool. They always belong to the 100 tiles.

## Check the Python rules against the engine

The contract file has to exist first, so run `npm test` once before this.

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r python\requirements.txt
.\.venv\Scripts\python.exe -m azul_zero.test_contract
```

Run the module command from `python\`, or run it from the repo root as `.\.venv\Scripts\python.exe -m azul_zero.test_contract` with the working directory set to `python`. It replays `fixtures/contract.json` and prints `contract ok` when the Python rules match the TypeScript engine.

Training is optional and slow on CPU:

```powershell
.\.venv\Scripts\python.exe -m azul_zero.train
```

Again from `python\`. It writes `checkpoints\best.onnx` and copies that file to `packages\web\public\model.onnx`.
