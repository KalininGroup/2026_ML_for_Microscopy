# Universal SEM Metrology

Build one program for [16 measurements](CHALLENGE.md). Both notebooks use the original `semtwin.gym.TwinEnv`.

1. Unzip the whole folder and open [01_Practice.ipynb](01_Practice.ipynb) in Jupyter or VS Code.
2. Choose Python 3.10 or newer. Run the first cell to set up the client and Gymnasium. Keep the `client` folder beside the notebooks.
3. Enter your operator key at the hidden prompt or set `SEMTWIN_KEY`. Keep the key out of the notebook.

## Which mode should I use?

| Mode | What happens |
|---|---|
| Sandbox | Practise on random samples. Try the short Gym loop and write your own reward. |
| Graded practice | Read a task from the server and check up to three answers. Private playtests need a tester key. |
| [Scoring](02_Challenge.ipynb) | Each operator gets one answer per task. The team keeps its highest score on each task. |

If setup fails, run this in a notebook cell and restart the kernel.

```python
%pip install "./client/semtwin-0.3.0-py3-none-any.whl[gym]"
```

[Gymnasium guide](https://virtual-sem-hackathon.bracara-photonics.com/guide#guide-6-gymnasium-environment) · [Server API](https://virtual-sem-hackathon.bracara-photonics.com/docs) · [Sandbox settings](randomizer.py)

The included Python client is from [Virtual SEM by Diogo Aguiam and Joana Santos](https://github.com/daguiam/virtual-instruments-SEM/tree/accde4ab0e2d0e02c903f7c1c31a8b554a6ce59e/client). It comes without warranty. See the [license](client/LICENSE) and [notice](client/NOTICE).
