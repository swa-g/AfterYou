# After You: learning cars at junctions without priority rules

**Multi-agent reinforcement learning for autonomous driving at unsignalised intersections, roundabouts and merges, built on [MetaDrive](https://github.com/metadriverse/metadrive).**

What happens when every car on the road is learning and no light, sign or priority rule says who goes first? This repository has the simulator scenes, ten training methods and 355 trained models from our ICAART 2027 paper.

[Project page](https://swarnendughosh.com/AfterYou/) · [Trained models](https://github.com/swa-g/AfterYou/releases/tag/v1.0.0) · [How to cite](#citation)

![Car trajectories at six junction types for the starting policy and three trained methods](docs/assets/fig_paint_grid.png)

## Quick start

You need Python 3.9 to 3.12. No GPU is needed.

```bash
pip install git+https://github.com/swa-g/AfterYou
afteryou demo --scene roundabout --method mappo-l
```

The second command downloads a trained fleet and saves a top-down video, `mappo-l_roundabout.mp4`. The first run also fetches MetaDrive's own assets (about 170 MB unpacked), so give it a minute.

| Command | What it does |
|---|---|
| `afteryou list` | shows all scenes and methods |
| `afteryou demo --scene crossing --method ppo-lag-1-2` | saves a video (this method often stops moving) |
| `afteryou test --scene t-junction --method shared-ppo` | prints arrival, crash and conflict rates |
| `afteryou train --scene crossing --method shared-ppo` | trains a fleet with the paper's settings |
| `afteryou test --scene crossing --run runs/<your run>` | tests your own fleet |

From Python:

```python
from afteryou.models import fleet_dir
from afteryou.evaluate import test

print(test(fleet_dir("mappo-l", "roundabout", seed=1), "roundabout"))
```

The scenes are also a regular MetaDrive multi-agent environment:

```python
from afteryou.env import CityEnv

env = CityEnv(dict(scene="cross", num_agents=8, signals=False))
obs, info = env.reset()
obs, reward, terminated, truncated, info = env.step({car: [0.0, 0.5] for car in env.agents})  # steering, throttle
```

## Scenes and methods

- **Seven scenes:** straight road, on-ramp, diamond interchange, T-junction, 4-way crossing, roundabout and a street grid. Each trains with 8 cars, the street grid with 16.
- **Independent networks:** Direct PPO, fixed cost penalty (1 and 4), and PPO-Lagrangian with three safety budgets (1/2, 1/4, 1/10).
- **One shared network:** Shared PPO, MAPPO, MAPPO-L and a CoPO-style baseline (our simplified version, not the official CoPO).
- **Starting policy:** every fleet starts from a `graduate`, a single car that learned to drive alone.

## Results

Mean of seven scenes, five fleets per method and scene. Crashes per km are relative to Direct PPO, so lower is better.

| Method | Trips that arrive | Crashes per km (ratio) | Trips stuck |
|---|---:|---:|---:|
| MAPPO-L | **91%** | **0.29** | 0% |
| MAPPO | 87% | 0.40 | 0% |
| Shared PPO | 87% | 0.40 | 0% |
| Direct PPO | 71% | 1.00 | 0% |
| Fixed penalty 1 | 69% | 0.90 | 1% |
| School graduate (start) | 57% | 1.35 | 0% |
| Fixed penalty 4 | 54% | 1.03 | 9% |
| CoPO-style | 47% | 0.55 | 34% |
| PPO-Lag 1/2 | 35% | 1.19 | 30% |
| PPO-Lag 1/4 | 21% | 1.20 | 50% |
| PPO-Lag 1/10 | 18% | 1.47 | 60% |

- Training changes how conflicts end more than who goes first: for six of eight classified methods, conflicts settled without contact or a near miss rise from 32% to 40–53%.
- First come, first served is already in the starting policy. Yielding to the right never appears at the crossing.
- Independent cars often meet a safety budget by standing still: training freezes in 78 of 105 runs.

These are simulation results. Crash rates are far above human ones, so nothing here is ready for real vehicles.

## Reproducing the numbers

`afteryou test` uses the paper's test: deterministic actions, 8 cars (16 in the grid) and at least four episodes. The table above averages all five fleets per scene. Many interacting cars make the simulation chaotic, so expect single tests to differ by several points between machines. The paper's runs used Linux x86-64 with PyTorch 2.5.1.

A full training run is 30 million agent-steps and took about 2 hours on 64 CPU cores. `--steps` gives shorter runs.

## Citation

```bibtex
@inproceedings{ghosh2027afteryou,
  title     = {After You: How Do Driving Agents Negotiate in a City Without Traffic Rules?},
  author    = {Ghosh, Swarnendu and Sadhukhan, Deepan and Chakraborty, Shinjini and Mukherjee, Ratul and Chandra, Subhadip and {\v{S}}ter, Branko},
  booktitle = {Proceedings of the 19th International Conference on Agents and Artificial Intelligence (ICAART)},
  year      = {2027}
}
```

## Licence

[MIT](LICENSE). MetaDrive, which this builds on, has its own licence (Apache 2.0).
