# AiGobang

一个基于自博弈的五子棋强化学习项目脚手架，包含训练、评估、checkpoint、对战与可视化界面。

## 功能特性

- AlphaZero 风格的自博弈训练闭环
- Policy-Value Network 与 MCTS 搜索
- 支持 checkpoint 保存、恢复与继续训练
- 提供训练指标、[summary.json](file:///home/hongyu/AiGobang/outputs/default_run/summary.json) 和静态 [dashboard.html](file:///home/hongyu/AiGobang/outputs/default_run/dashboard.html)
- 支持黑方禁手规则：长连、双三、双四
- 提供命令行对战工具与可加载 checkpoint 的本地 Web UI

## 环境准备

### 方式一：使用 venv

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .[dev]
```

### 方式二：使用 conda

```bash
conda create -n aigobang python=3.12 -y
conda activate aigobang
pip install -e .[dev]
```

如果你希望使用 GPU 训练，请根据本机 CUDA 版本安装匹配的 PyTorch 版本。最稳妥的方式是先在 PyTorch 官网选择对应 CUDA 版本并执行官方安装命令，然后再运行：

```bash
pip install -e .[dev]
```

## 新手建议

> 推荐使用路径：
> 第一次跑仓库时，先使用 `cpu_quick`，优先验证环境、训练、checkpoint、CLI 和 Web UI 全链路是否正常。
> 跑通基础流程后，再切到 `default`，用更均衡的参数观察训练曲线、模型提升和本地对弈体验。
> 准备长时间训练时，再切到 `stronger_train`，启用更强搜索、更大训练量和周期性 checkpoint battle。

## 配置档位

当前仓库提供三份可直接运行的配置：

- [default.yaml](file:///home/hongyu/AiGobang/configs/default.yaml)：适合日常本地运行的均衡默认配置
- [cpu_quick.yaml](file:///home/hongyu/AiGobang/configs/cpu_quick.yaml)：适合快速验证全链路的轻量 CPU 配置
- [stronger_train.yaml](file:///home/hongyu/AiGobang/configs/stronger_train.yaml)：适合更正式训练的增强配置，包含更大的 MCTS 和 checkpoint battle

| 配置 | 适合什么机器 | 大概多快 | 适合什么阶段 | 推荐起步命令 |
| --- | --- | --- | --- | --- |
| `cpu_quick` | 普通 CPU 笔记本 / 台式机 | 最快，适合几分钟内先确认全链路能跑通 | 第一次跑仓库、验证环境、排查配置问题 | `python -m aigobang.train.pipeline --config configs/cpu_quick.yaml --iterations 3` |
| `default` | 一般本地开发机，CPU 也能接受 | 中等，适合日常本地实验和短轮训练 | 跑通后观察训练曲线、调参数、体验 UI 与对弈 | `python -m aigobang.train.pipeline --config configs/default.yaml --iterations 3` |
| `stronger_train` | 更有耐心的本地机器，最好是更强 CPU 或可长期运行环境 | 最慢，但训练质量和评估完整度更高 | 准备正式训练、持续迭代模型、观察 checkpoint battle 与 Elo | `python -m aigobang.train.pipeline --config configs/stronger_train.yaml --iterations 20` |

### 推荐停止条件

- `cpu_quick`：建议先跑 `3` 轮；看到 [summary.json](file:///home/hongyu/AiGobang/outputs/cpu_quick/summary.json)、[latest.pt](file:///home/hongyu/AiGobang/outputs/cpu_quick/checkpoints/latest.pt) 和 [dashboard.html](file:///home/hongyu/AiGobang/outputs/cpu_quick/dashboard.html) 正常生成，就说明全链路基本跑通了。
- `default`：建议先跑 `3-5` 轮；如果 [metrics.jsonl](file:///home/hongyu/AiGobang/outputs/default_run/metrics.jsonl) 持续写入、[latest.pt](file:///home/hongyu/AiGobang/outputs/default_run/checkpoints/latest.pt) 正常更新、CLI 和 Web UI 能加载 checkpoint，就说明日常本地实验流程正常。
- `stronger_train`：建议先跑 `10-20` 轮再观察；如果出现稳定的 checkpoint 累积、周期性 battle 结果、standings / Elo 数据更新，就说明正式训练流程进入稳定阶段。
- 通用现象：短期内胜率、loss 或 Elo 不一定单调变好，只要训练没有中断、产物持续更新、对局与复盘数据可正常读取，就属于正常现象。

## 命令入口

| 用途 | 常见用途 | 命令入口 | 对应源码 |
| --- | --- | --- | --- |
| 开始训练 | 训练新模型、跑自博弈与评估主循环 | `python -m aigobang.train.pipeline` | [pipeline.py](file:///home/hongyu/AiGobang/aigobang/train/pipeline.py) |
| 继续训练 | 恢复中断训练、接着已有 checkpoint 往后跑 | `python -m aigobang.train.pipeline --resume-from ...` | [pipeline.py](file:///home/hongyu/AiGobang/aigobang/train/pipeline.py) |
| 终端对弈 | 人机对弈、快速验证当前 checkpoint 手感 | `python -m aigobang.tools.play_cli` | [play_cli.py](file:///home/hongyu/AiGobang/aigobang/tools/play_cli.py) |
| Web 界面 | 查看 dashboard、热力图、battle 与复盘 | `python -m aigobang.tools.web_app` | [web_app.py](file:///home/hongyu/AiGobang/aigobang/tools/web_app.py) |

## 快速开始

### `default`

当你希望先做一套均衡的本地运行，但又不想直接上更重的训练配置时，使用这一档。

```bash
python -m aigobang.train.pipeline --config configs/default.yaml --iterations 3
python -m aigobang.tools.play_cli --checkpoint outputs/default_run/checkpoints/latest.pt --human-side black --mcts-simulations 32
python -m aigobang.tools.web_app --port 8000 --dashboard-dir outputs/default_run --checkpoint outputs/default_run/checkpoints/latest.pt
```

### `cpu_quick`

当你希望在 CPU 上尽快验证自博弈、训练、checkpoint 写入和 UI 加载是否全部正常时，使用这一档。

```bash
python -m aigobang.train.pipeline --config configs/cpu_quick.yaml --iterations 3
python -m aigobang.tools.play_cli --checkpoint outputs/cpu_quick/checkpoints/latest.pt --human-side black --mcts-simulations 32
python -m aigobang.tools.web_app --port 8000 --dashboard-dir outputs/cpu_quick --checkpoint outputs/cpu_quick/checkpoints/latest.pt
```

### `stronger_train`

当你准备进行更正式的本地训练，并希望使用更强搜索和周期性 checkpoint battle 时，使用这一档。

```bash
python -m aigobang.train.pipeline --config configs/stronger_train.yaml --iterations 20
python -m aigobang.tools.play_cli --checkpoint outputs/stronger_train/checkpoints/latest.pt --human-side black --mcts-simulations 64
python -m aigobang.tools.web_app --port 8000 --dashboard-dir outputs/stronger_train --checkpoint outputs/stronger_train/checkpoints/latest.pt
```

如果短时间训练还没有产生 [best.pt](file:///home/hongyu/AiGobang/outputs/default_run/checkpoints/best.pt)，可以先加载 [latest.pt](file:///home/hongyu/AiGobang/outputs/default_run/checkpoints/latest.pt)。

## 训练输出

每份配置都会写入各自独立的输出目录：

- [default.yaml](file:///home/hongyu/AiGobang/configs/default.yaml) -> [outputs/default_run/](file:///home/hongyu/AiGobang/outputs/default_run/)
- [cpu_quick.yaml](file:///home/hongyu/AiGobang/configs/cpu_quick.yaml) -> [outputs/cpu_quick/](file:///home/hongyu/AiGobang/outputs/cpu_quick/)
- [stronger_train.yaml](file:///home/hongyu/AiGobang/configs/stronger_train.yaml) -> [outputs/stronger_train/](file:///home/hongyu/AiGobang/outputs/stronger_train/)

每个输出目录中通常包含：

- [metrics.jsonl](file:///home/hongyu/AiGobang/outputs/default_run/metrics.jsonl)：每轮训练指标
- [summary.json](file:///home/hongyu/AiGobang/outputs/default_run/summary.json)：完整历史和运行时元数据
- [dashboard.html](file:///home/hongyu/AiGobang/outputs/default_run/dashboard.html)：用于快速查看结果的静态面板
- [latest.pt](file:///home/hongyu/AiGobang/outputs/default_run/checkpoints/latest.pt)：最新训练状态
- [best.pt](file:///home/hongyu/AiGobang/outputs/default_run/checkpoints/best.pt)：当发生提升后可用于本地对弈的最佳模型

## 继续训练

继续训练时，请从与你所用配置对应的输出目录恢复：

```bash
python -m aigobang.train.pipeline \
  --config configs/default.yaml \
  --iterations 10 \
  --resume-from outputs/default_run/checkpoints/latest.pt
```

```bash
python -m aigobang.train.pipeline \
  --config configs/cpu_quick.yaml \
  --iterations 10 \
  --resume-from outputs/cpu_quick/checkpoints/latest.pt
```

```bash
python -m aigobang.train.pipeline \
  --config configs/stronger_train.yaml \
  --iterations 20 \
  --resume-from outputs/stronger_train/checkpoints/latest.pt
```

## 本地对弈

可以在终端中与训练得到的 checkpoint 对弈：

```bash
python -m aigobang.tools.play_cli \
  --checkpoint outputs/default_run/checkpoints/best.pt \
  --human-side black \
  --mcts-simulations 64
```

其他常用终端参数示例：

```bash
python -m aigobang.tools.play_cli --size 9 --opponent random
python -m aigobang.tools.play_cli --size 9 --forbidden-moves
python -m aigobang.tools.play_cli --checkpoint outputs/default_run/checkpoints/latest.pt --human-side white
```

## Web 界面

你可以让 Web 界面指向任意输出目录和 checkpoint：

```bash
python -m aigobang.tools.web_app \
  --port 8000 \
  --dashboard-dir outputs/default_run \
  --checkpoint outputs/default_run/checkpoints/best.pt
```

然后在浏览器中打开 [http://127.0.0.1:8000](http://127.0.0.1:8000)。

## 测试

```bash
pytest
pytest tests/test_checkpoint.py
pytest tests/test_play_cli.py
```

## 说明

- 开启禁手规则后，仅对黑方生效。
- 当前规则实现更偏向可扩展性与本地对弈，后续仍可继续补充更严格的 Renju 细节。
- 如果你想先在 CPU 上验证整条链路是否正常，建议先从 `cpu_quick` 开始，再切到 `default` 或 `stronger_train`。
- 建议先从 9x9 棋盘开始快速迭代，确认流程稳定后再尝试更大棋盘。

## 常见问题

- 为什么没有 [best.pt](file:///home/hongyu/AiGobang/outputs/default_run/checkpoints/best.pt)？
  通常是因为当前训练轮数还不够，或者 challenger 的评估胜率还没有达到 [default.yaml](file:///home/hongyu/AiGobang/configs/default.yaml) 里的 `promotion_win_rate`。短训时这是正常现象，可以先用 [latest.pt](file:///home/hongyu/AiGobang/outputs/default_run/checkpoints/latest.pt) 进行 [本地对弈](#本地对弈) 或打开 [Web 界面](#web-界面)。
- 为什么 Elo 没更新？
  Elo 只会在启用了 checkpoint battle 且到达 battle 触发轮次后更新。如果你使用的是 [cpu_quick.yaml](file:///home/hongyu/AiGobang/configs/cpu_quick.yaml)，默认 `checkpoint_battle_interval: 0`，因此不会生成 Elo 变化；可以对照 [配置档位](#配置档位) 和 [推荐停止条件](#推荐停止条件) 一起看。
- 为什么训练看起来很慢？
  最耗时的部分通常是自博弈和 MCTS 搜索，而不是单纯的梯度更新。CPU 上尤其明显，`num_simulations`、每轮自博弈局数、模型大小都会直接影响速度；可以先切到 [cpu_quick.yaml](file:///home/hongyu/AiGobang/configs/cpu_quick.yaml)，再参考 [配置档位](#配置档位) 的速度说明。
- 看到 loss、win rate、Elo 没有一直变好，是不是出问题了？
  不一定。强化学习训练本来就会波动，只要训练没有中断、[metrics.jsonl](file:///home/hongyu/AiGobang/outputs/default_run/metrics.jsonl) 持续写入、checkpoint 正常更新、[Web 界面](#web-界面) 能加载数据，通常都属于正常现象。
- 什么时候应该从 `cpu_quick` 切到 `default` 或 `stronger_train`？
  当你已经确认环境、训练、checkpoint、CLI、Web UI 都正常后，就可以切到 [default.yaml](file:///home/hongyu/AiGobang/configs/default.yaml) 做均衡实验；当你准备做更长期训练并希望看到 checkpoint battle 与 Elo，再切到 [stronger_train.yaml](file:///home/hongyu/AiGobang/configs/stronger_train.yaml)。也可以回看上面的 [新手建议](#新手建议)。
