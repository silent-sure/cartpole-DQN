## 深度 Q 网络 DQN - Cart Pole 游戏

### 一、实验内容
Cart Pole（又称推车倒立摆）是强化学习领域经典的基准测试任务，常见于 OpenAI Gym 等强化学习工具库中，其核心是控制小车左右移动，让杆子尽可能长时间保持竖直。一旦杆子倾斜角度超出阈值(通常为 ±12° 或 ±24°)、小车偏离初始位置超出轨道范围（通常为 ±2.4 单位），则任务终止。**使用深度 Q 网络（DQN）实现。**

### 二、算法与实现
DQN 的实现见 ``cartpole.py``，使用 Python 3.9.23、PyTorch 3.7.0、matplotlib 3.9.3。

#### 1. 马尔可夫决策过程（MDP）

- 状态集合 $S$：$S$ 中的每一个状态 $s$ 是描述车与杆的运动状态的四元组 $(x,\,\dot x,\,\theta,\,\dot\theta)$。
- 动作集合 $A$：向左推，用 $0$ 表示；向右推，用 $1$ 表示。
- 状态转移：确定性的。具体的公式见 [Florian (2007)](https://coneural.org/florian/papers/05_cart_pole.pdf)。用**欧拉法**来模拟这些公式。
- 奖励函数：未超出阈值则返回 $1$，否则返回 $0$。
- 折扣因子 $\gamma$：取 $0.99$。

以上内容除折扣因子外都在 ``CartPole`` 类（第 4~50 行）中设定。

#### 2. Q 网络的基本参数

用 ``QNetWork`` 类继承 ``nn.Module``，设置 Q 网络的基本参数（第 60~73 行）。使用 ``nn.Linear``。

#### 3. DQN 智能体

``DQNAgent`` 类（第 75~112 行）是代码的核心部分，它实现了 DQN 的智能体。它两个网络——评估网络 ``q_network_local`` 与目标网络 ``q_network_targ``。
- 经验的学习在 ``learn`` 函数中实现，它学习训练过程中传入的经验。根据 DQN 的理论，这里应计算的 loss 值是 $\text{MSELoss}(R+\gamma q_\text{targ},\,q_\text{local})$。
- 决策与训练在 ``act`` 函数中实现。由于网络用的是 ``nn.Linear``，状态需要先通过 ``torch.from_numpy(state).float().unsqueeze(0).to(device)`` 转化成张量（``Tensor``），再传入网络中。为了防止陷入不够好的局部最优，此函数有 ``eps`` 的概率返回随机值。训练时，``eps`` 设为 $\max\{0.99^k,\,0.2\}$，其中 $k$ 为训练轮数；测试时，``eps`` 设为 $0$。

#### 4. 带有经验重现的训练

训练 600 轮，每轮进行 500 步决策。训练时用队列 ``buffer`` 存储经验，并在每一步从经验中采样（样本大小设为 128），交给 ``DQNAgent`` 的 ``learn`` 函数来学习。``SHOW_LEANING_CURVE`` 开关打开时，将绘制总奖励值随轮次的变化。详情见代码第 119~146 行。

#### 5. 测试

在 ``TESTING`` 开关打开时，程序将做 100 轮测试，并计算平均奖励值。详情见代码第 148~163 行。

#### 6. 可视化

代码第 165~227 行实现了训练结果的可视化。

### 三、运行结果

#### 1. 控制台输出
```plain
Episode 10: Finished training. Reward: 24.000
Episode 20: Finished training. Reward: 30.000
Episode 30: Finished training. Reward: 14.000
Episode 40: Finished training. Reward: 10.000
Episode 50: Finished training. Reward: 17.000
Episode 60: Finished training. Reward: 10.000
Episode 70: Finished training. Reward: 11.000
Episode 80: Finished training. Reward: 23.000
Episode 90: Finished training. Reward: 48.000
Episode 100: Finished training. Reward: 52.000
Episode 110: Finished training. Reward: 55.000
Episode 120: Finished training. Reward: 113.000
Episode 130: Finished training. Reward: 49.000
Episode 140: Finished training. Reward: 118.000
Episode 150: Finished training. Reward: 42.000
Episode 160: Finished training. Reward: 106.000
Episode 170: Finished training. Reward: 17.000
Episode 180: Finished training. Reward: 12.000
Episode 190: Finished training. Reward: 122.000
Episode 200: Finished training. Reward: 82.000
Episode 210: Finished training. Reward: 128.000
Episode 220: Finished training. Reward: 113.000
Episode 230: Finished training. Reward: 13.000
Episode 240: Finished training. Reward: 119.000
Episode 250: Finished training. Reward: 95.000
Episode 260: Finished training. Reward: 29.000
Episode 270: Finished training. Reward: 65.000
Episode 280: Finished training. Reward: 10.000
Episode 290: Finished training. Reward: 41.000
Episode 300: Finished training. Reward: 36.000
Episode 310: Finished training. Reward: 179.000
Episode 320: Finished training. Reward: 16.000
Episode 330: Finished training. Reward: 34.000
Episode 340: Finished training. Reward: 351.000
Episode 350: Finished training. Reward: 162.000
Episode 360: Finished training. Reward: 107.000
Episode 370: Finished training. Reward: 142.000
Episode 380: Finished training. Reward: 32.000
Episode 390: Finished training. Reward: 182.000
Episode 400: Finished training. Reward: 49.000
Episode 410: Finished training. Reward: 97.000
Episode 420: Finished training. Reward: 175.000
Episode 430: Finished training. Reward: 109.000
Episode 440: Finished training. Reward: 25.000
Episode 450: Finished training. Reward: 12.000
Episode 460: Finished training. Reward: 24.000
Episode 470: Finished training. Reward: 15.000
Episode 480: Finished training. Reward: 13.000
Episode 490: Finished training. Reward: 59.000
Episode 500: Finished training. Reward: 31.000
Episode 510: Finished training. Reward: 33.000
Episode 520: Finished training. Reward: 103.000
Episode 530: Finished training. Reward: 92.000
Episode 540: Finished training. Reward: 105.000
Episode 550: Finished training. Reward: 17.000
Episode 560: Finished training. Reward: 19.000
Episode 570: Finished training. Reward: 20.000
Episode 580: Finished training. Reward: 89.000
Episode 590: Finished training. Reward: 105.000
Episode 600: Finished training. Reward: 166.000
Average reward over 100 test episodes: 97.540
```

#### 2. 总奖励随轮数的变化
![](3.png)

#### 3. 可视化
![](4.png)
