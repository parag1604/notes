---
title: Multi-Agent Reinforcement Learning
tags:
  - reinforcement-learning
  - multi-agent
  - game-theory
  - cooperative-marl
date: 2026-11-15
draft: false
prev: "[[Offline Reinforcement Learning]]"
next: "[[Finite-Horizon Dynamic Programming]]"
---

> **Prerequisites:** [[Introduction to Reinforcement Learning]] (MDPs, POMDPs, $V^\pi$, $Q^\pi$), [[Q-Learning and SARSA]] (Q-learning and DQN), [[Policy Gradients]] (baselines), [[Actor-Critic Algorithms]] (critics, DDPG). For the duality argument behind the minimax theorem, study [[Multivariable Calculus#The Lagrangian and duality|Lagrangian duality]] first.
>
> **TL;DR:** With several learners in one environment, each agent's "environment" contains the other agents, who are learning too. Game theory supplies the vocabulary: normal-form games, mixed strategies, **Nash equilibria**, and for two-player **zero-sum** games von Neumann's **minimax theorem**, which turns "solve the game" into a linear program. **Markov games** extend MDPs to many agents, and **Dec-POMDPs** model cooperative teams that each see only part of the state. In the cooperative setting, the practical recipes differ in what is shared during training and execution: independent learners (**DTDE**), centralized training with decentralized execution (**CTDE**) through **value factorization** (VDN, QMIX) or **centralized critics** (MADDPG, COMA, MAPPO), and agents that **learn to communicate** (RIAL/DIAL, CommNet, TarMAC).
>
> **Code:** [Multi-Agent-RL](https://github.com/parag1604/Multi-Agent-RL): independent Q-learning (DTDE) vs VDN (CTDE) on PettingZoo's `simple_spread`, learned communication (DIAL vs RIAL) on `simple_speaker_listener`, and regret matching on rock–paper–scissors.

**Notation used here.** There are $n$ agents, indexed by $i$. Agent $i$ has action set $\mathcal{A}_i$; a joint action is $\mathbf{a}=(a_1,\dots,a_n)$, and $\mathbf{a}_{-i}$ is everyone's action except agent $i$'s. Agent $i$'s reward is $r_i$; in cooperative games every agent gets the same team reward $r$. A (mixed) strategy or policy of agent $i$ is $\pi_i\in\Delta(\mathcal{A}_i)$, and $\boldsymbol\pi=(\pi_1,\dots,\pi_n)$ is a strategy profile. In a two-player zero-sum matrix game the payoff matrix is $\mathbf{M}$ and the two mixed strategies are $\mathbf{x}$ and $\mathbf{y}$. Agent $i$'s observation is $o_i$, and its action–observation history is $h_i$ (not $\tau$, which the series reserves for trajectories).

## Motivation

Every lecture so far had one learner. The environment could be stochastic, partly observed or unknown, but it was **stationary**: the same state and action always led to the same distribution over next states and rewards. That assumption fails as soon as a second learner shares the world. Self-driving cars merge into traffic driven by other people and other cars; warehouse robots share aisles; a poker bot faces an opponent who adapts; the units in a StarCraft army, each with its own camera view, must act as a team; a language model may negotiate with another one.

From the point of view of one agent, the others are part of the environment, so their learning makes the environment drift. Two new questions appear, and they are the two halves of this lecture:

1. **What does "solving" a multi-agent problem even mean?** With one agent the answer was an optimal policy. With several agents whose interests may conflict, "best" depends on what the others do. Game theory answers with *equilibria*, and for two-player zero-sum games with something much stronger, the *value* of the game.
2. **How do we train a team?** When all agents share one reward, the goal is clear again (maximize the team return), but each agent acts on its own observations, the joint action space grows exponentially with the team, and a single team reward hides which agent deserved the credit.

This lecture is an introduction, not a survey. The book by Albrecht, Christianos and Schäfer covers the field in depth,[^albrecht2024] and Shoham and Leyton-Brown cover the game theory.[^shoham2009]

---

## Games, formally

### Normal-form games

The simplest multi-agent problem has no state: every agent acts once, simultaneously, and receives a payoff. This is a bandit problem ([[Multi-Armed Bandits]]) with several players.

A **normal-form game** has
- a finite set of players $i=1,\dots,n$;
- a finite action set $\mathcal{A}_i$ for each player;
- a payoff (reward) function $r_i:\mathcal{A}_1\times\dots\times\mathcal{A}_n\to\mathbb{R}$ for each player.

With two players the game fits in a table: the row player picks a row, the column player picks a column, and each cell lists the two payoffs. Figure 1 shows four classic games.

![[Reinforcement Learning/images/multi-agent-rl-payoff-matrices.svg]]
*Figure 1: Four two-player games. Each cell shows (row player's reward, column player's reward); green cells are pure Nash equilibria. The prisoner's dilemma has one equilibrium that is bad for both; the stag hunt has two; matching pennies and rock–paper–scissors have none in pure strategies.*

- **Prisoner's dilemma.** Whatever the other player does, D (defect) pays more than C (cooperate): 5 > 3 and 1 > 0. So both defect and get 1 each, although mutual cooperation would give both 3. Individually rational play can be collectively bad.
- **Stag hunt.** Hunting the stag together pays 4 each, but a lone stag hunter gets nothing, while hunting hare is a safe 3. Both (S, S) and (H, H) are stable; the question is which one the players coordinate on.
- **Matching pennies.** The row player wins if the coins match, the column player if they differ. Any deterministic choice can be exploited, so each player must randomize.
- **Rock–paper–scissors (RPS).** The three-action version of the same idea.

In matching pennies and RPS the two payoffs in every cell sum to zero: one player's gain is the other's loss. These are **zero-sum** games. Games in which all players receive the same payoff are **cooperative** (or common-payoff, or team) games. Everything else is **general-sum**.

### Strategies, best responses and Nash equilibrium

A **pure strategy** picks one action. A **mixed strategy** $\pi_i\in\Delta(\mathcal{A}_i)$ is a probability distribution over actions, exactly a stochastic policy for a problem with a single state. When all players randomize independently, player $i$'s expected payoff is

$$
r_i(\boldsymbol\pi)=\sum_{\mathbf{a}}\Big(\prod_{j=1}^n\pi_j(a_j)\Big)\,r_i(\mathbf{a}).
$$

A **best response** of player $i$ to the others' strategies $\boldsymbol\pi_{-i}$ is any strategy that maximizes $r_i(\pi_i,\boldsymbol\pi_{-i})$ over $\pi_i$. Because the payoff is linear in $\pi_i$, a pure best response always exists, and a mixed strategy is a best response exactly when it only puts mass on actions that are pure best responses.

A **dominant strategy** is a best response to *everything* the others might do, like D in the prisoner's dilemma. Most games have none, so we need a weaker notion of a solution.

> [!note] Definition: Nash equilibrium
> A strategy profile $\boldsymbol\pi^*=(\pi_1^*,\dots,\pi_n^*)$ is a **Nash equilibrium** if every player's strategy is a best response to the others':
> $$
> r_i(\pi_i^*,\boldsymbol\pi_{-i}^*)\ \ge\ r_i(\pi_i,\boldsymbol\pi_{-i}^*)\qquad\text{for every player } i \text{ and every } \pi_i\in\Delta(\mathcal{A}_i).
> $$
> No player can gain by changing strategy alone.

**Nash's theorem.** Every game with finitely many players and actions has at least one Nash equilibrium in mixed strategies.[^nash1950] The proof applies a fixed-point theorem to the best-response map; we do not reproduce it.

A Nash equilibrium is a *stability* notion, not an *optimality* notion. The prisoner's dilemma equilibrium is worse for both players than (C, C). A game can have several equilibria with different payoffs (the stag hunt has three), and nothing in the definition says which one the players will reach. Finding one is also hard in general: computing a Nash equilibrium is PPAD-complete,[^daskalakis2009] so no efficient algorithm is expected for general games.

**Computing a mixed equilibrium by indifference.** In a mixed equilibrium, every action a player uses must earn the same expected payoff; otherwise moving mass to the better action would pay. In the stag hunt, suppose the row player plays S with probability $p$. The column player is indifferent between S (payoff $4p$) and H (payoff 3) when $p=3/4$; by symmetry the column player also plays S with probability $3/4$. In matching pennies the same argument gives $p=1/2$ for both players.

### Two-player zero-sum games and the minimax theorem

Zero-sum games have far more structure. Let $\mathbf{M}\in\mathbb{R}^{m\times k}$ hold the row player's payoffs (the column player receives $-\mathbf{M}$). With mixed strategies $\mathbf{x}\in\Delta_m$ for the row player and $\mathbf{y}\in\Delta_k$ for the column player, the row player's expected payoff is $\mathbf{x}^\top\mathbf{M}\mathbf{y}$.

Suppose the row player is pessimistic: she commits to $\mathbf{x}$ first, and the opponent then picks the worst $\mathbf{y}$ for her. She can guarantee $\max_{\mathbf{x}}\min_{\mathbf{y}}\mathbf{x}^\top\mathbf{M}\mathbf{y}$. If the column player commits first, the row player can get $\min_{\mathbf{y}}\max_{\mathbf{x}}\mathbf{x}^\top\mathbf{M}\mathbf{y}$. Moving second can only help, so the first number is never larger than the second. Von Neumann's theorem says that with mixed strategies there is no advantage to moving second at all.

> [!note] Theorem: minimax (von Neumann, 1928)
> For every matrix $\mathbf{M}$,
> $$
> \max_{\mathbf{x}\in\Delta_m}\ \min_{\mathbf{y}\in\Delta_k}\ \mathbf{x}^\top\mathbf{M}\mathbf{y}\;=\;\min_{\mathbf{y}\in\Delta_k}\ \max_{\mathbf{x}\in\Delta_m}\ \mathbf{x}^\top\mathbf{M}\mathbf{y}\;=:\;v^*.
> $$
> The common number $v^*$ is the **value** of the game. A pair $(\mathbf{x}^*,\mathbf{y}^*)$ attaining both sides is a Nash equilibrium, and conversely every Nash equilibrium is such a pair.[^vonneumann1928]

The consequences are what make zero-sum games "solvable":
- All equilibria give the same payoff $v^*$, and equilibrium strategies are **interchangeable**: any equilibrium strategy of one player combined with any equilibrium strategy of the other is again an equilibrium. There is no coordination problem.
- An equilibrium strategy is **safe**: $\mathbf{x}^*$ guarantees at least $v^*$ against *every* opponent, including one that knows $\mathbf{x}^*$. This is the property that self-play systems for chess, Go and poker aim for.
- The value can be computed by **linear programming**, so in polynomial time.

The row player's problem is: choose $\mathbf{x}$ and a number $v$ to

$$
\begin{aligned}
\max_{\mathbf{x},\,v}\quad & v\\
\text{s.t.}\quad & (\mathbf{M}^\top\mathbf{x})_j\ \ge\ v\quad\text{for every column } j,\\
& \mathbf{1}^\top\mathbf{x}=1,\quad \mathbf{x}\ge\mathbf{0}.
\end{aligned}
\tag{1}
$$

The constraints say that every pure reply of the column player, and therefore every mixed reply, leaves the row player at least $v$.

> [!proof]- Proof sketch: the minimax theorem from LP duality
> Write the Lagrangian of the LP (1) with multipliers $\mathbf{y}\ge\mathbf{0}$ for the $k$ inequality constraints and $w\in\mathbb{R}$ for the equality constraint:
> $$
> \begin{aligned}
> \mathcal{L}(\mathbf{x},v;\mathbf{y},w)&=v+\mathbf{y}^\top(\mathbf{M}^\top\mathbf{x}-v\mathbf{1})+w(1-\mathbf{1}^\top\mathbf{x})\\
> &=v(1-\mathbf{1}^\top\mathbf{y})+\mathbf{x}^\top(\mathbf{M}\mathbf{y}-w\mathbf{1})+w.
> \end{aligned}
> $$
> The supremum over the free variable $v$ is finite only if $\mathbf{1}^\top\mathbf{y}=1$, and the supremum over $\mathbf{x}\ge\mathbf{0}$ is finite only if $\mathbf{M}\mathbf{y}\le w\mathbf{1}$. So the dual LP is
> $$
> \min_{\mathbf{y},\,w}\ w\quad\text{s.t.}\quad \mathbf{M}\mathbf{y}\le w\mathbf{1},\quad \mathbf{1}^\top\mathbf{y}=1,\quad \mathbf{y}\ge\mathbf{0},
> $$
> which is exactly the column player's problem: find the mixed strategy whose worst case (the row player's best pure reply) is as small as possible, i.e. $\min_{\mathbf{y}}\max_{\mathbf{x}}\mathbf{x}^\top\mathbf{M}\mathbf{y}$. The primal (1) is $\max_{\mathbf{x}}\min_{\mathbf{y}}\mathbf{x}^\top\mathbf{M}\mathbf{y}$, because for fixed $\mathbf{x}$ the inner minimum over the simplex is attained at a vertex, a pure column. Both LPs are feasible and bounded, so strong LP duality gives equal optimal values. The general machinery (Lagrangian, weak and strong duality) is in [[Multivariable Calculus#The Lagrangian and duality|Multivariable Calculus]].

> [!example]- Code: the minimax LP for a zero-sum matrix game (cvxopt)
> ```python
> import numpy as np
> from cvxopt import matrix, solvers
>
> def solve_zero_sum(M):
>     """Row player maximizes x^T M y. Returns her maximin strategy x* and the value v*."""
>     m, k = M.shape
>     c = np.r_[np.zeros(m), -1.0]                       # variables (x, v); minimize -v
>     G = np.r_[np.c_[-M.T, np.ones(k)],                 # v - (M^T x)_j <= 0 for every column j
>               np.c_[-np.eye(m), np.zeros(m)]]          # -x_i <= 0
>     h = np.zeros(k + m)
>     A_eq, b_eq = np.r_[np.ones(m), 0.0][None, :], np.ones(1)   # sum_i x_i = 1
>     solvers.options["show_progress"] = False
>     sol = solvers.lp(*map(matrix, (c, G, h, A_eq, b_eq)))
>     z = np.array(sol["x"]).ravel()
>     return z[:m], z[m]
>
> # the column player's strategy: solve the game from her side, payoff -M^T
> # y_star, minus_v = solve_zero_sum(-M.T)
> ```

For RPS the LP returns the uniform strategy and value 0. For a lopsided game such as $\mathbf{M}=\begin{pmatrix}3&-1\\-2&1\end{pmatrix}$ it returns $\mathbf{x}^*=(3/7,4/7)$ and $v^*=1/7$: the row player wins on average, but only by mixing.

### Learning an equilibrium by playing: fictitious play

The LP needs the whole payoff matrix. A learning view asks what happens if players simply *play* the game repeatedly and adapt. In **fictitious play**, proposed by Brown in 1951, each player best-responds to the *empirical frequency* of the opponent's past actions, as if the opponent were playing a fixed mixed strategy. Robinson proved that in two-player zero-sum games the empirical frequencies converge to the set of equilibrium strategies.[^robinson1951] In general-sum games fictitious play need not converge.[^shoham2009]

> [!example]- Code: fictitious play for a two-player game
> ```python
> import numpy as np
>
> def fictitious_play(R1, R2, iters):
>     """R1, R2: (m, k) rewards of the row and column player. Returns the empirical mixed strategies."""
>     m, k = R1.shape
>     counts1, counts2 = np.zeros(m), np.zeros(k)
>     counts1[0] = counts2[0] = 1                    # arbitrary first moves
>     for _ in range(iters):
>         a1 = np.argmax(R1 @ counts2)               # best response to 2's empirical mix
>         a2 = np.argmax(counts1 @ R2)               # best response to 1's empirical mix
>         counts1[a1] += 1
>         counts2[a2] += 1
>     return counts1 / counts1.sum(), counts2 / counts2.sum()
> ```

To measure progress, use the **exploitability** of the average strategies $(\bar{\mathbf{x}},\bar{\mathbf{y}})$: how much the two players together could gain by switching to a best response, $\max_i(\mathbf{M}\bar{\mathbf{y}})_i-\min_j(\bar{\mathbf{x}}^\top\mathbf{M})_j$. It is non-negative and zero exactly at an equilibrium.

![[Reinforcement Learning/images/multi-agent-rl-fictitious-play.svg]]
*Figure 2: Fictitious play. Left: in rock–paper–scissors, player 1's average strategy spirals in to the uniform equilibrium (1/3, 1/3, 1/3); the actions actually played keep cycling R → P → S. Right: the exploitability of the average strategies falls from 1 to about 0.0045 (matching pennies) and 0.0042 (RPS) after $10^5$ rounds, roughly like $1/\sqrt{t}$ in these two games.*

Two lessons carry over to multi-agent RL. First, what converges is the **average** policy, not the current one: the current best responses chase each other in a cycle. Second, best-responding to a *model of the others* is the basic move of many MARL algorithms; Heinrich and Silver turned fictitious play into a deep RL method (neural fictitious self-play),[^heinrich2016] and PSRO grows a population of policies by repeatedly training best responses to a mixture of the existing ones.[^lanctot2017]

### Markov games

Normal-form games have no state. Adding one gives the multi-agent version of an MDP.

> [!note] Definition: Markov game (stochastic game)
> A **Markov game** is a tuple $(n,\mathcal{S},\{\mathcal{A}_i\}_{i=1}^n,p,\{r_i\}_{i=1}^n,\rho_0,\gamma)$: a state space $\mathcal{S}$, an action set $\mathcal{A}_i$ for each agent, transitions $p(s'\mid s,\mathbf{a})$ that depend on the **joint** action, a reward function $r_i(s,\mathbf{a})$ for each agent, an initial distribution $\rho_0$ and a discount $\gamma\in[0,1)$. Each agent chooses $a_i\sim\pi_i(\cdot\mid s)$, and wants to maximize its own return $\mathbb{E}\big[\sum_{t\ge0}\gamma^tr_i(s_t,\mathbf{a}_t)\big]$.

Shapley introduced these games in 1953.[^shapley1953] Special cases recover everything we know:
- one agent: an MDP ([[Introduction to Reinforcement Learning#Markov Decision Processes|Introduction to RL]]);
- one state: a repeated normal-form game;
- all $r_i$ equal: a cooperative (team) Markov game, which is an MDP over joint actions if one controller could see everything and choose $\mathbf{a}$;
- two agents with $r_2=-r_1$: a zero-sum Markov game.

For discounted zero-sum Markov games Shapley proved that the game has a value $V^*(s)$ and both players have stationary optimal strategies. The Bellman optimality equation keeps its shape, but the $\max$ over actions becomes the *value of a matrix game*:

$$
\begin{aligned}
V^*(s)&=\operatorname{val}\Big[\,Q^*(s,\cdot,\cdot)\,\Big],\\
Q^*(s,a_1,a_2)&=r(s,a_1,a_2)+\gamma\sum_{s'}p(s'\mid s,a_1,a_2)\,V^*(s'),
\end{aligned}
$$

where $\operatorname{val}[\mathbf{M}]$ is the minimax value of the matrix game with payoffs $\mathbf{M}$, computed by the LP (1). The operator is a $\gamma$-contraction, so value iteration converges exactly as in [[Dynamic Programming]]. Littman's **minimax-Q** replaces the $\max_{a'}$ in the Q-learning target by this matrix-game value at $s'$, giving a model-free learner for zero-sum Markov games.[^littman1994] The cvxopt function above is exactly the inner solve that minimax-Q runs at every update.

**Self-play.** In two-player zero-sum games the safety of minimax strategies justifies training an agent against copies of itself: AlphaGo Zero and AlphaZero learned Go, chess and shogi this way ([[Q-Learning and SARSA#CNNs for Go: AlphaGo and AlphaZero|Q-Learning and SARSA]]), and AlphaStar used a league of past and present agents to reach grandmaster level in StarCraft II.[^vinyals2019] In general-sum games self-play has no such guarantee.

### Dec-POMDPs: cooperative teams with partial views

Real teams rarely see the full state. A **decentralized POMDP** (Dec-POMDP) is a cooperative Markov game with partial observability: a common reward $r(s,\mathbf{a})$, transitions $p(s'\mid s,\mathbf{a})$, and a joint observation $\mathbf{o}=(o_1,\dots,o_n)$ drawn from $p(\mathbf{o}\mid s)$, of which agent $i$ sees only $o_i$. Agent $i$'s policy can depend only on its own history $h_i=(o_{i,0},a_{i,0},\dots,o_{i,t})$.[^oliehoek2016] It is the multi-agent version of the [[Introduction to Reinforcement Learning#Partially observed MDPs|POMDP]].

Even with a perfect model, Dec-POMDPs are very hard: Bernstein et al. showed that finite-horizon Dec-POMDPs with two or more agents are NEXP-complete,[^bernstein2002] far harder than single-agent POMDPs (PSPACE-complete). The reason is that each agent must reason about what the others have seen and will do, so no agent can maintain a sufficient belief state on its own. This is the formal backdrop for the cooperative methods below, which are all approximate.

---

## Why multi-agent RL is hard

Four difficulties recur, and each method in the rest of the lecture attacks one or more of them.

1. **Non-stationarity.** From agent $i$'s point of view, the next state is distributed as $\sum_{\mathbf{a}_{-i}}\boldsymbol\pi_{-i}(\mathbf{a}_{-i}\mid s)\,p(s'\mid s,a_i,\mathbf{a}_{-i})$. This depends on the other agents' policies, which change as they learn. The world agent $i$ faces is not a fixed MDP, so the convergence theorems of [[Q-Learning and SARSA#Convergence of Q-learning|Q-learning]] and policy gradients do not apply.[^hernandezleal2017]
2. **Credit assignment.** With one team reward, an agent cannot tell whether a good outcome was due to its own action or a teammate's. The gradient signal for each agent is diluted by everyone else's randomness.
3. **Partial observability.** Each agent sees only $o_i$, so it must act on beliefs about the state *and* about the others' information.
4. **Scale.** The joint action space $\mathcal{A}_1\times\dots\times\mathcal{A}_n$ has $|\mathcal{A}|^n$ elements. A single controller that picks joint actions, or a Q-function over them, becomes intractable beyond a handful of agents.

---

## The cooperative setting: who sees what, and when

From here on, all agents share the team reward $r$ and the goal is to maximize the team return, as in a Dec-POMDP. The methods are best organized by what information is used during **training** and during **execution** (Figure 3).

![[Reinforcement Learning/images/multi-agent-rl-taxonomy.svg]]
*Figure 3: Four ways to organize a cooperative team. (a) One controller sees all observations and picks joint actions. (b) Independent learners: each agent trains and acts on its own observations. (c) Centralized training, decentralized execution (CTDE): during training a critic or mixing network sees the state and the joint action; at execution each agent acts on its own observations. (d) Decentralized execution with learned messages between agents.*

- **(a) Fully centralized.** Treat the team as one agent with action $\mathbf{a}$. This is optimal in principle but suffers from the exponential joint action space, and it needs all observations in one place at execution, which may be impossible (robots with limited bandwidth, players in a team game).
- **(b) Decentralized training and execution (DTDE).** Each agent learns its own policy from its own experience. Simple and scalable, but exposed to non-stationarity and poor credit assignment.
- **(c) Centralized training, decentralized execution (CTDE).** Training usually happens in a simulator, where the global state, every agent's action and every observation are available. CTDE uses them to train, but produces policies $\pi_i(a_i\mid h_i)$ that need only local information at execution. This is the dominant paradigm in cooperative deep MARL.
- **(d) Learned communication.** Agents send each other messages at execution time, and *what* to say is learned. Training may still be centralized (DIAL passes gradients through the channel); execution is decentralized apart from the messages.

### Decentralized training: independent learners

The simplest recipe ignores the other agents altogether: each agent runs a single-agent algorithm on its own observations, actions and the team reward. Tan studied **independent Q-learning** (IQL) in 1993 and found that independent agents can learn, but that sharing information (observations, episodes or policies) helps.[^tan1993]

The failure mode is easiest to see in a one-state team game. Figure 4 uses the **climbing game** in the style of Claus and Boutilier:[^claus1998] two agents with three actions each and the common payoff matrix shown in the cells. The best joint action (A, A) pays 11, but if only one agent plays A while the other explores, the team gets $-30$. An independent learner averages its rewards over the other agent's exploratory actions, so action A *looks* terrible to it, and it settles on a safe action instead.

![[Reinforcement Learning/images/multi-agent-rl-climbing.svg]]
*Figure 4: Independent learners on the climbing game (cell text: team payoff, then the share of 1000 runs ending with that greedy joint action). Left: two independent stateless Q-learners (step size 0.1, ε-greedy with ε decaying from 1 to 0.01) never find the optimum (A, A); 92.4% of runs end at (C, C), payoff 5, and 7.6% at (B, C), payoff 6. Right: a single learner over the 9 joint actions, with the same exploration schedule, finds (A, A) in every run.*

Both the problem (an agent's value estimates depend on how the others explore) and the remedy (look at joint actions during training) motivate CTDE. Yet independent learning is a surprisingly strong baseline in practice. With parameter sharing across agents and a good on-policy algorithm, **independent PPO** was competitive with, and on several hard maps better than, leading CTDE methods on the StarCraft Multi-Agent Challenge (SMAC),[^dewitt2020]<sup>,</sup>[^samvelyan2019] a widely used benchmark of decentralized micromanagement tasks. Off-policy independent learners have an extra problem: replayed experience was generated by teammates' *old* policies, so it describes a world that no longer exists.

### CTDE with value factorization: VDN and QMIX

Value-based CTDE learns a joint action-value $Q_{\text{tot}}(s,\mathbf{a})$ for the team, but structures it so that each agent can act greedily on its own utility $Q_i(h_i,a_i)$. The requirement is called **individual-global-max** (IGM):

$$
\arg\max_{\mathbf{a}}\ Q_{\text{tot}}(s,\mathbf{a})=\Big(\arg\max_{a_1}Q_1(h_1,a_1),\ \dots,\ \arg\max_{a_n}Q_n(h_n,a_n)\Big).
\tag{2}
$$

If (2) holds, decentralized greedy execution picks the team's best joint action, and the target $\max_{\mathbf{a}'}Q_{\text{tot}}(s',\mathbf{a}')$ in the DQN loss costs $n$ separate maximizations instead of a search over $|\mathcal{A}|^n$ joint actions.

**VDN** (value decomposition networks) makes the team value a sum:[^sunehag2018]

$$
Q_{\text{tot}}(s,\mathbf{a})=\sum_{i=1}^nQ_i(h_i,a_i).
$$

A sum is maximized by maximizing each term, so (2) holds. **QMIX** generalizes the sum to any **monotonic** mixing function:[^rashid2018]

$$
Q_{\text{tot}}(s,\mathbf{a})=f_{\text{mix}}\big(Q_1(h_1,a_1),\dots,Q_n(h_n,a_n);\,s\big),\qquad \frac{\partial f_{\text{mix}}}{\partial Q_i}\ge0\ \text{ for every } i.
$$

Monotonicity again implies (2): switching any agent's action to its own greedy action cannot lower any input of $f_{\text{mix}}$, so it cannot lower $Q_{\text{tot}}$. QMIX enforces monotonicity by producing the mixing network's weights from the state $s$ through **hypernetworks** and taking their absolute value. Biases may have any sign, and the state can shape the mixing in any way, as long as the weights on the $Q_i$ stay non-negative. The state enters only during training; at execution the mixer is discarded.

> [!example]- Code: VDN and QMIX mixing networks (NumPy forward pass)
> ```python
> import numpy as np
>
> def elu(z):
>     return np.where(z > 0, z, np.expm1(np.minimum(z, 0)))
>
> def vdn_mix(q_agents):                      # q_agents: (B, n) utilities of the chosen actions
>     return q_agents.sum(axis=1)
>
> def qmix_mix(q_agents, state, hyper):
>     """Monotonic mixing: hypernetworks map the state to mixing weights, made non-negative."""
>     B, n = q_agents.shape
>     W1 = np.abs(state @ hyper["W1"]).reshape(B, n, -1)         # (B, n, embed) >= 0
>     b1 = state @ hyper["b1"]                                    # (B, embed), any sign
>     hidden = elu(np.einsum("bn,bne->be", q_agents, W1) + b1)
>     w2 = np.abs(state @ hyper["w2"])                            # (B, embed) >= 0
>     b2 = state @ hyper["b2"]                                    # (B, 1): a state-dependent offset
>     return (hidden * w2).sum(axis=1) + b2[:, 0]
> ```

> [!example] Algorithm: value factorization (VDN / QMIX), CTDE
> 1. Each agent has a utility network $Q_i(h_i,\cdot)$ (often one network shared by all agents, with the agent's index as an input) and acts ε-greedily on it.
> 2. Store team transitions $(s,\mathbf{o},\mathbf{a},r,s',\mathbf{o}')$ in a replay buffer.
> 3. For a minibatch, compute $Q_{\text{tot}}(s,\mathbf{a})$ by mixing the chosen-action utilities, and the target $y=r+\gamma f_{\text{mix}}\big(\max_{a'_1}\bar Q_1(h'_1,a'_1),\dots,\max_{a'_n}\bar Q_n(h'_n,a'_n);\,s'\big)$ with target networks $\bar Q_i$ and a target mixer.
> 4. Minimize $\big(y-Q_{\text{tot}}(s,\mathbf{a})\big)^2$ with respect to all agent networks and the mixer, exactly as in [[Q-Learning and SARSA#Experience replay and a target network|DQN]].
> 5. At execution, discard the mixer: agent $i$ plays $\arg\max_{a_i}Q_i(h_i,a_i)$.

The price of IGM is **representational**. Additive and monotonic functions cannot express every team payoff: in particular, they cannot express situations where an agent's best action depends on what its teammate does. Son et al. gave a one-step game that makes the point (Figure 5).[^son2019] The optimal joint action (A, A) pays 8, but if only one agent plays A the team gets $-12$.

![[Reinforcement Learning/images/multi-agent-rl-factorization.svg]]
*Figure 5: Fitting the non-monotonic payoff of Son et al. (top left) by least squares over all 9 joint actions; the green square marks each fit's greedy joint action. VDN's best additive fit picks (B, B) and underestimates every entry. A QMIX mixer trained by gradient descent (20 random initializations) ended with the wrong greedy action in 16 runs (bottom left, MSE 35.6); in 4 runs it found the best monotonic fit, which has the right greedy action but still cannot represent the $-12$ and $0$ entries (bottom right, MSE 32.0).*

Two points are worth separating. Monotonic functions can always get the *greedy action* right here (the bottom-right fit does), but not the *values*; and the loss landscape has a worse basin that gradient descent finds most of the time. Son et al. report the same failure for VDN and QMIX in their experiments. Later methods relax the constraint: QTRAN learns an unrestricted $Q_{\text{tot}}$ and only asks the factored utilities to agree with it at the greedy action,[^son2019] and Weighted QMIX down-weights the errors on joint actions that are not believed to be optimal, so that the fit concentrates on getting the best joint action right.[^rashid2020]

### CTDE with actor-critic: MADDPG, COMA and MAPPO

Policy-gradient methods take the other route to CTDE: the **actors** $\pi_{\theta_i}(a_i\mid h_i)$ are decentralized, but the **critic** used to train them sees the state and the joint action. The critic is only needed during training, so it may use anything the simulator provides. This also fixes the non-stationarity problem *for the critic*: given everyone's actions, the transitions $p(s'\mid s,\mathbf{a})$ do not change when the others' policies change.

**MADDPG.** Lowe et al. extended [[Actor-Critic Algorithms#DDPG and TD3|DDPG]] to many agents.[^lowe2017] Each agent $i$ has a deterministic actor $a_i=\pi_{\theta_i}(o_i)$ and its own centralized critic $Q_{\phi_i}(\mathbf{o},a_1,\dots,a_n)$, trained by off-policy TD learning from a replay buffer. The actor follows the deterministic policy gradient through its own action only:

$$
\nabla_{\theta_i}J_i=\mathbb{E}_{\mathcal{D}}\Big[\nabla_{\theta_i}\pi_{\theta_i}(o_i)\ \nabla_{a_i}Q_{\phi_i}(\mathbf{o},a_1,\dots,a_n)\big|_{a_i=\pi_{\theta_i}(o_i)}\Big].
$$

Because each agent has its own critic and reward $r_i$, MADDPG applies to competitive and mixed games as well as cooperative ones.

**COMA: a counterfactual baseline for credit assignment.** With a team reward, a centralized critic $Q(s,\mathbf{a})$ still does not say how much agent $i$'s action contributed. Foerster et al. asked a counterfactual question: how much better was $a_i$ than what agent $i$ would do *on average*, if the teammates' actions $\mathbf{a}_{-i}$ stayed fixed?[^foerster2018coma] The answer is the **counterfactual advantage**

$$
A_i(s,\mathbf{a})=Q(s,\mathbf{a})-\sum_{a'_i\in\mathcal{A}_i}\pi_i(a'_i\mid h_i)\,Q\big(s,(\mathbf{a}_{-i},a'_i)\big).
\tag{3}
$$

The subtracted term depends on everything except $a_i$, so it is a valid baseline: it does not change the expected policy gradient, exactly as in [[Policy Gradients#Baselines|Policy Gradients]]. But it removes the part of the team's return that agent $i$ could not influence. COMA's critic outputs $Q(s,(\mathbf{a}_{-i},\cdot))$ for all of agent $i$'s actions in one forward pass, so the baseline costs one evaluation, not $|\mathcal{A}_i|$.

> [!example]- Code: COMA's counterfactual advantage (NumPy)
> ```python
> import numpy as np
>
> def coma_advantage(q_all, pi, a_i):
>     """q_all: (B, |A_i|) critic values Q(s, (a_-i, a')) for each own action a', teammates fixed.
>     pi: (B, |A_i|) agent i's policy at h_i.  a_i: (B,) the action agent i actually took."""
>     baseline = (pi * q_all).sum(axis=1)               # marginalize agent i's own action only
>     return q_all[np.arange(len(a_i)), a_i] - baseline
> ```

**MAPPO.** The simplest CTDE actor-critic is [[TRPO, PPO and GRPO|PPO]] with a centralized value function $V_\phi(s)$ used for the advantage estimates, shared actor parameters across agents, and decentralized actors. Yu et al. found that this "multi-agent PPO", with careful implementation choices, is competitive with or better than the off-policy methods above on SMAC, multi-agent particle environments and Hanabi.[^yu2022] Together with the independent-PPO result, this suggests that much of the difference between MARL methods comes from implementation details and the strength of the underlying single-agent algorithm.

### Learning to communicate

If agents can send messages at execution time, partial observability becomes less damaging: an agent that sees the enemy can tell the others. The question is what to say, and that can be learned.

- **RIAL and DIAL.** Foerster et al. treated messages in two ways.[^foerster2016] In **RIAL** (reinforced inter-agent learning) a message is just another discrete action, chosen with a deep Q-network; agents learn what to send from the team reward alone. In **DIAL** (differentiable inter-agent learning) the message is a real-valued vector during centralized training, so the receiving agent's error can be **backpropagated into the sender's network**: the sender gets direct gradient feedback about how useful its message was. At execution the messages are discretized. On their riddle and MNIST-based tasks, DIAL learned faster and reached better protocols than RIAL.
- **CommNet.** Sukhbaatar et al. let agents exchange continuous vectors inside the policy network itself: at each communication step, every agent's hidden state is updated with the *average* of the other agents' hidden states.[^sukhbaatar2016] The whole team is one differentiable network with shared weights, so it works for any number of agents.
- **TarMAC.** Averaging broadcasts every message to everyone. Das et al. made communication **targeted** with attention: each message carries a key, each receiver forms a query, and a receiver weights incoming messages by query–key similarity,[^das2019] the same mechanism as [[Sequence Models#Scaled dot-product attention|scaled dot-product attention]].

In all three, the communication protocol emerges from optimizing the team reward; nothing forces the messages to be interpretable.

---

## Key takeaways

- With several learners, each agent's environment contains the others and is **non-stationary**; single-agent convergence guarantees no longer apply.
- **Normal-form games** formalize one-shot interaction; a **Nash equilibrium** is a profile in which nobody gains by deviating alone. One always exists in mixed strategies, but it can be inefficient (prisoner's dilemma), non-unique (stag hunt) and hard to compute in general.
- In **two-player zero-sum** games the **minimax theorem** gives a unique value and safe, interchangeable equilibrium strategies, computable by an LP; fictitious play's average strategies converge to them.
- **Markov games** generalize MDPs to many agents; in the zero-sum case the Bellman equation holds with a matrix-game value in place of the max (minimax-Q). **Dec-POMDPs** model cooperative teams with local observations and are NEXP-complete to solve exactly.
- Cooperative deep MARL is organized by information flow: **DTDE** (independent learners; simple, surprisingly strong, but can miss coordinated optima), **CTDE** (centralized critics or mixers during training, local policies at execution), and **learned communication**.
- **Value factorization** (VDN, QMIX) guarantees that local greedy actions are jointly greedy (IGM), at the cost of not representing payoffs where agents must coordinate non-monotonically.
- **Centralized critics** (MADDPG, COMA, MAPPO) make the critic's world stationary; COMA's counterfactual baseline addresses credit assignment.

## Where this shows up next

- This lecture ends the practical half of the series. The "why it works" half starts with [[Finite-Horizon Dynamic Programming]] and [[Dynamic Programming]], whose contraction arguments also underlie Shapley's value iteration for zero-sum Markov games.
- [[Stochastic Approximation]] explains why Q-learning and actor-critic converge in the single-agent case, and makes clear which assumption (a fixed target operator) non-stationary multi-agent learning breaks.
- [[Model-Based Reinforcement Learning]] covers planning with a model; AlphaZero's tree search ([[Q-Learning and SARSA#CNNs for Go: AlphaGo and AlphaZero|Q-Learning and SARSA]]) is planning inside a two-player zero-sum game.
- GAN training ([[Generative Adversarial Networks]]) is itself a two-player zero-sum game: the generator and discriminator solve a minimax problem, trained by alternating updates rather than by an LP.

<!-- References: footnote definitions below render as the numbered "References" list at the bottom of the page -->

[^albrecht2024]: Albrecht, S. V., Christianos, F., & Schäfer, L. (2024). *Multi-Agent Reinforcement Learning: Foundations and Modern Approaches*. MIT Press. [book website](https://www.marl-book.com/)
[^shoham2009]: Shoham, Y., & Leyton-Brown, K. (2009). *Multiagent Systems: Algorithmic, Game-Theoretic, and Logical Foundations*. Cambridge University Press. [book website](https://www.masfoundations.org/)
[^nash1950]: Nash, J. F. (1950). *Equilibrium Points in n-Person Games*. Proceedings of the National Academy of Sciences, 36(1), 48–49. [doi:10.1073/pnas.36.1.48](https://doi.org/10.1073/pnas.36.1.48)
[^daskalakis2009]: Daskalakis, C., Goldberg, P. W., & Papadimitriou, C. H. (2009). *The Complexity of Computing a Nash Equilibrium*. SIAM Journal on Computing, 39(1), 195–259. [doi:10.1137/070699652](https://doi.org/10.1137/070699652)
[^vonneumann1928]: von Neumann, J. (1928). *Zur Theorie der Gesellschaftsspiele*. Mathematische Annalen, 100, 295–320. [doi:10.1007/BF01448847](https://doi.org/10.1007/BF01448847)
[^robinson1951]: Robinson, J. (1951). *An Iterative Method of Solving a Game*. Annals of Mathematics, 54(2), 296–301. [doi:10.2307/1969530](https://doi.org/10.2307/1969530)
[^heinrich2016]: Heinrich, J., & Silver, D. (2016). *Deep Reinforcement Learning from Self-Play in Imperfect-Information Games*. [arXiv:1603.01121](https://arxiv.org/abs/1603.01121)
[^lanctot2017]: Lanctot, M., Zambaldi, V., Gruslys, A., Lazaridou, A., Tuyls, K., Pérolat, J., Silver, D., & Graepel, T. (2017). *A Unified Game-Theoretic Approach to Multiagent Reinforcement Learning*. NeurIPS. [arXiv:1711.00832](https://arxiv.org/abs/1711.00832)
[^shapley1953]: Shapley, L. S. (1953). *Stochastic Games*. Proceedings of the National Academy of Sciences, 39(10), 1095–1100. [doi:10.1073/pnas.39.10.1095](https://doi.org/10.1073/pnas.39.10.1095)
[^littman1994]: Littman, M. L. (1994). *Markov Games as a Framework for Multi-Agent Reinforcement Learning*. ICML, 157–163. [doi:10.1016/B978-1-55860-335-6.50027-1](https://doi.org/10.1016/B978-1-55860-335-6.50027-1)
[^vinyals2019]: Vinyals, O., et al. (2019). *Grandmaster Level in StarCraft II Using Multi-Agent Reinforcement Learning*. Nature, 575, 350–354. [doi:10.1038/s41586-019-1724-z](https://doi.org/10.1038/s41586-019-1724-z)
[^oliehoek2016]: Oliehoek, F. A., & Amato, C. (2016). *A Concise Introduction to Decentralized POMDPs*. Springer. [doi:10.1007/978-3-319-28929-8](https://doi.org/10.1007/978-3-319-28929-8)
[^bernstein2002]: Bernstein, D. S., Givan, R., Immerman, N., & Zilberstein, S. (2002). *The Complexity of Decentralized Control of Markov Decision Processes*. Mathematics of Operations Research, 27(4), 819–840. [doi:10.1287/moor.27.4.819.297](https://doi.org/10.1287/moor.27.4.819.297)
[^hernandezleal2017]: Hernandez-Leal, P., Kaisers, M., Baarslag, T., & Munoz de Cote, E. (2017). *A Survey of Learning in Multiagent Environments: Dealing with Non-Stationarity*. [arXiv:1707.09183](https://arxiv.org/abs/1707.09183)
[^tan1993]: Tan, M. (1993). *Multi-Agent Reinforcement Learning: Independent vs. Cooperative Agents*. ICML, 330–337. [doi:10.1016/B978-1-55860-307-3.50049-6](https://doi.org/10.1016/B978-1-55860-307-3.50049-6)
[^claus1998]: Claus, C., & Boutilier, C. (1998). *The Dynamics of Reinforcement Learning in Cooperative Multiagent Systems*. AAAI, 746–752. [link](https://cdn.aaai.org/AAAI/1998/AAAI98-106.pdf)
[^dewitt2020]: Schroeder de Witt, C., Gupta, T., Makoviichuk, D., Makoviychuk, V., Torr, P. H. S., Sun, M., & Whiteson, S. (2020). *Is Independent Learning All You Need in the StarCraft Multi-Agent Challenge?* [arXiv:2011.09533](https://arxiv.org/abs/2011.09533)
[^samvelyan2019]: Samvelyan, M., Rashid, T., Schroeder de Witt, C., Farquhar, G., Nardelli, N., Rudner, T. G. J., Hung, C.-M., Torr, P. H. S., Foerster, J., & Whiteson, S. (2019). *The StarCraft Multi-Agent Challenge*. AAMAS. [arXiv:1902.04043](https://arxiv.org/abs/1902.04043)
[^sunehag2018]: Sunehag, P., Lever, G., Gruslys, A., Czarnecki, W. M., Zambaldi, V., Jaderberg, M., Lanctot, M., Sonnerat, N., Leibo, J. Z., Tuyls, K., & Graepel, T. (2018). *Value-Decomposition Networks for Cooperative Multi-Agent Learning*. AAMAS. [arXiv:1706.05296](https://arxiv.org/abs/1706.05296)
[^rashid2018]: Rashid, T., Samvelyan, M., Schroeder de Witt, C., Farquhar, G., Foerster, J., & Whiteson, S. (2018). *QMIX: Monotonic Value Function Factorisation for Deep Multi-Agent Reinforcement Learning*. ICML. [arXiv:1803.11485](https://arxiv.org/abs/1803.11485)
[^son2019]: Son, K., Kim, D., Kang, W. J., Hostallero, D. E., & Yi, Y. (2019). *QTRAN: Learning to Factorize with Transformation for Cooperative Multi-Agent Reinforcement Learning*. ICML. [arXiv:1905.05408](https://arxiv.org/abs/1905.05408)
[^rashid2020]: Rashid, T., Farquhar, G., Peng, B., & Whiteson, S. (2020). *Weighted QMIX: Expanding Monotonic Value Function Factorisation for Deep Multi-Agent Reinforcement Learning*. NeurIPS. [arXiv:2006.10800](https://arxiv.org/abs/2006.10800)
[^lowe2017]: Lowe, R., Wu, Y., Tamar, A., Harb, J., Abbeel, P., & Mordatch, I. (2017). *Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments*. NeurIPS. [arXiv:1706.02275](https://arxiv.org/abs/1706.02275)
[^foerster2018coma]: Foerster, J., Farquhar, G., Afouras, T., Nardelli, N., & Whiteson, S. (2018). *Counterfactual Multi-Agent Policy Gradients*. AAAI. [arXiv:1705.08926](https://arxiv.org/abs/1705.08926)
[^yu2022]: Yu, C., Velu, A., Vinitsky, E., Gao, J., Wang, Y., Bayen, A., & Wu, Y. (2022). *The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games*. NeurIPS Datasets and Benchmarks Track. [arXiv:2103.01955](https://arxiv.org/abs/2103.01955)
[^foerster2016]: Foerster, J. N., Assael, Y. M., de Freitas, N., & Whiteson, S. (2016). *Learning to Communicate with Deep Multi-Agent Reinforcement Learning*. NeurIPS. [arXiv:1605.06676](https://arxiv.org/abs/1605.06676)
[^sukhbaatar2016]: Sukhbaatar, S., Szlam, A., & Fergus, R. (2016). *Learning Multiagent Communication with Backpropagation*. NeurIPS. [arXiv:1605.07736](https://arxiv.org/abs/1605.07736)
[^das2019]: Das, A., Gervet, T., Romoff, J., Batra, D., Parikh, D., Rabbat, M., & Pineau, J. (2019). *TarMAC: Targeted Multi-Agent Communication*. ICML. [arXiv:1810.11187](https://arxiv.org/abs/1810.11187)
