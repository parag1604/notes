---
title: Offline Reinforcement Learning
tags:
  - reinforcement-learning
  - offline-rl
  - off-policy
  - conservative-q-learning
date: 2026-11-15
draft: false
prev: "[[Off-Policy Learning with Function Approximation]]"
next: "[[Multi-Agent Reinforcement Learning]]"
---

> **Prerequisites:** [[Imitation Learning#Behaviour Cloning (BC)|behaviour cloning]] and why its errors compound, [[Q-Learning and SARSA]] (the max in the target and [[Q-Learning and SARSA#Maximization bias and Double Q-learning|maximization bias]]), [[Policy Gradients#Off-policy Policy Gradients|importance sampling]], [[Off-Policy Learning with Function Approximation#The deadly triad|the deadly triad]], and [[Actor-Critic Algorithms#Off-policy actor-critic|off-policy actor-critic]] methods.
>
> **TL;DR:** Offline RL learns a policy from a fixed dataset of logged interactions, with no further contact with the environment. It is desirable: no new interaction is needed, any behaviour policy will do, and the learned policy can beat the one that collected the data, for example by **stitching** pieces of different episodes together. It is hard: the data say nothing about actions that were never tried, yet the max in the Bellman target goes looking for exactly those actions, and their estimated values are often wildly wrong. The cure is **pessimism**: constrain the policy to the data (BCQ, BEAR, AWR), push down the values of unseen actions (CQL), or never query them at all (IQL). The catch is that we cannot tell from the data how good the behaviour policy was, so we cannot know how pessimistic to be.
>
> **Code:** [Offline-RL](https://github.com/parag1604/Offline-RL): behaviour cloning, TD3+BC and CQL on the Minari Hopper medium dataset.

**Notation.** The dataset is $\mathcal{D}=\{(s_i,a_i,r_i,s'_i)\}_{i=1}^N$, collected by a **behaviour policy** $\pi_\beta$ (written $b$ in [[Off-Policy Learning with Function Approximation]] and $\pi^\beta$ in [[Imitation Learning]]); $\hat\pi_\beta$ is an estimate of it, and $d^{\pi_\beta}$ is the distribution of states in the data. $(s,a)\sim\mathcal{D}$ means a pair drawn uniformly from the dataset. For off-policy evaluation, $w_{0:t}=\prod_{t'=0}^{t}\pi(a_{t'}\mid s_{t'})/\pi_\beta(a_{t'}\mid s_{t'})$ is a product of importance ratios. Three local constants: the CQL weight $\lambda$, the advantage-weighting temperature $\eta$, and the expectile level $\kappa\in(0,1)$. The presentation follows the structure of the tutorial by Levine, Kumar, Tucker and Fu,[^levine2020] with our own examples and experiments.

## Motivation

Every method in this series so far learns by **trying things**. Q-learning needs an exploration policy, policy gradients need fresh rollouts after every update, and even the off-policy actor-critic methods keep refilling their replay buffer with data from the current policy. Supervised learning, in contrast, became powerful by training once on a large, fixed dataset. Offline RL asks whether reinforcement learning can work the same way: collect the data once (or find data someone else already collected), then learn the best policy you can from it.

The answer has three parts, and they organize this lecture.

1. Offline RL is **desirable**: it removes the most expensive part of RL, and it promises more than imitation.
2. Offline RL is **hard**, for a reason that no amount of data fully removes: counterfactuals.
3. We **still make it work**, with algorithms that are pessimistic about whatever the data do not cover.

---

## The offline setting

An offline RL algorithm receives

$$
\begin{aligned}
&\mathcal{D}=\{(s_i,a_i,r_i,s'_i)\}_{i=1}^N,\\
&s_i\sim d^{\pi_\beta},\quad a_i\sim\pi_\beta(\cdot\mid s_i),\quad r_i=r(s_i,a_i),\quad s'_i\sim p(\cdot\mid s_i,a_i),
\end{aligned}
$$

and must return a policy $\pi$ with a high return $J(\pi)$ in the real MDP. It may not interact with the environment during training. The policy is deployed only at the end (Figure 1). The setting is old, under the name **batch RL**:[^lange2012] fitted Q-iteration with tree ensembles is an early example.[^ernst2005] It became an active field once deep networks made the function approximation powerful enough to be worth the trouble, and once it became clear how badly standard deep RL algorithms fail in it.[^fujimoto2019]

![[Reinforcement Learning/images/offline-rl-setting.svg]]
*Figure 1: (a) online RL, on- or off-policy: the learner alternates between collecting data with its current policy and updating. (b) offline RL: an unknown behaviour policy $\pi_\beta$ produced a dataset $\mathcal{D}$ in the past; the learner sees only $\mathcal{D}$ and is deployed after training.*

Two neighbours help to place it.

- **Off-policy RL** (Q-learning, DDPG, SAC) learns from data of other policies, but keeps collecting. If its value estimates are wrong about some action, it eventually tries that action and finds out. Offline RL never finds out.
- **Imitation learning** also learns from a fixed dataset, but [[Imitation Learning#Behaviour Cloning (BC)|behaviour cloning]] copies $\pi_\beta$ and ignores rewards. Offline RL uses the rewards to do **better** than $\pi_\beta$.

---

## Why offline RL is desirable

**(i) No physical interaction, and any behaviour policy.** Only logs of past interactions are needed. Interaction is often the expensive, slow or dangerous part: a robot that breaks things while exploring, a car that cannot crash to learn, a patient who cannot be given a random treatment. Many such logs already exist: hospital records, recommender-system logs, driving data, previous grasping attempts.[^kalashnikov2018] And there is **no constraint on $\pi_\beta$**. It can be a human expert, a random policy, anything in between, a mixture of several policies, or even hand-written if/else rules (hard-coded logic) from a legacy controller. All the algorithm needs is the transitions and the rewards.

**(ii) Better than behaviour cloning.** Behaviour cloning can at best match $\pi_\beta$, and only if $\pi_\beta$ was good. The **goal** of offline RL is a policy that is at least as good as the policy that collected the data, and ideally better. Two things make "better" possible.

- **Stitching.** Dynamic programming propagates values through states, not through episodes. If one episode passes through a state $M$ on its way to a poor outcome, and another episode reaches the goal from $M$, the value of $M$ learned from the second episode is credited to the first episode's early actions as well. The learned policy can follow a path that **no single episode in the data contains** (Figure 2). Behaviour cloning, which only copies actions, cannot do this.
- **Reweighting.** Even without stitching, if $\pi_\beta$ sometimes takes better actions and sometimes worse ones, the rewards tell which is which, and the policy can take the better ones more often.

![[Reinforcement Learning/images/offline-rl-stitching.svg]]
*Figure 2: stitching. The dataset has two episodes: A → M → X (return 0) and B → M → goal (return 1). Behaviour cloning started at A reaches the goal only half the time, because at M it copies both episodes equally. Q-learning on the same data learns from episode 2 that M leads to the goal, credits that value to the move A → M, and so follows A → M → goal every time: a trajectory that is not in the dataset.*

How sure can we be of "at least as good"? Not unconditionally: with few samples, any estimate can be fooled. What exists are **safe policy improvement** guarantees: with high probability, the learned policy is not much worse than $\pi_\beta$, where "not much" shrinks with the amount of data. Laroche et al. obtain such a guarantee in finite MDPs by falling back to $\pi_\beta$ wherever a state–action pair has too few samples,[^laroche2019] and the CQL paper proves a statement of the same kind for its conservative values (a policy-improvement bound that holds with high probability, up to sampling-error terms).[^kumar2020cql]

**(iii) Parallelization and reuse.** Data can be collected by many agents, people or sources in parallel, with no need to coordinate with a learner, and the same dataset can be reused for many training runs: new algorithms, new hyperparameters, new reward functions. This is also what makes shared benchmark datasets possible.[^fu2020]

---

## Why offline RL is hard

### (i) Counterfactuals

The fundamental problem is the **counterfactual**: if a state–action pair is not in the dataset, we do not know what happens when that action is executed. No algorithm can recover this information from $\mathcal{D}$. In a small table, an unseen pair simply has no estimate. With deep networks it is worse: the network *does* output a Q-value for every action, and for out-of-distribution (OOD) actions that value is an extrapolation that nobody checked.

Consider what Q-learning does with such a network. It fits $\hat Q$ to targets

$$
y=r+\gamma\max_{a'}\hat Q(s',a'),
$$

and the max ranges over **all** actions, including those that $\pi_\beta$ never took in $s'$. If any of their values is overestimated, the max finds it. The overestimate is copied into the target, propagated backwards through every bootstrapped update, and the final greedy policy chooses the overestimated action. Figure 3 shows the first step of this process for a single state. Five networks fitted to the same data agree with each other and with the truth where there are data; outside, each extrapolates in its own way, and all five maximizers lie far from the data.

![[Reinforcement Learning/images/offline-rl-extrapolation.svg]]
*Figure 3: Q-values for one state with a one-dimensional action. The dataset's actions (orange) lie in $[-1.35,0.58]$. Five small ReLU networks fitted to them (blue) match the true $Q$ (grey) on the data, but every one of them is maximized at the edge of the plotted range, $a=3$, with predicted values between about 2 and 17. The true $Q$ there is $-0.44$; the true maximum, 1.0, is near the edge of the data at $a=0.6$.*

This is the **distribution shift** of offline RL. The critic is trained on $(s,a)\sim\mathcal{D}$, so its error is small where $\pi_\beta$ puts mass. The policy is chosen to maximize the critic, so it moves to where the critic is wrong in the optimistic direction, which is typically away from $\pi_\beta$. It is the same shape of problem as in [[Imitation Learning#Analysis: why errors compound|behaviour cloning]] (train on one distribution, act on another), but now the learner is actively searching for the errors. In online RL the same overestimates appear and are corrected: the agent tries the action, observes a poor return and lowers the estimate. Offline, no correction ever arrives.

Even in a table, where nothing is extrapolated, a rarely seen action is a problem. Its estimate comes from a handful of noisy samples, and the max picks whichever noisy estimate happens to be high. This is the [[Q-Learning and SARSA#Maximization bias and Double Q-learning|maximization bias]] again, with no new data to wash it out. Figure 5 below shows a table-based example where it is fatal.

### (ii) Pessimistic, but not too pessimistic

The obvious response is pessimism: distrust anything far from the data. But pessimism has a price, and the right amount depends on something we cannot measure.

- If $\pi_\beta$ is an **expert**, the data contain almost only good actions, and the safest thing is to stay close to $\pi_\beta$. Anything else is an unsupported guess.
- If $\pi_\beta$ is **random**, staying close to it reproduces a random policy. The policy should use the rewards to move far away from $\pi_\beta$, towards the actions that the data show to be good.

The quality of $\pi_\beta$ **cannot be read off the dataset**. A dataset with an average return of 5 is expert data if 5 is the best possible return, and poor data if 100 is possible, and the dataset alone does not tell us the maximum achievable return in the environment. So every offline RL algorithm has a dial, a constraint radius, a penalty weight or a temperature, that sets how far it trusts the data over its own value estimates, and that dial must be set without ever testing the policy. Every method below has such a dial, and the section [[#How pessimistic should we be?]] measures what it does.

---

## Evaluating a policy from logged data

Before improving a policy, consider the simpler problem of **off-policy evaluation** (OPE): estimate $J(\pi)$ for a given $\pi$, from trajectories $\tau^{(1)},\dots,\tau^{(n)}$ of $\pi_\beta$. This is also how we would like to choose hyperparameters and decide whether a learned policy is safe to deploy.

The direct approach is [[Policy Gradients#Off-policy Policy Gradients|importance sampling]]. The dynamics cancel in the trajectory likelihood ratio, leaving the product $w_{0:T-1}$ of per-step ratios:

$$
\hat V_{\text{IS}}=\frac1n\sum_{i=1}^n w^{(i)}_{0:T-1}\sum_{t=0}^{T-1}\gamma^t r^{(i)}_t .
$$

It is unbiased if $\pi_\beta(a\mid s)>0$ wherever $\pi(a\mid s)>0$, and if $\pi_\beta$'s probabilities were logged (otherwise they must be estimated, and the bias of $\hat\pi_\beta$ enters). Three refinements are standard.

- **Per-decision IS.** Reward $r_t$ depends only on actions up to $t$, so it needs only the ratios up to $t$:[^precup2000]

$$
\hat V_{\text{PDIS}}=\frac1n\sum_{i=1}^n\sum_{t=0}^{T-1}\gamma^t\,w^{(i)}_{0:t}\,r^{(i)}_t .
$$

- **Weighted IS.** Divide by $\sum_i w^{(i)}_{0:T-1}$ instead of $n$. This is biased (consistent as $n\to\infty$), but it can never output a value outside the range of observed returns, and its variance is far smaller.
- **Doubly robust.** Use an estimated model $\hat Q$ (e.g. fitted by certainty equivalence) as a control variate, and importance-weight only its residuals:[^jiang2016]<sup>,</sup>[^thomas2016]

$$
\hat V_{\text{DR}}=\frac1n\sum_{i=1}^n\sum_{t=0}^{T-1}\gamma^t\Big[w^{(i)}_{0:t}\big(r^{(i)}_t-\hat Q(s^{(i)}_t,a^{(i)}_t)\big)+w^{(i)}_{0:t-1}\hat V(s^{(i)}_t)\Big],
$$

with $\hat V(s)=\sum_a\pi(a\mid s)\hat Q(s,a)$ and $w_{0:-1}=1$. It is unbiased whenever the ratios are right, whatever $\hat Q$ is, and its variance is small when $\hat Q$ is good.

> [!example]- Code: per-decision importance sampling (NumPy)
> ```python
> import numpy as np
>
> def per_decision_is(trajectories, pi, pi_beta, gamma):
>     """Each trajectory is a list of (s, a, r); pi and pi_beta are |S| x |A| arrays."""
>     estimates = []
>     for traj in trajectories:
>         w, total = 1.0, 0.0
>         for t, (s, a, r) in enumerate(traj):
>             w *= pi[s, a] / pi_beta[s, a]          # w_{0:t}
>             total += gamma ** t * w * r
>         estimates.append(total)
>     return np.mean(estimates)
> ```
> Moving `total += ...` after the loop with the final `w` gives trajectory IS; dividing by the sum of final weights instead of the count gives weighted IS.

The problem is the variance of the product. If each ratio has second moment $\mathbb{E}_{\pi_\beta}[(\pi/\pi_\beta)^2]=1+\chi^2(\pi\,\|\,\pi_\beta)$, the product over $T$ steps has second moment growing like $(1+\chi^2)^T$: exponential in the horizon, however mild the per-step difference (Figure 4). The same product makes importance-sampled policy gradients impractical offline. This is why the practical offline RL algorithms below are built on dynamic programming, which uses only one-step ratios or none at all.

![[Reinforcement Learning/images/offline-rl-ope.svg]]
*Figure 4: relative RMSE of four off-policy estimators of $V^\pi$ on a random 3-state, 2-action MDP with $\gamma=1$. $\pi_\beta$ is uniform, $\pi$ takes the actions with probabilities 0.65 and 0.35, so the second moment of the full weight is $1.09^T$ (about 990 at $T=80$). With 200 trajectories per estimate (500 repetitions), trajectory IS goes from 3% error at $T=2$ to 36% at $T=40$ and 150% at $T=80$; per-decision IS reaches 43% at $T=80$. Weighted IS (7.5%) and doubly robust with a certainty-equivalence model (7.6%) stay usable, at the price of a small bias for weighted IS.*

---

## Making it work: constrain the policy

Most practical methods keep the structure of off-policy actor-critic: evaluate the current policy with a Bellman backup, then improve it. Evaluation backs up $\mathbb{E}_{a'\sim\pi(\cdot\mid s')}\hat Q(s',a')$, so OOD actions are queried exactly when $\pi$ puts mass on them. The most direct fix is therefore to **keep $\pi$ close to $\pi_\beta$**:

$$
\begin{aligned}
\pi_{k+1}=\arg\max_\pi\;&\mathbb{E}_{s\sim\mathcal{D}}\,\mathbb{E}_{a\sim\pi(\cdot\mid s)}\big[\hat Q_k(s,a)\big]\\
\text{subject to}\;&D\big(\pi(\cdot\mid s),\pi_\beta(\cdot\mid s)\big)\le\epsilon\quad\text{for all }s,
\end{aligned}
$$

for some divergence $D$ and radius $\epsilon$. The radius is the dial from the previous section: $\epsilon=0$ is behaviour cloning, $\epsilon=\infty$ is unconstrained (and broken) off-policy RL.

**Explicit constraints** first fit $\hat\pi_\beta$ by behaviour cloning, then enforce the constraint against it.

- **BCQ** (batch-constrained Q-learning) samples candidate actions from a generative model of $\hat\pi_\beta$, lets a small network perturb them slightly, and takes the best candidate under $\hat Q$. The max in the target only ranges over actions that look like the data.[^fujimoto2019]
- **BEAR** constrains the **support** rather than the distribution, using a kernel MMD between samples of $\pi$ and $\hat\pi_\beta$. The distinction matters for poor data: matching a random $\pi_\beta$'s distribution forces a random policy, while staying within its support still allows choosing the best action that the data cover.[^kumar2019bear]
- **BRAC** puts many such choices into one framework (a KL or MMD penalty in the policy objective, the value target, or both)[^wu2019], and TD3+BC shows that simply adding a behaviour-cloning term to the [[Actor-Critic Algorithms#DDPG and TD3|TD3]] actor loss is a strong baseline.[^fujimoto2021]

**Implicit constraints** avoid estimating $\pi_\beta$ altogether. With the KL divergence, the constrained improvement step has a closed-form solution, in which $\pi_\beta$ appears only as a multiplicative factor:

$$
\pi^*(a\mid s)=\frac{1}{Z(s)}\,\pi_\beta(a\mid s)\exp\!\Big(\frac{A(s,a)}{\eta}\Big),\tag{1}
$$

where $A=\hat Q-\hat V$ is the advantage, $Z(s)$ normalizes, and the temperature $\eta>0$ plays the role of the radius $\epsilon$: $\eta\to\infty$ gives $\pi_\beta$, $\eta\to0$ gives the greedy policy restricted to actions $\pi_\beta$ takes.

> [!proof]- Proof of (1)
> Fix $s$ and write the KL constraint as a penalty with multiplier $\eta>0$ (for each $\epsilon$ there is an $\eta$ giving the same solution):
>
> $$
> \begin{aligned}
> \max_{\pi(\cdot\mid s)}\;&\sum_a\pi(a\mid s)A(s,a)-\eta\sum_a\pi(a\mid s)\log\frac{\pi(a\mid s)}{\pi_\beta(a\mid s)}\\
> \text{s.t.}\;&\sum_a\pi(a\mid s)=1.
> \end{aligned}
> $$
>
> The objective is concave in $\pi(\cdot\mid s)$. Setting the derivative of the Lagrangian to zero gives $A(s,a)-\eta\log\frac{\pi(a\mid s)}{\pi_\beta(a\mid s)}-\eta-\nu=0$, where $\nu$ is the multiplier of the normalization. Hence $\pi(a\mid s)\propto\pi_\beta(a\mid s)\exp(A(s,a)/\eta)$, and normalizing gives (1). Actions with $\pi_\beta(a\mid s)=0$ get probability zero: the solution stays inside the support of the data. Subtracting $\hat V(s)$ from $\hat Q$ only changes $Z(s)$.

A parametric policy cannot represent (1) exactly, so project onto it: minimize $\mathbb{E}_s\,D_{\mathrm{KL}}(\pi^*(\cdot\mid s)\,\|\,\pi_\theta(\cdot\mid s))$. Expanding the KL and dropping terms without $\theta$ leaves $\mathbb{E}_{s}\mathbb{E}_{a\sim\pi_\beta}\big[\tfrac{1}{Z(s)}e^{A(s,a)/\eta}\log\pi_\theta(a\mid s)\big]$, an expectation over **dataset pairs**. In practice $Z(s)$ is dropped too. The result is **advantage-weighted regression**: behaviour cloning in which each dataset action is weighted by its exponentiated advantage.[^peng2019]<sup>,</sup>[^nair2020] No action outside $\mathcal{D}$ is ever needed for the policy update.

$$
\max_\theta\;\mathbb{E}_{(s,a)\sim\mathcal{D}}\Big[\exp\!\Big(\frac{\hat A(s,a)}{\eta}\Big)\log\pi_\theta(a\mid s)\Big].
$$

> [!example]- Code: advantage-weighted regression (PyTorch)
> ```python
> # assumes: policy(obs) -> action logits; critics q_net(obs) -> Q(s, .), v_net(obs) -> V(s);
> # a batch (obs, actions) from D and the temperature eta
> with torch.no_grad():
>     adv = q_net(obs).gather(1, actions[:, None]).squeeze(1) - v_net(obs).squeeze(1)
>     weights = torch.exp(adv / eta).clamp(max=100.0)       # exp(A / eta), clipped for stability
> logp = torch.distributions.Categorical(logits=policy(obs)).log_prob(actions)
> loss = -(weights * logp).mean()                           # weighted behaviour cloning
> ```
> With all weights equal this is the behaviour-cloning loss. On a single state, minimizing it drives $\pi_\theta$ to $\hat\pi_\beta(a)\exp(A(a)/\eta)/Z$, which is (1) with the data frequencies in place of $\pi_\beta$.

---

## Making it work: conservative Q-learning

Policy constraints restrict the **actor** and hope the critic is then queried only where it is accurate. **Conservative Q-learning** (CQL) instead changes the **critic**, so that it is pessimistic about exactly the actions the policy would like to take.[^kumar2020cql] The policy-evaluation step adds one term to the usual squared Bellman error:

$$
\begin{aligned}
\hat Q_{k+1}=\arg\min_Q\;&\lambda\Big(\mathbb{E}_{s\sim\mathcal{D},\,a\sim\mu(\cdot\mid s)}\big[Q(s,a)\big]-\mathbb{E}_{(s,a)\sim\mathcal{D}}\big[Q(s,a)\big]\Big)\\
&+\tfrac12\,\mathbb{E}_{(s,a,s')\sim\mathcal{D}}\Big[\big(Q(s,a)-\hat{\mathcal{B}}^\pi\hat Q_k(s,a)\big)^2\Big].
\end{aligned}\tag{2}
$$

Here $\hat{\mathcal{B}}^\pi\hat Q_k(s,a)=r+\gamma\,\mathbb{E}_{a'\sim\pi(\cdot\mid s')}\hat Q_k(s',a')$ is the sampled Bellman backup and $\mu$ is a distribution over actions chosen by the algorithm. The first term **pushes down** Q-values on actions drawn from $\mu$ and **pushes up** Q-values on actions in the data. If $\mu$ is the policy being learned, the critic is pessimistic about the policy's own choices, unless the data support them, in which case the two terms cancel.

In practice, $\mu$ is chosen adversarially, as the distribution that maximizes the first term minus an entropy penalty. The maximizer is $\mu(a\mid s)\propto\exp Q(s,a)$, and the term becomes a log-sum-exp ("CQL($\mathcal{H}$)"):

$$
\lambda\,\mathbb{E}_{s\sim\mathcal{D}}\Big[\log\sum_a\exp Q(s,a)-\mathbb{E}_{a\sim\mathcal{D}(s)}\big[Q(s,a)\big]\Big].
$$

It is a soft maximum of the Q-values minus their average over the dataset's actions, so it penalizes Q-functions whose largest values sit on actions the data do not support. For continuous actions the log-sum-exp is estimated by sampling actions.

> [!example]- Code: the CQL loss for discrete actions (PyTorch)
> ```python
> # assumes: q_net(obs) -> Q(s, .) for every action, target_net a frozen copy; a batch from D:
> # obs, actions, rewards, next_obs, dones; gamma and the CQL weight lam
> q_all = q_net(obs)                                        # (B, |A|)
> q_data = q_all.gather(1, actions[:, None]).squeeze(1)     # Q(s, a) at the dataset actions
> with torch.no_grad():
>     q_next = target_net(next_obs)
>     v_next = (torch.softmax(q_next, dim=1) * q_next).sum(1)   # E_{a'~mu} Q(s', a'), mu = softmax(Q)
>     y = rewards + gamma * (1 - dones) * v_next
> bellman = 0.5 * ((q_data - y) ** 2).mean()
> conservative = (torch.logsumexp(q_all, dim=1) - q_data).mean()  # push down on mu, up on D
> loss = bellman + lam * conservative
> ```
> Here the backup uses the policy $\mu=\operatorname{softmax}(Q)$ that appears in the penalty, which is the case covered by the bound below; replacing `v_next` by `q_next.max(1).values` gives the DQN-style variant. With `lam = 0` this is fitted Q-evaluation.

What does the penalty buy? In the idealized tabular case it gives a **lower bound** on the value of the policy.

> [!note] Proposition (conservative values; Kumar et al., 2020)
> Consider a finite MDP, exact backups ($\hat{\mathcal{B}}^\pi=\mathcal{B}^\pi$), data that cover every action $\mu$ uses ($\pi_\beta(a\mid s)>0$ whenever $\mu(a\mid s)>0$), and $\mu=\pi$. Then the fixed point $\hat Q$ of the iteration (2) satisfies
>
> $$
> \hat V(s):=\sum_a\pi(a\mid s)\hat Q(s,a)\;\le\;V^\pi(s)\quad\text{for every }s,
> $$
>
> with equality everywhere if $\pi=\pi_\beta$. With sampled backups the bound holds with high probability when $\lambda$ is large compared with the sampling error, which shrinks like $1/\sqrt{n(s,a)}$ in the number of samples of each pair.

> [!proof]- Proof sketch
> **The update.** With exact backups, (2) is a separate convex quadratic in each $Q(s,a)$. Writing $d(s)$ for the state frequency in the data, the derivative with respect to $Q(s,a)$ is
>
> $$
> \lambda\,d(s)\big(\mu(a\mid s)-\pi_\beta(a\mid s)\big)+d(s)\,\pi_\beta(a\mid s)\big(Q(s,a)-\mathcal{B}^\pi\hat Q_k(s,a)\big).
> $$
>
> Setting it to zero gives the closed form
>
> $$
> \hat Q_{k+1}(s,a)=\mathcal{B}^\pi\hat Q_k(s,a)-\lambda\Big(\frac{\mu(a\mid s)}{\pi_\beta(a\mid s)}-1\Big).
> $$
>
> Each backup subtracts a fixed penalty $\lambda g(s,a)$, with $g=\mu/\pi_\beta-1$. It is positive on actions that $\mu$ likes more than the data, and negative on actions the data contain more often than $\mu$ would choose them.
>
> **The fixed point.** This is policy evaluation for the reward $r-\lambda g$, so $\hat Q=Q^\pi-\lambda\sum_{k\ge0}\gamma^k(P\Pi)^k g$, where $P$ maps a state-value vector to its expected next-state value and $\Pi$ averages over $\pi(\cdot\mid s)$. Averaging over $\pi$ and using $\Pi(P\Pi)^k=(\Pi P)^k\Pi$,
>
> $$
> \hat V=V^\pi-\lambda\,(I-\gamma P^\pi)^{-1}\Pi g,\qquad (\Pi g)(s)=\sum_a\pi(a\mid s)\Big(\frac{\mu(a\mid s)}{\pi_\beta(a\mid s)}-1\Big),
> $$
>
> with $P^\pi=\Pi P$ the state transition matrix of $\pi$.
>
> **The sign.** With $\mu=\pi$, $(\Pi g)(s)=\sum_a\pi(a\mid s)^2/\pi_\beta(a\mid s)-1\ge0$ by Cauchy–Schwarz: $\big(\sum_a\pi\big)^2\le\sum_a\frac{\pi^2}{\pi_\beta}\sum_a\pi_\beta$. Since $(I-\gamma P^\pi)^{-1}=\sum_k\gamma^k(P^\pi)^k$ has non-negative entries, $\hat V\le V^\pi$. The gap $\sum_a\pi^2/\pi_\beta-1$ is the $\chi^2$ divergence between $\pi$ and $\pi_\beta$: the further the policy strays from the data, the more pessimistic its value, and there is no penalty at all where it agrees with them. The individual $\hat Q(s,a)$ need not lie below $Q^\pi(s,a)$ (the push-up term can raise dataset actions); only the value of the policy is bounded. The sampling-error version adds a term of order $1/\sqrt{n(s,a)}$ to $\mathcal{B}^\pi$, which $\lambda$ must dominate.

The policy is then improved against $\hat Q$ (greedily, or with an actor as in [[Actor-Critic Algorithms#Soft actor-critic: maximum-entropy RL|SAC]]), and the two steps alternate. The weight $\lambda$ is again the dial: $\lambda=0$ is plain off-policy Q-learning, and as $\lambda\to\infty$ the penalty dominates and forces $\operatorname{softmax}(\hat Q(s,\cdot))$ towards the data frequencies, so the greedy policy takes the action $\pi_\beta$ took most often.

---

## Making it work: never leave the data

Both families above still evaluate the critic at actions from the learned policy and then work hard to keep those actions near the data. A third idea is to never query an action outside the dataset at all.

The simplest version evaluates $\pi_\beta$ itself, with the SARSA-style target $r+\gamma\hat Q(s',a')$ using the **next action stored in the data**, then takes one step of constrained improvement such as (1). This "one-step" approach is surprisingly strong.[^brandfonbrener2021] But it improves only once on $\pi_\beta$; it cannot propagate the value of better actions over many steps, so it cannot stitch long paths.

**Implicit Q-learning** (IQL) recovers multi-step improvement without leaving the data.[^kostrikov2021] It replaces the max over actions by an **upper expectile** over the actions in the data. The $\kappa$-expectile of a random variable $X$ is the minimizer of an asymmetric squared loss,

$$
m_\kappa=\arg\min_m\;\mathbb{E}\big[\,|\kappa-\mathbb{1}(X<m)|\,(X-m)^2\big],
$$

which is the mean for $\kappa=\tfrac12$ and approaches the maximum of the support as $\kappa\to1$. IQL fits a state-value network $\hat V(s)$ as the $\kappa$-expectile of $\hat Q(s,a)$ over the dataset's actions in $s$, and then fits $\hat Q$ to $r+\gamma\hat V(s')$. Both losses use only dataset pairs. For $\kappa$ near 1, $\hat V(s)$ approximates the value of the best action that the data contain in $s$: an in-support max, without ever evaluating an unseen action. The policy is extracted at the end by advantage-weighted regression with $A=\hat Q-\hat V$.

> [!example]- Code: the IQL value and Q losses (PyTorch)
> ```python
> def expectile_loss(diff, kappa):
>     """diff = Q(s, a) - V(s) on dataset pairs; kappa in (0, 1)."""
>     weight = torch.abs(kappa - (diff < 0).float())      # kappa above V, 1 - kappa below
>     return (weight * diff ** 2).mean()
>
> # assumes: q_net, target_q, v_net and a batch (obs, actions, rewards, next_obs, dones) from D
> with torch.no_grad():
>     q_data = target_q(obs).gather(1, actions[:, None]).squeeze(1)
> v_loss = expectile_loss(q_data - v_net(obs).squeeze(1), kappa)
> with torch.no_grad():
>     y = rewards + gamma * (1 - dones) * v_net(next_obs).squeeze(1)   # no max over actions
> q_loss = 0.5 * ((q_net(obs).gather(1, actions[:, None]).squeeze(1) - y) ** 2).mean()
> ```
> Every Q-value in both losses is evaluated at a dataset action, so the critic is never asked about an action it has not seen.

Here $\kappa$ is the dial: $\kappa=\tfrac12$ is SARSA evaluation of $\pi_\beta$ (the one-step method), and $\kappa\to1$ is Q-learning restricted to actions in the data.

### The methods side by side

Figure 5 runs tabular versions of these methods on a small problem built to expose the failure. A corridor has five states and a goal. In every state the action "advance" moves one step to the right (entering the goal pays 10), and three "detour" actions stay put and pay a noisy reward with mean $-1$ and standard deviation 3. Detouring forever is worth $-20$, the optimal policy is worth 8.15 from the start, and the behaviour policy, which advances with probability 0.7, is worth 5.50 ($\gamma=0.95$).

![[Reinforcement Learning/images/offline-rl-corridor.svg]]
*Figure 5: tabular offline RL on the corridor, 40 datasets per size. (a) The true value of the learned policy (mean ± standard error). Offline Q-learning learns a detour loop on small datasets (mean value $-17.6$ with 10 episodes, $-5.8$ with 100) and reaches the optimum only with about 500 episodes; CQL ($\lambda=10$) finds the optimal policy from every dataset size; IQL ($\kappa=0.7$, $\eta=1$) is poor on the smallest datasets (0.0 with 10 episodes), beats $\pi_\beta$ from 50 episodes on, and its stochastic policy ends at 7.6; behaviour cloning stays at 5.5. (b) Median value estimates at the start state against the truth (symlog scale). With 10 episodes offline Q-learning believes it will earn 55 and earns $-18$; CQL's median estimate of the value of its soft policy $\mu$ is within 0.25 of that policy's true value at every dataset size.*

The failure in (a) is the counterfactual problem in miniature. A detour seen once or twice may have a positive empirical reward. Its Q-value then becomes $\hat r+\gamma\hat Q(s,\text{detour})$, a loop that the max happily follows to an estimated value of $\hat r/(1-\gamma)$, twenty times the noise. Nothing in the data contradicts it, because the data do not contain the long run of detours that would. CQL's push-down penalty lowers exactly those rarely taken actions; IQL never takes a max at all, but its policy at $\kappa=0.7$ still places some weight on detours. Panel (b) also shows that CQL's estimate is close to the truth rather than safely below it: the lower bound of the proposition needs $\lambda$ to dominate the sampling error, and here it roughly balances it.

---

## How pessimistic should we be?

Each method above has a dial between "trust the data" and "trust the critic". Figure 6 turns two of the dials on three datasets of the same size, collected by an expert, a medium and a random behaviour policy. The left panel uses the KL-constrained policy (1), computed exactly on the empirical MDP (the backup is the corresponding soft value), and the right panel uses CQL.

![[Reinforcement Learning/images/offline-rl-pessimism.svg]]
*Figure 6: true value of the learned policy against the strength of pessimism, for datasets of 50 episodes from an expert ($\pi_\beta$ advances with probability 0.95, dotted green line at 7.80), a medium (0.7, 5.50) and a random policy (0.25, $-5.18$); 40 datasets each, mean ± standard error; dashed grey: optimal, 8.15. (a) KL-constrained policy with temperature $\eta$. Expert data need $\eta\ge2$ (values 7.6 to 7.8; at $\eta\le0.5$ the policy loops in detours, $-9.4$ to $-15.3$). Random data need the opposite: $\eta=0.2$ gives 8.07, while $\eta=100$ falls to $-4.8$, close to $\pi_\beta$. Medium data do best in between ($\eta=1$ to 2, 6.7). (b) CQL with weight $\lambda$. Expert and medium data need $\lambda\ge1$; random data are fine up to $\lambda=3$ and collapse for $\lambda\ge30$ ($-18$ to $-19.5$), where the greedy policy follows the data's (random) most frequent action.*

No single setting works for all three datasets. With expert data, the detours are seen rarely, their noisy estimates are untrustworthy, and only a strong constraint is safe. With random data, every action is seen often enough to be estimated well, and a strong constraint merely copies a bad policy. This is the tension of the previous section, measured. The two curves cross: the setting that is best for one dataset is among the worst for the other, and nothing in the datasets themselves reveals which case we are in. In practice the dial is chosen with off-policy evaluation, with a small amount of online testing, or by rules of thumb from benchmarks, and how to do this reliably is still open.[^paine2020]

---

## Model-based offline RL

A learned dynamics model is another way to use the data: fit $\hat p(s'\mid s,a)$ and $\hat r(s,a)$ on $\mathcal{D}$ and optimize the policy on synthetic rollouts, as in [[Model-Based Reinforcement Learning#Model-free learning on model data: short rollouts|MBPO-style short rollouts]]. The model is accurate where the data are and unreliable elsewhere, so the policy will exploit model errors exactly as a value-based method exploits Q-errors. The offline fixes are again pessimistic.

- **MOPO** penalizes the reward by an estimate $u(s,a)$ of the model's error, $\tilde r(s,a)=\hat r(s,a)-c\,u(s,a)$, with $u$ taken from the disagreement of an ensemble of models. If $u$ bounds the model error, the [[Model-Based Reinforcement Learning#How model errors become value errors: the simulation lemma|simulation lemma]] turns the penalized return into a lower bound on the true return.[^yu2020]
- **MOReL** builds a "pessimistic MDP": wherever the ensemble disagrees, the model transitions to an absorbing halt state with a large negative reward, so the policy learns to stay where the model is trustworthy.[^kidambi2020]

Model-based methods generalize more freely than policy constraints (the model may predict well for actions near, but not in, the data), which helps when the data are narrow.

## Offline RL as sequence modelling

A different line of work drops value functions entirely. **Decision Transformer** trains a causal [[Sequence Models#Attention and transformers|transformer]] on trajectories written as sequences of (return-to-go, state, action) tokens, where the return-to-go is $\sum_{t'\ge t}r_{t'}$, and at test time conditions on a high desired return.[^chen2021] It is return-conditioned behaviour cloning: simple and stable, but without dynamic programming it has no explicit mechanism for stitching, and it relies on good trajectories being present in the data. Trajectory Transformer models whole trajectories and plans with beam search over them.[^janner2021]

---

## Open problems

The tutorial[^levine2020] closes with open problems, several of which this lecture has run into.

- **Evaluation and hyperparameter selection without interaction.** Figure 6 shows that the dial matters as much as the method, and Figure 4 shows why setting it by importance sampling is hard over long horizons.
- **How much pessimism?** Conservatism protects against counterfactual errors, but costs performance whenever the data could have supported a bolder policy. Optimism is the right principle when the agent can still collect data ([[Multi-Armed Bandits#Upper Confidence Bound (UCB)|UCB]]); pessimism when it cannot. A principled way to set the amount from the data alone is missing.
- **Offline-to-online.** A policy pretrained offline is often fine-tuned online. Pessimistic critics can make this slow at first, which motivated methods such as AWAC.[^nair2020]
- **Datasets.** Results depend strongly on how the data were collected (expert, mixed, random, narrow or broad). Benchmarks such as D4RL make this explicit.[^fu2020]

---

## Key takeaways

- Offline RL learns from a fixed dataset of logged interactions. It needs no new interaction, accepts any behaviour policy (an expert, a random policy, hand-written rules), allows data to be collected in parallel and reused, and aims to **beat** the behaviour policy, for example by **stitching** parts of different episodes.
- The core difficulty is **counterfactual**: the data say nothing about actions that were not taken, and the max in the Bellman target actively seeks out the actions whose values are most overestimated. Offline, those errors are never corrected by new experience.
- **Importance sampling** evaluates policies without bias, but its variance grows exponentially with the horizon; weighted and doubly robust estimators help.
- Practical algorithms add **pessimism**: constrain the policy to the data (BCQ, BEAR, BRAC, AWR), penalize the values of actions the data do not support (CQL, whose tabular fixed point lower-bounds the policy's value), or use only in-sample actions (IQL). Model-based methods penalize model uncertainty (MOPO, MOReL).
- Every method has a dial between trusting the data and trusting the critic. **Expert data want strong pessimism and random data want weak pessimism**, and the data alone cannot tell which case we are in. Choosing the dial without interacting remains an open problem.

## Where this shows up next

- [[Multi-Agent Reinforcement Learning]], next: several learners at once, where each agent's environment includes the others.
- [[Model-Based Reinforcement Learning]]: the simulation lemma behind MOPO's penalty, and how learned models are used for planning and data generation.
- [[Off-Policy Learning with Function Approximation]] and [[Stochastic Approximation]]: why bootstrapping with function approximation on off-policy data can diverge, and what is known about convergence.
- [[Language Representations and Language Models#From pretrained models to assistants|Language models]]: DPO learns a policy from a fixed dataset of preference pairs with a KL tie to a reference policy, the same closed form as (1).

<!-- References: footnote definitions below render as the numbered "References" list at the bottom of the page -->

[^levine2020]: Levine, S., Kumar, A., Tucker, G., & Fu, J. (2020). *Offline Reinforcement Learning: Tutorial, Review, and Perspectives on Open Problems*. arXiv:2005.01643. [arXiv](https://arxiv.org/abs/2005.01643)
[^lange2012]: Lange, S., Gabel, T., & Riedmiller, M. (2012). *Batch Reinforcement Learning*. In Wiering, M., & van Otterlo, M. (eds.), *Reinforcement Learning: State-of-the-Art*, 45–73. Springer. [doi:10.1007/978-3-642-27645-3_2](https://doi.org/10.1007/978-3-642-27645-3_2)
[^ernst2005]: Ernst, D., Geurts, P., & Wehenkel, L. (2005). *Tree-Based Batch Mode Reinforcement Learning*. Journal of Machine Learning Research, 6, 503–556. [jmlr.org](https://www.jmlr.org/papers/v6/ernst05a.html)
[^fujimoto2019]: Fujimoto, S., Meger, D., & Precup, D. (2019). *Off-Policy Deep Reinforcement Learning without Exploration*. ICML. [arXiv:1812.02900](https://arxiv.org/abs/1812.02900)
[^kalashnikov2018]: Kalashnikov, D., Irpan, A., Pastor, P., et al. (2018). *QT-Opt: Scalable Deep Reinforcement Learning for Vision-Based Robotic Manipulation*. CoRL. [arXiv:1806.10293](https://arxiv.org/abs/1806.10293)
[^laroche2019]: Laroche, R., Trichelair, P., & Tachet des Combes, R. (2019). *Safe Policy Improvement with Baseline Bootstrapping*. ICML, PMLR 97, 3652–3661. [proceedings.mlr.press](https://proceedings.mlr.press/v97/laroche19a.html)
[^kumar2020cql]: Kumar, A., Zhou, A., Tucker, G., & Levine, S. (2020). *Conservative Q-Learning for Offline Reinforcement Learning*. NeurIPS. [arXiv:2006.04779](https://arxiv.org/abs/2006.04779)
[^fu2020]: Fu, J., Kumar, A., Nachum, O., Tucker, G., & Levine, S. (2020). *D4RL: Datasets for Deep Data-Driven Reinforcement Learning*. arXiv:2004.07219. [arXiv](https://arxiv.org/abs/2004.07219)
[^precup2000]: Precup, D., Sutton, R. S., & Singh, S. (2000). *Eligibility Traces for Off-Policy Policy Evaluation*. ICML. [scholarworks.umass.edu](https://scholarworks.umass.edu/cs_faculty_pubs/80/)
[^jiang2016]: Jiang, N., & Li, L. (2016). *Doubly Robust Off-policy Value Evaluation for Reinforcement Learning*. ICML. [arXiv:1511.03722](https://arxiv.org/abs/1511.03722)
[^thomas2016]: Thomas, P. S., & Brunskill, E. (2016). *Data-Efficient Off-Policy Policy Evaluation for Reinforcement Learning*. ICML. [arXiv:1604.00923](https://arxiv.org/abs/1604.00923)
[^kumar2019bear]: Kumar, A., Fu, J., Tucker, G., & Levine, S. (2019). *Stabilizing Off-Policy Q-Learning via Bootstrapping Error Reduction*. NeurIPS. [arXiv:1906.00949](https://arxiv.org/abs/1906.00949)
[^wu2019]: Wu, Y., Tucker, G., & Nachum, O. (2019). *Behavior Regularized Offline Reinforcement Learning*. arXiv:1911.11361. [arXiv](https://arxiv.org/abs/1911.11361)
[^fujimoto2021]: Fujimoto, S., & Gu, S. S. (2021). *A Minimalist Approach to Offline Reinforcement Learning*. NeurIPS. [arXiv:2106.06860](https://arxiv.org/abs/2106.06860)
[^peng2019]: Peng, X. B., Kumar, A., Zhang, G., & Levine, S. (2019). *Advantage-Weighted Regression: Simple and Scalable Off-Policy Reinforcement Learning*. arXiv:1910.00177. [arXiv](https://arxiv.org/abs/1910.00177)
[^nair2020]: Nair, A., Gupta, A., Dalal, M., & Levine, S. (2020). *AWAC: Accelerating Online Reinforcement Learning with Offline Datasets*. arXiv:2006.09359. [arXiv](https://arxiv.org/abs/2006.09359)
[^brandfonbrener2021]: Brandfonbrener, D., Whitney, W. F., Ranganath, R., & Bruna, J. (2021). *Offline RL Without Off-Policy Evaluation*. NeurIPS. [arXiv:2106.08909](https://arxiv.org/abs/2106.08909)
[^kostrikov2021]: Kostrikov, I., Nair, A., & Levine, S. (2022). *Offline Reinforcement Learning with Implicit Q-Learning*. ICLR. [arXiv:2110.06169](https://arxiv.org/abs/2110.06169)
[^paine2020]: Paine, T. L., Paduraru, C., Michi, A., Gulcehre, C., Zolna, K., et al. (2020). *Hyperparameter Selection for Offline Reinforcement Learning*. arXiv:2007.09055. [arXiv](https://arxiv.org/abs/2007.09055)
[^yu2020]: Yu, T., Thomas, G., Yu, L., Ermon, S., Zou, J., Levine, S., Finn, C., & Ma, T. (2020). *MOPO: Model-based Offline Policy Optimization*. NeurIPS. [arXiv:2005.13239](https://arxiv.org/abs/2005.13239)
[^kidambi2020]: Kidambi, R., Rajeswaran, A., Netrapalli, P., & Joachims, T. (2020). *MOReL: Model-Based Offline Reinforcement Learning*. NeurIPS. [arXiv:2005.05951](https://arxiv.org/abs/2005.05951)
[^chen2021]: Chen, L., Lu, K., Rajeswaran, A., Lee, K., Grover, A., Laskin, M., Abbeel, P., Srinivas, A., & Mordatch, I. (2021). *Decision Transformer: Reinforcement Learning via Sequence Modeling*. NeurIPS. [arXiv:2106.01345](https://arxiv.org/abs/2106.01345)
[^janner2021]: Janner, M., Li, Q., & Levine, S. (2021). *Offline Reinforcement Learning as One Big Sequence Modeling Problem*. NeurIPS. [arXiv:2106.02039](https://arxiv.org/abs/2106.02039)
