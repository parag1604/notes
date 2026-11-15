---
title: TRPO, PPO and GRPO
tags:
  - reinforcement-learning
  - policy-gradients
  - trust-region
  - ppo
  - grpo
date: 2026-11-15
draft: false
prev: "[[Policy Gradients]]"
next: "[[Actor-Critic Algorithms]]"
---

> **Prerequisites:** [[Policy Gradients]] (REINFORCE, baselines, reward-to-go, and especially [[Policy Gradients#Off-policy Policy Gradients|off-policy policy gradients]] with the per-step importance ratio), [[Introduction to Reinforcement Learning]] (discounting, $V^\pi$, $Q^\pi$, $A^\pi$). For the optimization tools: [[Multivariable Calculus#The quadratic model|second-order Taylor models]], [[Multivariable Calculus#Constrained optimization: Lagrange multipliers|Lagrange multipliers]] and [[First-Order Optimization#Line search|line search]].
>
> **TL;DR:** A policy-gradient step that is small in parameter space can be huge in policy space, and one bad step ruins the data collected next. **TRPO** maximizes an importance-weighted surrogate inside a KL-divergence trust region, which a theorem shows gives monotonic improvement; it is a natural-gradient step computed with conjugate gradient. **PPO** gets most of the benefit with a first-order trick, a clipped surrogate that removes the incentive to move the probability ratio outside $[1-\epsilon,1+\epsilon]$, so each batch can be reused for several epochs. All three are policy-gradient methods; what changes is the **baseline**. PPO learns a value function by *regression on Monte Carlo (or $\lambda$-) returns*; **GRPO** drops the learned baseline and uses the mean (and standard deviation) of the rewards of a group of samples for the same prompt. The next lecture, [[Actor-Critic Algorithms]], learns the critic by bootstrapped Bellman updates.
>
> **Code:** [Policy-Gradients](https://github.com/parag1604/Policy-Gradients): `version11.py` (off-policy REINFORCE with importance weights) and `version12.py` (PPO from scratch, compared with REINFORCE and importance sampling on CartPole and InvertedPendulum).

**Notation used here.** The policy that collected the current batch is $\pi_{\theta_{\text{old}}}$ and the one being optimized is $\pi_\theta$. (In [[Policy Gradients]] these were $\pi_\theta$ and $\pi_{\theta'}$; the subscript "old" is the convention of the papers this lecture follows.) The per-step probability ratio is $\rho_t(\theta)=\pi_\theta(a_t\mid s_t)/\pi_{\theta_{\text{old}}}(a_t\mid s_t)$. We work in the discounted infinite-horizon setting with $\gamma\in[0,1)$ and write $J(\pi)=\mathbb{E}_{s_0\sim\rho_0}[V^\pi(s_0)]$, or $J(\theta)$ for $J(\pi_\theta)$. The **discounted state distribution** is $d^\pi(s)=(1-\gamma)\sum_{t\ge0}\gamma^t\Pr(s_t=s\mid\pi)$. Local symbols: the trust-region radius is $\delta$, PPO's clip range is $\epsilon$, the KL-penalty coefficient is $\beta$, the GRPO group size is $m$, and the Fisher information matrix is $\mathbf{F}$.

## Motivation

[[Policy Gradients|REINFORCE]] takes one gradient step per batch and throws the batch away. That is wasteful, and it also leaves a question open: **how big should the step be?** Two facts make this harder than in supervised learning.

1. **The step in parameter space is not the step in policy space.** The learning rate $\alpha$ fixes $\lVert\Delta\theta\rVert$, but what matters is how much the *behaviour* changes. For a softmax policy, the same $\Delta\theta$ moves a policy near $50/50$ a lot and a nearly deterministic policy hardly at all (Figure 1). In a deep network the relation varies wildly between parameters and between states.
2. **A bad step poisons the data.** In supervised learning, an overshoot is corrected at the next step because the data stays the same. In RL the next batch is collected *by the new policy*. If the step makes the policy collapse, for example into always pushing the cart left, the next batch contains only that behaviour, the gradient estimate is uninformative, and training may never recover.

![[Reinforcement Learning/images/trpo-ppo-grpo-parameter-vs-policy.svg]]
*Figure 1: a two-action policy $\pi_\theta(a=1)=\sigma(\theta)$. Left: the same step $\Delta\theta=1$ changes the action probability by 0.231 from $\theta=0$ but only by 0.011 from $\theta=4$. Right: the KL divergence between the policies before and after a unit step is 0.120 at $\theta=0$ and 0.0065 at $\theta=4$, about 18 times smaller. The dashed curve is the quadratic approximation $\frac12F(\theta)\Delta\theta^2$ with the Fisher information $F(\theta)=\sigma(\theta)(1-\sigma(\theta))$, which the natural gradient below uses as its local metric.*

[[Policy Gradients#Off-policy Policy Gradients|Policy Gradients]] already met the idea that fixes both problems. To reuse data from $\pi_{\theta_{\text{old}}}$ we weighted each step by the ratio $\rho_t(\theta)$ and *ignored the change in the state distribution*, which is only justified while $\pi_\theta$ stays close to $\pi_{\theta_{\text{old}}}$. This lecture makes "close" precise (TRPO), makes it cheap (PPO), and then removes the learned value function altogether (GRPO). The presentation of TRPO follows CS 285, Lecture 9.[^cs285]

## How much does a policy change improve the return?

### The performance difference lemma

Everything rests on one identity, which compares two policies through the advantage function of one of them.

**Performance difference lemma** (Kakade & Langford, 2002).[^kakade2002] For any two policies $\pi$ and $\pi'$,

$$
J(\pi')-J(\pi)=\frac{1}{1-\gamma}\,\mathbb{E}_{s\sim d^{\pi'}}\,\mathbb{E}_{a\sim\pi'(\cdot\mid s)}\big[A^\pi(s,a)\big].
\tag{1}
$$

In words: the new policy is better by exactly the average advantage, *measured by the old policy's critic*, of the actions the new policy takes in the states the new policy visits. A greedy policy-improvement step ([[Dynamic Programming#Policy improvement|policy iteration]]) picks $\pi'$ with $\mathbb{E}_{a\sim\pi'}[A^\pi(s,a)]\ge0$ in every state, so (1) shows at once that it cannot get worse.

> [!proof]- Proof of the performance difference lemma
> Take a trajectory of $\pi'$. Since $A^\pi(s_t,a_t)=\mathbb{E}\big[r_t+\gamma V^\pi(s_{t+1})-V^\pi(s_t)\mid s_t,a_t\big]$, the tower property gives
>
> $$
> \begin{aligned}
> \mathbb{E}_{\tau\sim\pi'}\Big[\sum_{t\ge0}\gamma^tA^\pi(s_t,a_t)\Big]&=\mathbb{E}_{\tau\sim\pi'}\Big[\sum_{t\ge0}\gamma^t\big(r_t+\gamma V^\pi(s_{t+1})-V^\pi(s_t)\big)\Big]\\
> &=\mathbb{E}_{\tau\sim\pi'}\Big[\sum_{t\ge0}\gamma^tr_t\Big]-\mathbb{E}_{s_0\sim\rho_0}\big[V^\pi(s_0)\big]\\
> &=J(\pi')-J(\pi).
> \end{aligned}
> $$
>
> The value terms telescope: $\gamma^{t+1}V^\pi(s_{t+1})$ cancels the $-\gamma^{t+1}V^\pi(s_{t+1})$ of the next step, leaving only $-V^\pi(s_0)$ (bounded rewards and $\gamma<1$ make all sums converge). Finally, $\mathbb{E}_{\tau\sim\pi'}\big[\sum_t\gamma^tf(s_t,a_t)\big]=\frac{1}{1-\gamma}\mathbb{E}_{s\sim d^{\pi'},a\sim\pi'}[f(s,a)]$ by the definition of $d^{\pi'}$.

### The surrogate objective

Equation (1) is exact but useless as it stands: the states are drawn from $d^{\pi'}$, the distribution of the policy we have not yet run. Replace it by the distribution we *do* have samples from, $d^\pi$. Then rewrite the inner expectation with an importance ratio, which only involves the action at a single state:

$$
\begin{aligned}
L_\pi(\pi')&=J(\pi)+\frac{1}{1-\gamma}\,\mathbb{E}_{s\sim d^{\pi}}\,\mathbb{E}_{a\sim\pi'(\cdot\mid s)}\big[A^\pi(s,a)\big]\\
&=J(\pi)+\frac{1}{1-\gamma}\,\mathbb{E}_{s\sim d^{\pi},\,a\sim\pi(\cdot\mid s)}\Big[\frac{\pi'(a\mid s)}{\pi(a\mid s)}\,A^\pi(s,a)\Big].
\end{aligned}
\tag{2}
$$

With $\pi=\pi_{\theta_{\text{old}}}$ and $\pi'=\pi_\theta$, the last expectation is $\mathbb{E}[\rho_t(\theta)\,A^{\pi_{\theta_{\text{old}}}}(s_t,a_t)]$, which we can estimate from the batch. Up to the advantage in place of $\hat Q$, this is exactly the "first-order" off-policy objective of [[Policy Gradients#Off-policy Policy Gradients|Policy Gradients]], now with a name, $L_{\theta_{\text{old}}}(\theta)$.

The surrogate is a good local model of $J$. It agrees with $J$ at $\theta_{\text{old}}$, and so does its gradient: differentiating (2) at $\theta=\theta_{\text{old}}$ gives $\frac{1}{1-\gamma}\mathbb{E}\big[\nabla_\theta\log\pi_\theta(a\mid s)\,A^{\pi_{\theta_{\text{old}}}}(s,a)\big]$, the policy gradient. So a small enough step that improves $L$ improves $J$. The question is how small.

### A lower bound that guarantees improvement

Schulman et al. (2015) bounded the error of the surrogate by how far the policy moves.[^schulman2015trpo] Let $A_{\max}=\max_{s,a}\lvert A^\pi(s,a)\rvert$ and let $D_{\mathrm{KL}}^{\max}(\pi,\pi')=\max_sD_{\mathrm{KL}}\big(\pi(\cdot\mid s)\,\|\,\pi'(\cdot\mid s)\big)$. Then

$$
J(\pi')\ \ge\ L_\pi(\pi')-C\,D_{\mathrm{KL}}^{\max}(\pi,\pi'),\qquad C=\frac{4\gamma A_{\max}}{(1-\gamma)^2}.
\tag{3}
$$

> [!proof]- Proof sketch of (3)
> Write $\bar A(s)=\mathbb{E}_{a\sim\pi'(\cdot\mid s)}[A^\pi(s,a)]$. By (1) and (2), $J(\pi')-L_\pi(\pi')=\sum_t\gamma^t\big(\mathbb{E}_{s_t\sim\pi'}[\bar A(s_t)]-\mathbb{E}_{s_t\sim\pi}[\bar A(s_t)]\big)$, the error from using the wrong state distribution.
>
> 1. **$\bar A$ is small.** Because $\mathbb{E}_{a\sim\pi}[A^\pi(s,a)]=0$, we have $\bar A(s)=\sum_a\big(\pi'(a\mid s)-\pi(a\mid s)\big)A^\pi(s,a)$, so $\lvert\bar A(s)\rvert\le2\eta A_{\max}$, where $\eta=\max_sD_{\mathrm{TV}}\big(\pi(\cdot\mid s),\pi'(\cdot\mid s)\big)$ and $D_{\mathrm{TV}}$ is half the $\ell_1$ distance.
> 2. **The state distributions are close.** Couple the two policies so that they choose the same action with probability at least $1-\eta$ in every state. Up to time $t$ the two trajectories coincide with probability at least $(1-\eta)^t$, so the two expectations of $\bar A(s_t)$ differ by at most $\big(1-(1-\eta)^t\big)\cdot2\cdot2\eta A_{\max}$.
> 3. **Sum the geometric series:** $\sum_t\gamma^t\big(1-(1-\eta)^t\big)=\frac{\gamma\eta}{(1-\gamma)(1-\gamma+\gamma\eta)}\le\frac{\gamma\eta}{(1-\gamma)^2}$. Together, $\lvert J(\pi')-L_\pi(\pi')\rvert\le\frac{4\gamma A_{\max}}{(1-\gamma)^2}\eta^2$.
> 4. **From TV to KL:** Pinsker's inequality gives $D_{\mathrm{TV}}^2\le\frac12D_{\mathrm{KL}}\le D_{\mathrm{KL}}$, which yields (3).
>
> The full proof is in the appendix of the TRPO paper.

The right-hand side of (3) is a **minorizer**: call it $M(\pi')$. It lies below $J$ everywhere and touches it at $\pi'=\pi$, because $L_\pi(\pi)=J(\pi)$ and the KL term is zero there. So if $\pi_{\text{new}}$ maximizes $M$,

$$
J(\pi_{\text{new}})-J(\pi)\ \ge\ M(\pi_{\text{new}})-M(\pi)\ \ge\ 0.
$$

Repeating this step, a *minorize–maximize* algorithm, improves $J$ **monotonically**. It is a policy-iteration scheme that never takes a step its own lower bound cannot vouch for.

![[Reinforcement Learning/images/trpo-ppo-grpo-lower-bound.svg]]
*Figure 2: exact curves for a two-state MDP ($\gamma=0.6$) whose policy has a single shared parameter, $\pi_\theta(\text{go}\mid s)=\sigma(\theta)$ in both states. "Go" leaves the home state (reward 0.2 for staying) for the field state (reward 1 for staying), but the same parameter also makes the agent leave the field. Starting from $\theta_{\text{old}}=0$ ($J=0.550$), the surrogate $L$ keeps rising as $\theta\to-\infty$, where the true return is only 0.500. The lower bound (3) peaks just next to $\theta_{\text{old}}$, at a guaranteed but tiny gain ($J=0.569$). The shaded KL trust region with $\delta=0.05$ allows a much larger step, to $\theta=-0.63$ with $J=0.659$; the best policy, $J=0.700$, is at $\theta=-1.32$.*

Figure 2 shows both the promise and the problem. The surrogate on its own is dangerous: it ignores that visiting the field more often changes *which states matter*. The bound fixes this but is very pessimistic. Here $C=9.3$, and repeating the minorize–maximize step from $\theta=0$ climbs only from 0.550 to 0.660 in ten iterations. With $\gamma=0.99$, $C$ would be in the tens of thousands times $A_{\max}$, and the guaranteed steps would be microscopic.

## Trust Region Policy Optimization

### From a penalty to a constraint

TRPO keeps the structure of (3) but makes two practical changes.[^schulman2015trpo]

1. **A constraint instead of a penalty.** No good value of $C$ is known in advance, so fix the *size* of the step instead: maximize the surrogate subject to a KL budget $\delta$.
2. **An average instead of a maximum.** The maximum over all states cannot be estimated from samples; the average KL over visited states can.

$$
\begin{aligned}
&\max_\theta\ \ \mathbb{E}_{s,a\sim\pi_{\theta_{\text{old}}}}\big[\rho(\theta)\,\hat A\big]\\
&\text{subject to}\quad\bar D_{\mathrm{KL}}(\theta_{\text{old}},\theta)\le\delta,\\
&\text{where}\quad\bar D_{\mathrm{KL}}(\theta_{\text{old}},\theta)=\mathbb{E}_{s\sim\pi_{\theta_{\text{old}}}}\Big[D_{\mathrm{KL}}\big(\pi_{\theta_{\text{old}}}(\cdot\mid s)\,\big\|\,\pi_\theta(\cdot\mid s)\big)\Big].
\end{aligned}
$$

The theory no longer applies exactly, so the monotonic-improvement guarantee becomes a heuristic. In Figure 2 the trust-region step with $\delta=0.05$ jumps from 0.550 to 0.660 in one iteration and to 0.700 in the next, then oscillates between about 0.66 and 0.70: it reaches the optimum quickly, but individual steps can go down. TRPO's paper used $\delta=0.01$.

### The natural policy gradient

To solve the constrained problem, approximate both sides around $\theta_{\text{old}}$: the objective to first order and the constraint to second order. With $\Delta=\theta-\theta_{\text{old}}$ and $\mathbf{g}$ the policy gradient at $\theta_{\text{old}}$,

$$
L_{\theta_{\text{old}}}(\theta)\approx L_{\theta_{\text{old}}}(\theta_{\text{old}})+\mathbf{g}^\top\Delta,\qquad\bar D_{\mathrm{KL}}(\theta_{\text{old}},\theta)\approx\tfrac12\,\Delta^\top\mathbf{F}\,\Delta,
$$

where $\mathbf{F}$ is the **Fisher information matrix** of the policy,

$$
\mathbf{F}=\mathbb{E}_{s\sim\pi_{\theta_{\text{old}}},\,a\sim\pi_{\theta_{\text{old}}}(\cdot\mid s)}\Big[\nabla_\theta\log\pi_\theta(a\mid s)\,\nabla_\theta\log\pi_\theta(a\mid s)^\top\Big]_{\theta=\theta_{\text{old}}}.
$$

Maximizing a linear function over the ellipsoid $\frac12\Delta^\top\mathbf{F}\Delta\le\delta$ gives

$$
\Delta^*=\sqrt{\frac{2\delta}{\mathbf{g}^\top\mathbf{F}^{-1}\mathbf{g}}}\ \mathbf{F}^{-1}\mathbf{g}.
\tag{4}
$$

The direction $\mathbf{F}^{-1}\mathbf{g}$ is the **natural gradient** (Amari, 1998),[^amari1998] introduced for policies by Kakade (2001).[^kakade2001] Plain gradient ascent maximizes $\mathbf{g}^\top\Delta$ over a *Euclidean* ball $\lVert\Delta\rVert\le r$; the natural gradient does the same over a ball measured in KL divergence, i.e. in *policy* space. The result does not depend on how the policy is parameterized (to first order), which is exactly the cure for Figure 1.

> [!proof]- Why the Fisher matrix is the curvature of the KL divergence, and the derivation of (4)
> **KL Hessian.** Fix a state and write $p_0=\pi_{\theta_{\text{old}}}(\cdot\mid s)$. Then $D_{\mathrm{KL}}(p_0\,\|\,\pi_\theta)=\mathbb{E}_{a\sim p_0}[\log p_0(a)-\log\pi_\theta(a)]$. At $\theta=\theta_{\text{old}}$ it is zero, and its gradient is $-\mathbb{E}_{a\sim p_0}[\nabla\log\pi_\theta(a)]=-\sum_a\nabla\pi_\theta(a)=-\nabla\sum_a\pi_\theta(a)=0$. Its Hessian is $-\mathbb{E}_{a\sim p_0}[\nabla^2\log\pi_\theta(a)]$, and since $\nabla^2\log\pi=\frac{\nabla^2\pi}{\pi}-\nabla\log\pi\,\nabla\log\pi^\top$ and $\mathbb{E}_{p_0}[\nabla^2\pi/\pi]=\nabla^2\sum_a\pi=0$, the Hessian equals $\mathbb{E}_{a\sim p_0}[\nabla\log\pi\,\nabla\log\pi^\top]$. Averaging over states gives $\mathbf{F}$, so the second-order Taylor model of the KL divergence is $\frac12\Delta^\top\mathbf{F}\Delta$.
>
> **The step.** Maximize $\mathbf{g}^\top\Delta$ subject to $\frac12\Delta^\top\mathbf{F}\Delta=\delta$ (the optimum is on the boundary because the objective is linear). The Lagrangian condition $\mathbf{g}=\mu\mathbf{F}\Delta$ gives $\Delta=\mathbf{F}^{-1}\mathbf{g}/\mu$. Substituting into the constraint, $\frac{1}{2\mu^2}\mathbf{g}^\top\mathbf{F}^{-1}\mathbf{g}=\delta$, so $\mu=\sqrt{\mathbf{g}^\top\mathbf{F}^{-1}\mathbf{g}/(2\delta)}$, which is (4).

### Solving with conjugate gradient

A policy network has millions of parameters, so $\mathbf{F}$ can be neither stored nor inverted. TRPO never forms it. It solves $\mathbf{F}\mathbf{x}=\mathbf{g}$ with the **conjugate gradient** method,[^shewchuk1994] which only needs products $\mathbf{F}\mathbf{v}$. A Fisher-vector product is a Hessian-vector product of the average KL divergence, which automatic differentiation computes with two backward passes: differentiate the KL, take the inner product with $\mathbf{v}$, and differentiate again. About ten CG iterations suffice.

> [!example]- Code: the natural-gradient step with Fisher-vector products and conjugate gradient (PyTorch)
> ```python
> # assumes: theta (n,) flat policy parameters (requires_grad); log_probs(theta) -> (S, K) log pi_theta(.|s)
> # on S visited states; p_old (S, K) = pi_theta_old(.|s), detached; g (n,) the policy gradient; delta
> def fvp(v, damping=1e-3):              # F v = Hessian of the mean KL times v; F is never formed
>     kl = (p_old * (p_old.log() - log_probs(theta))).sum(-1).mean()
>     grad = torch.autograd.grad(kl, theta, create_graph=True)[0]
>     return torch.autograd.grad(grad @ v, theta)[0] + damping * v
>
> def conjugate_gradient(fvp, b, iters=10):   # approximately solve F x = b
>     x, r = torch.zeros_like(b), b.clone()
>     d, rr = r.clone(), r @ r
>     for _ in range(iters):
>         Fd = fvp(d)
>         step_size = rr / (d @ Fd)
>         x, r = x + step_size * d, r - step_size * Fd
>         rr_new = r @ r
>         d, rr = r + (rr_new / rr) * d, rr_new
>     return x
>
> x = conjugate_gradient(fvp, g)                     # natural-gradient direction F^{-1} g
> full_step = torch.sqrt(2 * delta / (x @ fvp(x))) * x   # to the edge of the trust region, eq. (4)
> ```
> The small `damping` adds $10^{-3}\mathbf{I}$ to $\mathbf{F}$, which keeps CG stable when $\mathbf{F}$ is nearly singular. On a toy softmax policy with 6 parameters, ten iterations match the exact solve of $(\mathbf{F}+10^{-3}\mathbf{I})\mathbf{x}=\mathbf{g}$.

The quadratic model of the KL is only approximate, so TRPO finishes with a **backtracking line search** along the proposed step.

> [!example] Algorithm: Trust Region Policy Optimization (TRPO)
> Schulman et al. (2015).
> **Repeat** for a fixed budget of iterations:
> 1. Run $\pi_{\theta_{\text{old}}}$ to collect a batch of trajectories, and store $\log\pi_{\theta_{\text{old}}}(a_t\mid s_t)$.
> 2. Estimate advantages $\hat A_t$: returns minus a learned baseline $\hat V(s_t)$, or GAE (next lecture).
> 3. Compute the policy gradient $\mathbf{g}=\nabla_\theta\frac1N\sum_t\rho_t(\theta)\hat A_t$ at $\theta=\theta_{\text{old}}$.
> 4. Approximately solve $\mathbf{F}\mathbf{x}=\mathbf{g}$ with about 10 conjugate-gradient iterations, using Fisher-vector products.
> 5. Set the full step $\Delta=\sqrt{2\delta/(\mathbf{x}^\top\mathbf{F}\mathbf{x})}\;\mathbf{x}$.
> 6. Line search: try $\theta=\theta_{\text{old}}+b^j\Delta$ for $j=0,1,2,\dots$ (e.g. $b=0.5$) and accept the first one that increases the surrogate and has $\bar D_{\mathrm{KL}}\le\delta$.
> 7. Refit the baseline $\hat V$ by regression on the returns of the batch.

TRPO was a landmark: it learned simulated locomotion from scratch and Atari games from pixels with the same algorithm and little tuning.[^schulman2015trpo] But it is awkward. The second-order machinery is complicated to implement, it does not mix well with architectures that share parameters between the policy and the value function, and each batch still yields only *one* policy update.

## Proximal Policy Optimization

### The clipped surrogate

PPO (Schulman et al., 2017) asks: can we keep $\pi_\theta$ near $\pi_{\theta_{\text{old}}}$ with plain first-order SGD, and therefore take *many* minibatch steps on each batch?[^schulman2017ppo] Its main idea is to change the objective so that moving a ratio too far stops paying:

$$
L^{\mathrm{CLIP}}(\theta)=\mathbb{E}_t\Big[\min\Big(\rho_t(\theta)\,\hat A_t,\ \operatorname{clip}\big(\rho_t(\theta),1-\epsilon,1+\epsilon\big)\,\hat A_t\Big)\Big],
\tag{5}
$$

with $\epsilon=0.2$ a typical value. Read it one sample at a time (Figure 3).

- **$\hat A_t>0$, a better-than-average action.** We want $\rho_t$ larger. The objective is $\min(\rho_t,1+\epsilon)\,\hat A_t$: it grows with $\rho_t$ up to $1+\epsilon$ and is then flat. Once the action's probability has gone up by 20%, this sample's gradient is exactly zero; there is nothing more to gain from it.
- **$\hat A_t<0$, a worse-than-average action.** We want $\rho_t$ smaller. The objective is $\max(\rho_t,1-\epsilon)\,\hat A_t$, which is flat below $1-\epsilon$.
- **Moves in the wrong direction are never clipped.** If an update has *lowered* the probability of a good action ($\rho_t<1-\epsilon$ with $\hat A_t>0$), the unclipped term is the smaller one, and the gradient still pushes the ratio back up.

So $L^{\mathrm{CLIP}}$ is a **pessimistic lower bound** on the unclipped surrogate: it counts every loss in full but caps every gain. Near $\rho_t=1$ the two agree, so at $\theta=\theta_{\text{old}}$ the gradient of (5) is the ordinary policy gradient.

![[Reinforcement Learning/images/trpo-ppo-grpo-clipped-objective.svg]]
*Figure 3: the contribution of one sample to the clipped objective (5), as a function of its probability ratio, with $|\hat A|=1$ and $\epsilon=0.2$. The shaded regions are where the sample's gradient is zero: above $1+\epsilon$ for a good action (left), below $1-\epsilon$ for a bad one (right). The dotted line is the unclipped importance-weighted surrogate of [[Policy Gradients]], which keeps rewarding larger moves.*

**Clipping the objective is not clipping the weight.** A tempting alternative is to cap the importance weight, $\min(\rho_t,c)\,\hat A_t\nabla\log\pi_\theta$. A capped weight still multiplies $\nabla\log\pi_\theta$, so every sample keeps pushing (by a biased amount) and nothing stops the policy drifting away from the data. A clipped *objective* gives zero gradient to the samples that have already moved enough. The Policy-Gradients repository shows the difference: capping the weights in `version11.py` collapsed 3 of 5 CartPole seeds when combined with a baseline.

**Clipping is not a hard trust region either.** Nothing forbids a ratio from leaving $[1-\epsilon,1+\epsilon]$: other samples' gradients move shared parameters, and an Adam step can overshoot. The clip removes the *incentive*, not the possibility. Practitioners therefore monitor two numbers each update: the **clip fraction** (the share of ratios outside the band) and an estimate of the KL divergence from $\pi_{\theta_{\text{old}}}$, and often stop the epochs early if the KL exceeds a target. Engstrom et al. (2020) found that PPO's ratios do leave the band in practice, and that much of PPO's edge over TRPO came from implementation details rather than the clipping itself.[^engstrom2020]

> [!example]- Code: the PPO minibatch loss (PyTorch)
> ```python
> # assumes, for one minibatch of B steps: policy.log_prob(obs, acts) -> log pi_theta(a_t|s_t) (B,),
> # old_logp (B,) stored at collection time, adv (B,) normalized advantages, returns (B,) critic targets,
> # value_net(obs) -> (B, 1), policy.entropy(obs) -> (B,), eps = 0.2
> logp = policy.log_prob(obs, acts)
> ratio = torch.exp(logp - old_logp)                         # rho_t(theta), computed in log space
> surr = torch.min(ratio * adv, ratio.clamp(1 - eps, 1 + eps) * adv)
> policy_loss = -surr.mean()                                 # minus the clipped surrogate (5)
> value_loss = F.mse_loss(value_net(obs).squeeze(-1), returns)   # regression of V_phi on its targets
> loss = policy_loss + value_loss - ent_coef * policy.entropy(obs).mean()
> optimizer.zero_grad()
> loss.backward()
> optimizer.step()
> ```
> This is the inner loop of `version12.py` in the Policy-Gradients repository, which uses two Adam optimizers (one per network) and clips each network's gradient norm at 0.5. For a sample whose ratio is past $1+\epsilon$ with $\hat A_t>0$ (or below $1-\epsilon$ with $\hat A_t<0$), `torch.min` selects the clamped term, whose derivative is zero.

### The KL-penalty variant

The PPO paper also tried the Lagrangian version of TRPO's constraint, $\mathbb{E}_t\big[\rho_t(\theta)\hat A_t-\beta\,D_{\mathrm{KL}}\big(\pi_{\theta_{\text{old}}}(\cdot\mid s_t)\,\|\,\pi_\theta(\cdot\mid s_t)\big)\big]$, with $\beta$ adapted after each update: halved if the measured KL fell well below a target and doubled if it rose well above it. In their benchmarks clipping worked better.[^schulman2017ppo] The KL penalty returns in RLHF and GRPO, but there it measures the distance to a *fixed reference* model, not to the previous iterate.

### The critic in PPO: regression on returns

PPO, as usually run, also learns a value function $\hat V_\phi$, and this is where it differs from the next lecture. $\hat V_\phi$ is a **baseline**, fitted by **regression**: after each batch, minimize $\big(\hat V_\phi(s_t)-\hat G_t\big)^2$ on targets $\hat G_t$ computed from the batch's rewards.

- With **Monte Carlo targets**, $\hat G_t=\sum_{k\ge0}\gamma^kr_{t+k}$ (the discounted reward-to-go), PPO is REINFORCE with a learned baseline plus a clipped, multi-epoch policy update. The critic never bootstraps from its own predictions.
- Standard implementations, including `version12.py`, use **GAE($\lambda$)** advantages with $\lambda\approx0.95$, and the matching **$\lambda$-return** $\hat G_t=\hat A_t^{\mathrm{GAE}}+\hat V_\phi(s_t)$ as the critic's target. For $\lambda<1$ these targets do contain the critic's own predictions, so this is a mild form of bootstrapping. With $\lambda=1$ the target is the Monte Carlo return again (bootstrapping only where an episode is cut off by a time limit). GAE and the $\lambda$-return are developed properly in [[Actor-Critic Algorithms#Generalized advantage estimation|the next lecture]].

Either way, the value function is fit to targets *computed once per batch* and only serves to centre the policy gradient. The defining move of [[Actor-Critic Algorithms]], learning the critic by bootstrapped Bellman (TD) updates, possibly one transition at a time and off-policy from a replay buffer, comes next.

> [!example] Algorithm: Proximal Policy Optimization (PPO-clip)
> Schulman et al. (2017).
> **Repeat** for a fixed budget of iterations:
> 1. Run $\pi_{\theta_{\text{old}}}$ (often in several parallel environments) for a fixed number of steps; store $s_t,a_t,r_t$ and $\log\pi_{\theta_{\text{old}}}(a_t\mid s_t)$.
> 2. Compute advantages $\hat A_t$ (GAE with the current $\hat V_\phi$, or returns minus $\hat V_\phi$) and critic targets $\hat G_t$, then normalize the advantages to zero mean and unit variance.
> 3. For $K$ epochs (typically 3 to 10): shuffle the batch, split it into minibatches, and on each take an Adam step on $-L^{\mathrm{CLIP}}+c_v\,(\hat V_\phi-\hat G)^2-c_H\,\mathcal{H}[\pi_\theta]$, where $\mathcal{H}$ is the policy's entropy.
> 4. Optionally stop the epochs early if the estimated KL divergence from $\pi_{\theta_{\text{old}}}$ exceeds a target.
> 5. Set $\theta_{\text{old}}\leftarrow\theta$.

### What matters in practice

PPO is simple to state, but its reported performance depends on many details. Huang et al. (2022) list 37 of them in widely used implementations;[^huang2022] Engstrom et al. (2020) showed that a handful change results substantially.[^engstrom2020] The ones that matter most:

- **Advantage normalization** per batch or minibatch, which fixes the scale of the policy step regardless of the reward scale.
- **Learning-rate annealing and gradient-norm clipping** (e.g. at 0.5).
- **Observation and reward normalization** (running statistics), and orthogonal initialization of the networks.
- **Time-limit truncation handled correctly**: bootstrap from $\hat V_\phi$ at a truncated step, but not at a true terminal state (the GAE code in [[Actor-Critic Algorithms#Generalized advantage estimation|Actor-Critic Algorithms]] does this).
- **An entropy bonus** $c_H\,\mathcal{H}[\pi_\theta]$ for exploration, and sometimes clipping of the value update as well.

**In the repository.** The Policy-Gradients repository compares, with 5 seeds each and the same number of new transitions per update, REINFORCE with a learned baseline (one gradient step per batch), per-decision importance sampling with 5 steps per batch, and PPO with $K=5$ and $K=10$ epochs. On CartPole-v1 both PPO variants ended at the maximum return of 500 in all 5 seeds, within 3 000 to 20 000 steps, while the importance-sampling runs ended at 204 and 258 in two seeds. On InvertedPendulum-v5, PPO reached the maximum of 1000 in every seed, REINFORCE reached 950 in 2 of 5 seeds, and the importance-sampling runs drifted far from the data (a median KL of about 140 per update) and failed in every seed. PPO's policy moved by a KL of only 0.005 to 0.009 per update. Part of the gap also comes from GAE with a learned value function, which the other methods did not use.

## Group Relative Policy Optimization

### Policy gradients for language models

When a language model is fine-tuned with RL, the "state" is a prompt $q$ (plus the tokens generated so far), an "action" is the next token, and a complete response $o$ is one episode. The reward usually arrives only at the end: a reward model's score in RLHF, or, for mathematics and code, a **verifiable reward** such as "is the final answer correct?" or "do the unit tests pass?". RLHF with PPO is described in [[Language Representations and Language Models#From pretrained models to assistants|Language Representations and Language Models]], along with DPO, which avoids RL altogether. Here we look at one algorithm that took over RL fine-tuning for reasoning.

PPO's critic is a problem at this scale. It is typically another network of the same size as the policy, so it doubles the memory and compute next to the policy, the frozen reference model and the reward model. It must also predict, at every token, the expected final reward of a response that has barely started, from a single reward at the end. That is a hard regression problem, and a poor critic gives poor advantages.

### Replace the critic by a group of samples

GRPO (Shao et al., 2024, introduced with DeepSeekMath) keeps PPO's clipped update and removes the value function.[^shao2024] For each prompt $q$ it samples a **group** of $m$ responses $o_1,\dots,o_m$ from $\pi_{\theta_{\text{old}}}$, scores them, $r_1,\dots,r_m$, and gives every token of response $i$ the same **group-relative advantage**

$$
\hat A_{i,t}=\frac{r_i-\operatorname{mean}(r_1,\dots,r_m)}{\operatorname{std}(r_1,\dots,r_m)}.
$$

The group mean is a Monte Carlo estimate of $V^{\pi_{\theta_{\text{old}}}}(q)$, the expected reward of the current policy on this prompt. It is the same quantity PPO's critic is trained to predict, but **computed fresh for each prompt from $m$ rollouts instead of learned**. This is possible because a prompt is a state we can return to as often as we like. In most RL problems we cannot reset the environment to the same state and try again (a real robot or a game in progress), which is why a learned function $\hat V(s)$ that generalizes across states is needed there. TRPO's "vine" sampling scheme used the same reset-and-retry idea in simulation.[^schulman2015trpo]

The objective is PPO's, averaged over the tokens of each response and over the group, with a KL penalty towards the frozen reference model $\pi_{\text{ref}}$ (usually the supervised fine-tuned model) placed *in the loss*:

$$
\begin{aligned}
J_{\mathrm{GRPO}}(\theta)=\ &\mathbb{E}_{q,\ \{o_i\}\sim\pi_{\theta_{\text{old}}}}\Bigg[\frac1m\sum_{i=1}^{m}\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}\Big(\\
&\quad\min\big(\rho_{i,t}\hat A_{i,t},\ \operatorname{clip}(\rho_{i,t},1-\epsilon,1+\epsilon)\hat A_{i,t}\big)-\beta\,\hat D_{i,t}\Big)\Bigg],
\end{aligned}
\tag{6}
$$

where $\rho_{i,t}=\pi_\theta(o_{i,t}\mid q,o_{i,<t})/\pi_{\theta_{\text{old}}}(o_{i,t}\mid q,o_{i,<t})$, and $\hat D_{i,t}$ is a per-token estimate of $D_{\mathrm{KL}}(\pi_\theta\,\|\,\pi_{\text{ref}})$:

$$
\hat D_{i,t}=\frac{\pi_{\text{ref}}(o_{i,t}\mid\cdot)}{\pi_\theta(o_{i,t}\mid\cdot)}-\log\frac{\pi_{\text{ref}}(o_{i,t}\mid\cdot)}{\pi_\theta(o_{i,t}\mid\cdot)}-1.
$$

This estimator is never negative (because $x-\log x-1\ge0$) and its expectation under $\pi_\theta$ is exactly the KL divergence.[^schulmankl] (PPO-based RLHF instead subtracts the KL from the reward, token by token, so it enters the advantages through the critic.) DeepSeekMath used groups of $m=64$ samples per question and $\beta=0.04$, and DeepSeek-R1 later used GRPO with rule-based accuracy and format rewards to train reasoning from a base model.[^shao2024]<sup>,</sup>[^deepseekr1] DeepSeekMath also gives a process-supervision variant, in which a reward for each reasoning step is normalized within the group and each token's advantage is the sum of the normalized rewards of the steps from that token on.

> [!example]- Code: group-relative advantages and the GRPO loss (PyTorch)
> ```python
> # assumes: rewards (P, m) for m responses to each of P prompts; logp, old_logp, ref_logp (P, m, L)
> # per-token log-probs of the sampled responses under pi_theta, pi_theta_old, pi_ref; mask (P, m, L)
> # is 1 on response tokens, 0 on padding; eps = 0.2, beta = 0.04
> adv = (rewards - rewards.mean(1, keepdim=True)) / (rewards.std(1, keepdim=True) + 1e-4)
> adv = adv[:, :, None]                                  # every token of response i gets A_i
> ratio = torch.exp(logp - old_logp)
> surr = torch.min(ratio * adv, ratio.clamp(1 - eps, 1 + eps) * adv)
> log_r = ref_logp - logp                                # log(pi_ref / pi_theta) per token
> kl = torch.exp(log_r) - log_r - 1                      # >= 0; unbiased for KL(pi_theta || pi_ref)
> per_token = surr - beta * kl
> per_response = (per_token * mask).sum(-1) / mask.sum(-1)   # the 1/|o_i| average over tokens
> loss = -per_response.mean()                            # minus (6): mean over responses and prompts
> ```
> There is no value network anywhere: `rewards.mean(1)` plays its role. `ref_logp` comes from a frozen copy of the starting model, computed without gradients. The small constant in the denominator keeps groups whose rewards are all equal at $\hat A=0$ instead of dividing by zero.

### What the group baseline does, exactly

Three facts about the group-relative advantage, all simple to check.

**The mean is (almost) an unbiased baseline.** Response $i$ is part of its own group mean, so $\bar r$ is not independent of $o_i$, and [[Policy Gradients#Baselines|Policy Gradients]] warned that a baseline computed from the same batch adds a small bias. Here the bias is only a rescaling. With the **leave-one-out** mean $\bar r_{-i}$ of the other $m-1$ rewards,

$$
r_i-\bar r=\frac{m-1}{m}\big(r_i-\bar r_{-i}\big),
$$

and $\bar r_{-i}$ does not depend on $o_i$, so it is a genuine baseline. Mean-centred advantages therefore give an unbiased policy gradient multiplied by $\frac{m-1}{m}$. Using $\bar r_{-i}$ directly is the **RLOO** estimator, which Ahmadian et al. (2024) found to match or beat PPO for RLHF at a fraction of the cost.[^ahmadian2024]

**Dividing by the standard deviation reweights prompts.** The std depends on $r_i$ too, and unlike the mean it changes the *direction* of the summed gradient: each prompt's contribution is scaled by $1/\operatorname{std}$. With 0/1 rewards and $k$ correct answers out of $m$, the std is $\sqrt{q(1-q)}$ with $q=k/m$, so a prompt with one correct answer out of 8 is weighted about 3 times more than its mean-centred value (Figure 4, left). Prompts that the model almost always or almost never solves gain weight relative to those it solves half the time. Liu et al. (2025) argue that this, and the per-response $1/|o_i|$ average in (6), bias training, the latter towards long incorrect responses, and propose removing both ("Dr. GRPO").[^liu2025]

**Groups with equal rewards teach nothing.** If all $m$ responses are right, or all wrong, every advantage is zero and the prompt contributes no policy gradient (only the KL term). With 0/1 rewards this happens with probability $p^m+(1-p)^m$ when the model solves the prompt with probability $p$: 0.66 for $p=0.05$ and $m=8$ (Figure 4, right). Larger groups help, and so does choosing training prompts of intermediate difficulty for the current model.

![[Reinforcement Learning/images/trpo-ppo-grpo-group-advantages.svg]]
*Figure 4: group-relative advantages with 0/1 rewards, computed exactly from the binomial distribution of the number of correct answers. Left: the average $|\hat A_i|$ per sample in a group of $m=8$, among groups that are not all equal. Mean-centring alone gives 0.25 to prompts solved with probability 0.05 and 0.44 at $p=0.5$; dividing by the group std raises these to 0.70 and 0.94, a relative boost for very easy and very hard prompts. Right: the probability that all $m$ rewards are equal, so that the group gives no policy gradient. At $p=0.05$ it is 0.82, 0.66 and 0.44 for $m=4$, 8 and 16.*

### Why it suits LLMs with verifiable rewards

- **No critic to train or store.** Memory goes to the policy, the reference model and sampling.
- **Outcome rewards fit the group baseline.** With one reward per response, a per-token critic has little to learn from, whereas the group mean compares whole responses, which is what the reward judges.
- **Sampling many responses per prompt is cheap and natural** for a generative model, and verifiable rewards (an answer checker, unit tests) cannot be fooled the way a learned reward model can.

The price is $m$ rollouts per prompt, and the method relies on being able to repeat a state. For a robot, a video game or any environment we cannot reset at will, a learned critic remains necessary.

## The critic, from none to bootstrapped

All the methods of this lecture and the previous one are policy-gradient methods. They differ in where the baseline comes from.

| Method | Baseline for state $s_t$ (or prompt $q$) | How it is obtained | Bootstraps? |
|---|---|---|---|
| REINFORCE | none, or the batch-average return | computed from the batch | no |
| REINFORCE with a learned baseline | $\hat V_\phi(s_t)$ | regression on Monte Carlo returns | no |
| PPO (as usually run) | $\hat V_\phi(s_t)$ | regression on $\lambda$-returns ($=$ Monte Carlo at $\lambda=1$) | mildly, for $\lambda<1$ |
| GRPO | mean reward of $m$ samples for the same $q$ | recomputed for each prompt, nothing learned | no |
| Actor-critic (next lecture) | $\hat V_\phi$ or $\hat Q_\phi$ | Bellman/TD updates on its own predictions | yes |

Moving down the table trades variance for bias and compute. Monte Carlo baselines are unbiased but need complete episodes; bootstrapped critics learn from single transitions and can reuse off-policy data, at the price of bias whenever the critic is wrong.

## Key takeaways

- **Step size is the hard part of policy gradients.** A step that is small in parameters can be large in behaviour, and a bad step corrupts the next batch.
- **Performance difference lemma:** $J(\pi')-J(\pi)$ is the expected advantage of $\pi'$'s actions under $\pi'$'s states. Swapping in $\pi$'s states gives the surrogate $L$, accurate while the policies are close.
- **TRPO** bounds the surrogate's error by the KL divergence, which gives monotonic improvement in theory, and in practice maximizes $L$ inside a KL trust region. The step is a **natural gradient**, $\mathbf{F}^{-1}\mathbf{g}$, computed by conjugate gradient and checked by a line search.
- **PPO** clips the probability ratio inside the objective, so a sample stops contributing once its ratio has moved by $\epsilon$ in the helpful direction. This allows several epochs of minibatch SGD per batch. Its value function is fitted by regression on Monte Carlo or $\lambda$-returns, and implementation details matter a lot.
- **GRPO** keeps PPO's clipped update but replaces the learned critic by the mean (and std) of the rewards of $m$ responses to the same prompt, with a KL penalty to a reference model in the loss. The mean is an unbiased baseline up to a factor $\frac{m-1}{m}$; the std reweights prompts; groups with equal rewards carry no gradient.

## Where this shows up next

- [[Actor-Critic Algorithms]] (next) learns the critic by bootstrapped TD updates, develops GAE (the advantage estimator PPO uses in practice), and moves to off-policy actor-critics (DDPG, TD3, SAC).
- [[Language Representations and Language Models#From pretrained models to assistants|Language Representations and Language Models]]: RLHF with PPO, and DPO, which removes the RL loop.
- [[Offline Reinforcement Learning]] takes the "stay close to the data" idea to its extreme: no new data at all, so the policy must stay close to the behaviour policy.
- [[Dynamic Programming#Policy improvement|Dynamic Programming]] proves the policy improvement theorem that the performance difference lemma generalizes, and [[Stochastic Approximation]] gives the tools for convergence of sampled updates.

<!-- References: footnote definitions below render as the numbered "References" list at the bottom of the page -->

[^cs285]: Levine, S. *CS 285: Deep Reinforcement Learning*, UC Berkeley, Lecture 9 (Advanced Policy Gradients). [course page](https://rail.eecs.berkeley.edu/deeprlcourse/)
[^kakade2002]: Kakade, S., & Langford, J. (2002). *Approximately Optimal Approximate Reinforcement Learning*. ICML, 267–274. [link](https://mlanthology.org/icml/2002/kakade2002icml-approximately/)
[^schulman2015trpo]: Schulman, J., Levine, S., Moritz, P., Jordan, M. I., & Abbeel, P. (2015). *Trust Region Policy Optimization*. ICML. [arXiv:1502.05477](https://arxiv.org/abs/1502.05477)
[^amari1998]: Amari, S. (1998). *Natural Gradient Works Efficiently in Learning*. Neural Computation, 10(2), 251–276. [doi:10.1162/089976698300017746](https://doi.org/10.1162/089976698300017746)
[^kakade2001]: Kakade, S. (2001). *A Natural Policy Gradient*. NeurIPS 14. [link](https://papers.nips.cc/paper_files/paper/2001/hash/4b86abe48d358ecf194c56c69108433e-Abstract.html)
[^shewchuk1994]: Shewchuk, J. R. (1994). *An Introduction to the Conjugate Gradient Method Without the Agonizing Pain*. Technical report, Carnegie Mellon University. [pdf](https://www.cs.cmu.edu/~quake-papers/painless-conjugate-gradient.pdf)
[^schulman2017ppo]: Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). *Proximal Policy Optimization Algorithms*. [arXiv:1707.06347](https://arxiv.org/abs/1707.06347)
[^engstrom2020]: Engstrom, L., Ilyas, A., Santurkar, S., Tsipras, D., Janoos, F., Rudolph, L., & Madry, A. (2020). *Implementation Matters in Deep Policy Gradients: A Case Study on PPO and TRPO*. ICLR. [arXiv:2005.12729](https://arxiv.org/abs/2005.12729)
[^huang2022]: Huang, S., Dossa, R. F. J., Raffin, A., Kanervisto, A., & Wang, W. (2022). *The 37 Implementation Details of Proximal Policy Optimization*. ICLR Blog Track. [link](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/)
[^shao2024]: Shao, Z., Wang, P., Zhu, Q., Xu, R., Song, J., Bi, X., Zhang, H., Zhang, M., Li, Y. K., Wu, Y., & Guo, D. (2024). *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*. [arXiv:2402.03300](https://arxiv.org/abs/2402.03300)
[^schulmankl]: Schulman, J. (2020). *Approximating KL Divergence*. Blog post. [link](http://joschu.net/blog/kl-approx.html)
[^deepseekr1]: DeepSeek-AI (2025). *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*. [arXiv:2501.12948](https://arxiv.org/abs/2501.12948)
[^ahmadian2024]: Ahmadian, A., Cremer, C., Gallé, M., Fadaee, M., Kreutzer, J., Pietquin, O., Üstün, A., & Hooker, S. (2024). *Back to Basics: Revisiting REINFORCE-Style Optimization for Learning from Human Feedback in LLMs*. ACL. [doi:10.18653/v1/2024.acl-long.662](https://doi.org/10.18653/v1/2024.acl-long.662), [arXiv:2402.14740](https://arxiv.org/abs/2402.14740)
[^liu2025]: Liu, Z., Chen, C., Li, W., Qi, P., Pang, T., Du, C., Lee, W. S., & Lin, M. (2025). *Understanding R1-Zero-Like Training: A Critical Perspective*. [arXiv:2503.20783](https://arxiv.org/abs/2503.20783)
