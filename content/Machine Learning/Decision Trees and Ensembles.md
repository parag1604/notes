---
title: Decision Trees and Ensembles
tags:
  - decision-trees
  - random-forests
  - boosting
  - ensembles
date: 2026-11-14
draft: false
prev: "[[Support Vector Machines]]"
next: "[[Non-parametric Models]]"
---

> **Prerequisites:** [[Bayesian Decision Theory#Learning as risk minimization|learning as risk minimization]] (empirical risk, estimation vs. approximation error), [[Linear Models#Logistic Regression|logistic regression]] and the cross-entropy loss, the [[Random Variables#Bernoulli and binomial|binomial distribution]], [[Sample Statistics#Hoeffding's inequality|Hoeffding's inequality]], the [[Joint Distributions#Variance of a sum|variance of a sum]] of correlated variables, and [[First-Order Optimization#Gradient descent|gradient descent]]. The margin view of boosting connects to [[Support Vector Machines]].
>
> **TL;DR:**
> - A **decision tree** asks a sequence of yes/no questions about single features. It cuts the input space into boxes and predicts a constant in each box. It is grown **greedily**, one split at a time, by the largest drop in an **impurity** (Gini, entropy, or variance for regression), and its size is controlled by **pruning**.
> - A single tree is **unstable**: a small change in the data gives a different tree. Ensembles turn this into a strength.
> - A **majority vote** of many independent classifiers, each only slightly better than a coin, is almost always right. Real ensemble members are **correlated**, and averaging $M$ predictors with correlation $\rho$ leaves a variance floor $\rho\sigma^2$.
> - **Bagging** and **random forests** average deep trees grown on bootstrap samples (and random feature subsets) to lower the correlation, and so the variance. **Boosting** adds shallow trees one at a time, each fixing the mistakes of the ensemble so far: **AdaBoost** minimizes the exponential loss, and **gradient boosting** is gradient descent in function space for any differentiable loss.
>
> **Notation:** data $\mathcal{D}=\{(\mathbf{x}_i,y_i)\}_{i=1}^N$ with $\mathbf{x}_i\in\mathbb{R}^D$; $K$ classes. A tree $T$ has $|T|$ leaves with regions $\mathcal{R}_1,\dots,\mathcal{R}_{|T|}$. An ensemble has $M$ members indexed by $m$. For boosting, labels are $y_i\in\{-1,+1\}$, the weak learners are $h_m$, their weighted errors are $\operatorname{err}_m$, their **edges** over a coin are $\gamma_m=\tfrac12-\operatorname{err}_m$, and the weights of the training points are $w_i^{(m)}$. $\rho$ is a correlation, $\lambda$ the pruning penalty and $\eta$ the learning rate of gradient boosting.
>
> **Code:** [Decision-Trees](https://github.com/parag1604/Decision-Trees) and [Ensemble-Methods](https://github.com/parag1604/Ensemble-Methods): classification and regression trees from scratch, then bootstrap sampling, majority voting, bagging, random forests, AdaBoost.R2 and gradient boosting built on them, each checked against scikit-learn.

## Motivation

Think of the game of twenty questions. "Is it alive?" "Does it fly?" Each answer halves the possibilities, and a few well-chosen questions pin down the answer. A decision tree plays this game with data. To decide whether a used car is acceptable, it might ask "is the safety rating low?" and, if not, "does it seat more than two people?", and so on, until the remaining cars are nearly all of one kind.

Trees have properties that the models of the previous lectures lack. They handle numerical and categorical features side by side, need no feature scaling (only the *order* of values matters), cope with missing values, and model interactions automatically. A small tree can be read and checked by a person. Their weakness is **variance**: grow a tree on a slightly different sample and you may get a completely different set of questions.

The second half of this lecture shows how to turn many unstable trees into one strong model. There are two ideas, and both start from the same observation about voting:
- **average** many trees that are as different from each other as possible (bagging, random forests), which attacks variance;
- **add** trees one after another, each correcting the current ensemble (boosting), which attacks bias.

Forests and boosted trees remain the default first choice for tabular data, often ahead of neural networks.[^grinsztajn2022] Hastie, Tibshirani and Friedman's textbook covers everything in this lecture in more depth.[^hastie2009]

---

## Decision trees

### The model: a partition into boxes

A **binary decision tree** routes a point $\mathbf{x}$ from the root to a leaf. Each internal node holds a test on one feature, $x_j\le s$ for a feature index $j$ and a threshold $s$, and sends the point left if the answer is yes and right otherwise. Each leaf $\ell$ holds a constant prediction $c_\ell$. Since every test cuts along one coordinate axis, the leaves correspond to axis-aligned boxes $\mathcal{R}_1,\dots,\mathcal{R}_{|T|}$ that partition the input space, and the tree is a **piecewise-constant** function:

$$
f_T(\mathbf{x})=\sum_{\ell=1}^{|T|}c_\ell\,\mathbb{1}\{\mathbf{x}\in\mathcal{R}_\ell\}.
$$

For regression, $c_\ell$ is the mean target of the training points in the leaf. For classification, the leaf stores the class proportions $\hat p_{\ell k}$ of its training points and predicts the majority class (or the proportions themselves, as probabilities).

![[Machine Learning/images/decision-trees-and-ensembles-tree-partition.svg]]
*Figure 1: a depth-2 classification tree on 200 points from two noisy half-moons, drawn as a tree (left) and as the partition it induces (right). Each leaf is a rectangle and predicts the majority class of its training points. The tree classifies 92% of the training points correctly with only three questions.*

A tree is a **nearest-neighbour method with learned neighbourhoods**. Like [[Non-parametric Models|k-NN]], it predicts from the training points that land near $\mathbf{x}$. Unlike k-NN, the neighbourhoods are boxes chosen *using the labels*, so they stretch along directions where the target does not change and ignore irrelevant features entirely.

### Growing a tree greedily

How do we choose the questions? Consider a node holding a set $S$ of $N_S$ training points. A candidate split $(j,s)$ sends the $N_L$ points with $x_j\le s$ to a left child $S_L$ and the other $N_R$ points to a right child $S_R$. Only thresholds between consecutive distinct values of $x_j$ matter, so there are at most $N_S-1$ candidates per feature, and $D(N_S-1)$ in total.

We measure how mixed a node is with an **impurity** $\mathcal{I}(S)$ and choose the split with the largest **impurity decrease**

$$
\Delta(j,s)=\mathcal{I}(S)-\frac{N_L}{N_S}\,\mathcal{I}(S_L)-\frac{N_R}{N_S}\,\mathcal{I}(S_R).
\tag{1}
$$

For classification, write $\hat p_k$ for the fraction of class $k$ in the node. Three impurities are common:

$$
\begin{aligned}
\text{misclassification error:}&\quad 1-\max_k\hat p_k,\\
\text{Gini index:}&\quad \sum_{k=1}^K\hat p_k(1-\hat p_k)=1-\sum_{k=1}^K\hat p_k^2,\\
\text{entropy:}&\quad H(\hat{\mathbf{p}})=-\sum_{k=1}^K\hat p_k\log\hat p_k.
\end{aligned}
$$

All three are zero for a pure node and largest when the classes are evenly mixed (Figure 2, left). The Gini index is the probability that two points drawn at random from the node have different labels. With entropy, the decrease (1) is called the **information gain**: it is the empirical mutual information between the label and the answer to the question.

For **regression**, the impurity is the variance of the targets in the node, so (1) is the reduction in the sum of squared errors when each child predicts its own mean. The repositories use exactly this for the house-price tree.

> [!example]- Code: impurity and the best threshold on one feature
> ```python
> import numpy as np
>
> def gini(counts):
>     """Gini impurity of each row of class counts."""
>     p = counts / counts.sum(axis=-1, keepdims=True)
>     return 1 - (p ** 2).sum(axis=-1)
>
> def best_threshold(x, y, K):
>     """Best split 'x <= s' of one feature by Gini decrease (1); y holds ints 0..K-1."""
>     order = np.argsort(x, kind="stable")
>     x, Y = x[order], np.eye(K)[y[order]]          # sort once, one-hot labels
>     left = np.cumsum(Y, axis=0)[:-1]               # class counts left of every cut
>     right = Y.sum(axis=0) - left
>     N = len(x); n_left = np.arange(1, N)[:, None]
>     gain = gini(Y.sum(axis=0)) - (n_left * gini(left)[:, None]
>                                   + (N - n_left) * gini(right)[:, None])[:, 0] / N
>     gain[x[1:] == x[:-1]] = -np.inf                # cut only between distinct values
>     i = np.argmax(gain)
>     return (x[i] + x[i + 1]) / 2, gain[i]          # midpoint threshold, impurity decrease
> ```
> The cumulative sums score all $N-1$ thresholds in one pass after an $O(N\log N)$ sort, instead of recounting the classes for every threshold. This is the vectorized search of the Ensemble-Methods repository's `tree.py`.

**Why not split on the misclassification error?** Take a parent with 400 points of each class, and two candidate splits:
- split A gives children with counts $(300,100)$ and $(100,300)$;
- split B gives children with counts $(200,400)$ and $(200,0)$.

Both make 200 mistakes, so both lower the misclassification error from $0.5$ to $0.25$, a tie. Split B, though, has produced a **pure** node that needs no further work, while both children of A still need splitting. The Gini index prefers B (weighted child impurity $0.333$ vs. $0.375$), and so does entropy ($0.689$ vs. $0.811$ bits).

The reason is curvature (Figure 2, right). The parent's class proportion is the weighted average of the children's proportions. For a **strictly concave** impurity such as Gini or entropy, Jensen's inequality makes the weighted average of the children's impurities strictly smaller than the parent's whenever the children's proportions differ, so every informative split gets credit. The misclassification error is *piecewise linear*. As long as both children keep the parent's majority class, its weighted average equals the parent's value exactly, and the split gets zero gain, however much purer it makes the children. Greedy growth can then stop too early. The misclassification error remains the natural measure for **pruning**, where we care about the final error rather than about guiding the search.

![[Machine Learning/images/decision-trees-and-ensembles-impurity.svg]]
*Figure 2: left, the three impurities for a two-class node (entropy in bits, halved so that all three peak at 0.5). Right, splits A and B of the text. The children of each split are joined by a dashed chord, and the open marker on the chord at the parent's proportion $p=0.5$ is the weighted child impurity. With the misclassification error (squares) both splits land at 0.25. With the strictly concave Gini index (circles), split B, which creates a pure child, scores lower (better).*

### Why greedy, and its relatives

Greedy growth is myopic. It cannot accept a useless-looking split now for the sake of excellent splits later. The classic example is XOR: when the label is $x_1\oplus x_2$, no single split on $x_1$ or on $x_2$ reduces the impurity at all, although two levels of splits classify perfectly. Why not search for the best tree directly? Because finding the smallest tree consistent with a dataset is **NP-complete**.[^hyafil1976] Greedy top-down growth, with pruning afterwards to undo its excesses, is the practical compromise.

The algorithm described here is **CART** (classification and regression trees), which uses binary splits, the Gini index or variance, cost-complexity pruning and surrogate splits.[^breiman1984] Its close relatives are **ID3**,[^quinlan1986] which splits categorical features into one branch per value using the information gain, and its successor **C4.5**, which adds thresholds on numerical features, a normalized "gain ratio" (to stop many-valued features from winning by default), and pruning based on error estimates.

### When to stop: depth is the bias–variance knob

Growth stops at a node when it is pure, or when a **stopping rule** fires: a maximum depth, a minimum number of points per node or per leaf, or a minimum impurity decrease. These rules set the size of the tree, which is its capacity:
- a **shallow** tree has few, large boxes. It cannot follow the true boundary (**high bias**), but it barely changes from one sample to the next (**low variance**);
- a **deep** tree can isolate every training point (zero training error), so it follows the noise as well as the signal (**high variance**).

![[Machine Learning/images/decision-trees-and-ensembles-depth.svg]]
*Figure 3: trees of increasing depth on 300 noisy half-moon points (test accuracy on 5000 fresh points). A stump (depth 1) underfits. By depth 6 the tree starts carving small boxes around individual noisy points, and the fully grown tree, with 44 leaves and 100% training accuracy, has a lower test accuracy (87.1%) than the depth-3 tree (88.6%) and the depth-6 tree (89.0%).*

Averaged over 30 datasets of this kind (Figure 4, left), the test error is lowest at depth 2 (13.6%) and climbs to 17.5% at depth 15, while the training error falls to zero. This is the [[Bayesian Decision Theory#Learning as risk minimization|estimation–approximation trade-off]] in its most visible form.

---

## Tree practicalities

### Cost-complexity pruning

Stopping rules are blunt: a split that looks useless may enable good splits below it (as in XOR). The CART recipe is to **grow a large tree $T_0$ first and then prune it back**.[^breiman1984] For a subtree $T\subseteq T_0$ (obtained by collapsing some internal nodes into leaves), define the **cost-complexity**

$$
C_\lambda(T)=\hat R(T)+\lambda\,|T|,
$$

where $\hat R(T)$ is the training error of $T$ (misclassification rate, or the sum of squared errors for regression) and $\lambda\ge0$ is a price per leaf. For each $\lambda$ there is a unique smallest subtree $T_\lambda$ minimizing $C_\lambda$. At $\lambda=0$ it is $T_0$ itself, and as $\lambda$ grows it shrinks to the root.

These subtrees are **nested** and easy to compute by **weakest-link pruning**. For an internal node $t$ with branch $T_t$ (the subtree below it), collapsing the branch into a single leaf increases the training error by $\hat R(t)-\hat R(T_t)$ and removes $|T_t|-1$ leaves. The ratio

$$
\lambda(t)=\frac{\hat R(t)-\hat R(T_t)}{|T_t|-1}
$$

is the error added per leaf saved, and the branch is worth keeping only while $\lambda<\lambda(t)$. So: collapse the node with the smallest $\lambda(t)$ (the weakest link), recompute $\lambda(\cdot)$ for its ancestors, and repeat until only the root is left. This gives a finite sequence $T_0\supset T_1\supset\dots\supset\{\text{root}\}$ with breakpoints $\lambda_1<\lambda_2<\dots$, and $T_\lambda=T_k$ for $\lambda\in[\lambda_k,\lambda_{k+1})$. Finally, choose $\lambda$ by **cross-validation** (Figure 4, right): on each fold, grow and prune a tree on the training part, and record its validation error at every $\lambda$.

![[Machine Learning/images/decision-trees-and-ensembles-pruning.svg]]
*Figure 4: left, training and test error against maximum depth, averaged over 30 draws of 300 noisy half-moon points. Right, the cost-complexity path for one such draw: the fully grown tree (51 leaves, 15.1% test error) is pruned through 24 nested subtrees. Five-fold cross-validation picks $\lambda\approx0.008$, a tree with 8 leaves and 14.3% test error. Note that cross-validation is itself noisy: a few larger values of $\lambda$ would have done slightly better on the test set.*

> [!example]- Code: cost-complexity pruning with cross-validation
> ```python
> import numpy as np
> from sklearn.tree import DecisionTreeClassifier
> from sklearn.model_selection import cross_val_score
>
> path = DecisionTreeClassifier(random_state=0).cost_complexity_pruning_path(X, y)
> lams = path.ccp_alphas[:-1]                  # the breakpoints lambda_k (the last one is the root alone)
> cv_err = [1 - cross_val_score(DecisionTreeClassifier(random_state=0, ccp_alpha=lam),
>                               X, y, cv=5).mean() for lam in lams]
> lam_best = lams[np.argmin(cv_err)]
> tree = DecisionTreeClassifier(random_state=0, ccp_alpha=lam_best).fit(X, y)
> ```
> scikit-learn calls $\lambda$ `ccp_alpha` and measures $\hat R$ by the leaves' **impurity** weighted by their share of the points, rather than by the error rate; the weakest-link algorithm is otherwise the same.

### Missing values: surrogate splits

A tree only ever looks at one feature per node, which makes missing values easy to handle. CART's solution is the **surrogate split**.[^breiman1984] After choosing the best split at a node, it also finds, for each other feature, the threshold whose left/right partition agrees most often with the chosen one (among the points where both features are observed). At prediction time, if the chosen feature is missing, the point is routed by the best surrogate whose feature is present, and by the majority direction if none is. Surrogates work well when features are correlated, for instance a missing "number of rooms" is well predicted by the floor area. Other systems send the point down both branches with fractional weights (C4.5), or learn a default direction for missing values at every split. When values are missing *for a reason*, "is missing" can be an informative feature in its own right.

### Categorical features

A categorical feature with $V$ unordered levels can be split into two groups in $2^{V-1}-1$ ways, too many to try when $L$ is large. For **two classes**, there is a shortcut: sort the levels by the fraction of class 1 within each level, and only consider the $V-1$ splits that cut this sorted list. One of them is optimal for the Gini index and for entropy (any concave impurity), and the same holds for regression with squared error when the levels are sorted by their mean target.[^breiman1984]<sup>,</sup>[^fisher1958] For more than two classes no such ordering exists in general, and approximations are used.

> [!example]- Code: the sorting trick for a categorical split
> ```python
> import numpy as np
>
> def gini01(y):                                     # Gini index of a 0/1 label vector
>     p = y.mean() if len(y) else 0.0
>     return 2 * p * (1 - p)
>
> def best_category_split(c, y):
>     """c: category codes, y: labels in {0, 1}. Returns the set of levels sent left."""
>     levels = np.unique(c)
>     rate = np.array([y[c == v].mean() for v in levels])
>     ordered = levels[np.argsort(rate)]             # levels sorted by P(y = 1 | level)
>     best, best_cost = None, np.inf
>     for j in range(1, len(ordered)):               # V - 1 candidates instead of 2^(V-1) - 1
>         left = np.isin(c, ordered[:j])
>         cost = left.sum() * gini01(y[left]) + (~left).sum() * gini01(y[~left])
>         if cost < best_cost:
>             best, best_cost = set(ordered[:j].tolist()), cost
>     return best
> ```
> Many levels also mean many ways to split by chance, so a high-cardinality categorical feature can look predictive on the training data when it is not. The next section shows the same bias in importance scores.

### Feature importance

Which features does a tree (or a forest) rely on? Two scores are standard.
- **Mean decrease in impurity (MDI).** Add up the impurity decreases (1), weighted by the fraction of points reaching the node, of all splits on feature $j$, and average over the trees of the ensemble. It is free, since it is a by-product of training.
- **Permutation importance.**[^breiman2001] Randomly shuffle column $j$ of a **held-out** set, breaking its link to the target, and measure how much the loss increases. It works for any model.

MDI has a well-known bias.[^strobl2007] It is computed on the training data, and a feature with many distinct values offers many thresholds, so deep in the tree it can almost always find one that lowers the training impurity by chance. Figure 5 shows this on the house-price data: a column of pure noise with a distinct value for every house is ranked **third** by MDI, above air conditioning and parking, while a binary noise column is ranked near the bottom. Permutation importance on test data ranks the continuous noise column last, with an importance of $0.000\pm0.003$.

![[Machine Learning/images/decision-trees-and-ensembles-importance.svg]]
*Figure 5: importances from a random forest (300 trees) on house.csv with two added pure-noise features (orange), averaged over 10 random 80/20 splits; error bars are standard errors over the splits. Left, impurity importance ranks the continuous noise feature third. Right, permutation importance on the test sets ranks it last. The two real top features, area and bathrooms, agree.*

Permutation importance has its own caveats. When two features are strongly correlated, shuffling one leaves the other to carry the information, so both look unimportant. Shuffling can also create unrealistic inputs (a 20 m² house with 6 bedrooms).

**SHAP values** go one step further and explain individual predictions. They split $f(\mathbf{x})-\mathbb{E}[f(\mathbf{x})]$ among the features using the Shapley value from cooperative game theory, the only attribution with a few natural fairness properties.[^lundberg2017] Shapley values are exponentially expensive in general, but for trees they can be computed exactly in polynomial time (**TreeSHAP**), and averaging their magnitudes over a dataset gives a global importance that avoids the MDI bias.[^lundberg2020]

---

## From weak to strong: majority voting

### A crowd of independent voters

Here is the idea that powers every ensemble. Suppose we have $M$ classifiers (take $M$ odd, so there are no ties). Each is correct with probability $\tfrac12+\gamma$ for some small **edge** $\gamma>0$, barely better than a coin, and, crucially, they make their mistakes **independently**. How often is the majority vote wrong?

Let $B_M$ be the number of voters that are wrong on a given point. It is a sum of $M$ independent Bernoulli$(\tfrac12-\gamma)$ variables, so $B_M\sim\operatorname{Binomial}(M,\tfrac12-\gamma)$ ([[Random Variables#Bernoulli and binomial|Random Variables]]). The majority is wrong exactly when at least half of the voters are wrong, so

$$
\mathbb{P}(\text{majority wrong})=\mathbb{P}\Big(B_M\ge\tfrac{M+1}{2}\Big)=\sum_{r=(M+1)/2}^{M}\binom{M}{r}\Big(\tfrac12-\gamma\Big)^r\Big(\tfrac12+\gamma\Big)^{M-r}.
$$

As $M\to\infty$, the law of large numbers sends the fraction of wrong voters $B_M/M$ to $\tfrac12-\gamma<\tfrac12$, so this probability goes to 0. This is **Condorcet's jury theorem** (1785): a majority of independent, better-than-random jurors is almost surely right when the jury is large.[^grofman1983] Hoeffding's inequality ([[Sample Statistics#Hoeffding's inequality|Sample Statistics]]) says how fast. The majority is wrong only if $B_M/M$ exceeds its mean $\tfrac12-\gamma$ by at least $\gamma$, so

$$
\mathbb{P}(\text{majority wrong})=\mathbb{P}\Big(\frac{B_M}{M}-\Big(\tfrac12-\gamma\Big)\ge\gamma\Big)\le e^{-2M\gamma^2}.
\tag{2}
$$

The error falls **exponentially** in the number of voters. To make the vote right with probability 99%, $M\ge\ln(100)/(2\gamma^2)$ voters suffice: 231 voters when each is 60% accurate ($\gamma=0.1$), but about 23 000 when each is 51% accurate. The bound is conservative: the exact binomial tail reaches 99% with 133 and about 13 500 voters. If $\gamma<0$, the same argument shows that the vote becomes *worse* with $M$: a crowd amplifies whatever its members tend to do.

![[Machine Learning/images/decision-trees-and-ensembles-vote.svg]]
*Figure 6: left, the exact probability that a majority of $M$ independent voters is right (solid) and Hoeffding's lower bound $1-e^{-2M\gamma^2}$ from (2) (dotted; for the 51% voters it is still below the plotted range). With 201 voters that are 51%, 55% and 60% accurate, the vote is 61.2%, 92.3% and 99.8% accurate. Right, voters that are each 60% accurate but correlated with pairwise correlation $\rho$: the accuracy saturates at $1-0.4\rho$ (dotted) instead of approaching 1.*

> [!example]- Code: the probability that a majority vote is right
> ```python
> import numpy as np
> from scipy.stats import binom
>
> def majority_correct(M, q):
>     """P(more than half of M independent voters are right), each right w.p. q; M odd."""
>     return binom.sf(M // 2, M, q)                  # P(#correct > M/2)
>
> for q in (0.51, 0.55, 0.60):
>     gamma = q - 0.5
>     print(q, majority_correct(201, q), 1 - np.exp(-2 * 201 * gamma ** 2))
> # 0.51 0.612 0.039 | 0.55 0.923 0.634 | 0.60 0.998 0.982   (exact vote, Hoeffding bound)
> ```

### The catch: correlated voters

Independence is the whole trick, and it is exactly what an ensemble trained on one dataset lacks: models fit to the same data tend to make the **same** mistakes. A simple model shows how much this costs. With probability $\rho$, all $M$ voters copy one shared vote (correct with probability $q$); otherwise they vote independently, each correct with probability $q$. Two voters are then both correct with probability $\rho q+(1-\rho)q^2$, so the covariance of their correctness indicators is $\rho q(1-q)$ against a variance of $q(1-q)$: their correlation is exactly $\rho$. The accuracy of the vote is

$$
\rho\,q+(1-\rho)\,\mathbb{P}(\text{independent majority correct})\ \xrightarrow{\ M\to\infty\ }\ \rho\,q+(1-\rho).
$$

With $q=0.6$, a correlation of only $0.3$ caps the vote at 88% however many voters we add (Figure 6, right). There are two ways out, and they are the two families of ensembles:
- make the members **less correlated** while keeping each reasonably accurate: bagging and random forests;
- build the members **sequentially**, so that each one is trained to be right where the others are wrong: boosting.

---

## Averaging: bagging and random forests

### Bias and variance of a regression predictor

For regression, the same story is told by the **bias–variance decomposition**.[^geman1992] Let $y=f(\mathbf{x})+\epsilon$ with $\mathbb{E}[\epsilon]=0$ and $\operatorname{Var}(\epsilon)=\sigma_\epsilon^2$, and let $\hat f_{\mathcal{D}}$ be a predictor trained on a random dataset $\mathcal{D}$. At a fixed test point $\mathbf{x}$, with $\bar f(\mathbf{x})=\mathbb{E}_{\mathcal{D}}[\hat f_{\mathcal{D}}(\mathbf{x})]$,

$$
\mathbb{E}_{\mathcal{D},\epsilon}\Big[\big(y-\hat f_{\mathcal{D}}(\mathbf{x})\big)^2\Big]=\underbrace{\sigma_\epsilon^2}_{\text{noise}}+\underbrace{\big(f(\mathbf{x})-\bar f(\mathbf{x})\big)^2}_{\text{bias}^2}+\underbrace{\operatorname{Var}_{\mathcal{D}}\big(\hat f_{\mathcal{D}}(\mathbf{x})\big)}_{\text{variance}}.
$$

> [!proof]- Proof of the decomposition
> Write $y-\hat f_{\mathcal{D}}=\epsilon+\big(f-\bar f\big)+\big(\bar f-\hat f_{\mathcal{D}}\big)$, all at the fixed $\mathbf{x}$. The noise $\epsilon$ of the test point is independent of $\mathcal{D}$ and has mean zero, and $\bar f-\hat f_{\mathcal{D}}$ has mean zero over $\mathcal{D}$, while $f-\bar f$ is a constant. Squaring and taking expectations, all three cross terms vanish, leaving $\sigma_\epsilon^2+(f-\bar f)^2+\mathbb{E}_{\mathcal{D}}\big[(\hat f_{\mathcal{D}}-\bar f)^2\big]$.

A deep tree has low bias and high variance. Averaging $M$ predictors that each have the same distribution leaves the bias unchanged (the average has the same mean $\bar f$), so all the gain must come from the variance term.

### The variance of an average

Let $\hat f_1,\dots,\hat f_M$ be identically distributed predictors at a point $\mathbf{x}$, each with variance $\sigma^2$, and with pairwise correlation $\rho$. Expanding the [[Joint Distributions#Variance of a sum|variance of a sum]] into $M$ variances and $M(M-1)$ covariances $\rho\sigma^2$,

$$
\operatorname{Var}\Big(\frac1M\sum_{m=1}^M\hat f_m\Big)=\frac{1}{M^2}\Big(M\sigma^2+M(M-1)\rho\sigma^2\Big)=\rho\sigma^2+\frac{1-\rho}{M}\sigma^2.
\tag{3}
$$

The second term vanishes as $M$ grows, but the first does not: **correlation sets a floor** on the variance of any average (Figure 7). Independent predictors ($\rho=0$) average their variance away completely, which is the regression version of Condorcet's theorem. Making the members less correlated lowers the floor, even if it makes each member a little worse.

![[Machine Learning/images/decision-trees-and-ensembles-variance.svg]]
*Figure 7: left, equation (3) for several correlations; the dotted lines are the floors $\rho\sigma^2$. Right, measured on the Friedman #1 regression problem: for each of 200 training sets of 300 points, 50 fully grown trees were fit and their predictions recorded at fixed test points. Bagged trees have variance $\sigma^2=9.7$ and correlation $\rho=0.11$. Random-forest trees, which see only 3 of the 10 features per split, are individually more variable ($\sigma^2=14.0$) but much less correlated ($\rho=0.04$), so the forest of 50 ends with the lower variance (0.82 vs. 1.23 for bagging). The dashed curves are (3) with the measured $\rho$ and $\sigma^2$.*

### Bagging

We have only one dataset, so where do the different training sets come from? **Bagging** (bootstrap aggregating) simulates them with the **bootstrap**:[^efron1979]<sup>,</sup>[^breiman1996] draw $N$ points *with replacement* from the $N$ training points, fit a tree to this bootstrap sample, repeat $M$ times, and average the predictions (regression) or take a majority vote (classification).

How different are the bootstrap samples? A given point is missed by one draw with probability $1-1/N$, so it is missed by all $N$ draws with probability

$$
\Big(1-\frac1N\Big)^N=\exp\Big(N\ln\Big(1-\frac1N\Big)\Big)\ \xrightarrow{\ N\to\infty\ }\ e^{-1}\approx0.368,
$$

since $N\ln(1-1/N)=-1-\tfrac{1}{2N}-\dots\to-1$. Each bootstrap sample therefore contains only about $1-1/e\approx63.2\%$ of the distinct training points (the Ensemble-Methods repository draws a million points and finds 63.20%), with the rest of its slots filled by repeats.

The points left out give a free validation set. Each point is **out of bag** (OOB) for about 36.8% of the trees, so we can predict it using only those trees and compare with its label. The resulting **OOB error** behaves like a cross-validation estimate, at no extra training cost.

> [!example]- Code: bagging with out-of-bag predictions
> ```python
> import numpy as np
> from sklearn.tree import DecisionTreeRegressor
>
> def bagging_oob(X, y, M=100, seed=0):
>     """Bagged regression trees; returns the trees and the out-of-bag MSE."""
>     rng = np.random.default_rng(seed)
>     N = len(X); trees = []
>     oob_sum, oob_count = np.zeros(N), np.zeros(N)
>     for _ in range(M):
>         idx = rng.integers(N, size=N)                    # N draws with replacement
>         oob = np.setdiff1d(np.arange(N), idx)            # the ~36.8% this tree never saw
>         tree = DecisionTreeRegressor().fit(X[idx], y[idx])
>         oob_sum[oob] += tree.predict(X[oob]); oob_count[oob] += 1
>         trees.append(tree)
>     seen = oob_count > 0
>     oob_mse = np.mean((oob_sum[seen] / oob_count[seen] - y[seen]) ** 2)
>     return trees, oob_mse
> ```

Bagging helps **unstable, low-bias** learners such as deep trees, whose predictions change a lot between bootstrap samples. It does little for stable learners such as linear regression or k-NN with a large $k$, whose bootstrap versions are nearly identical ($\rho\approx1$).[^breiman1996] And because bootstrap samples overlap by about 63%, bagged trees remain substantially correlated: they all tend to start with the same strong features.

### Random forests

A **random forest** decorrelates the trees further.[^breiman2001] It is bagging plus one change: **at every split, only a random subset of $D'$ of the $D$ features is considered.** Common defaults are $D'\approx\sqrt D$ for classification and $D'\approx D/3$ for regression, and $D'=D$ gives back bagging. A dominant feature can no longer be chosen at the top of every tree, so the trees explore different structure and their errors become less correlated. Each tree gets slightly worse ($\sigma^2$ and the bias rise a little), but (3) rewards the lower $\rho$ more (Figure 7). Breiman made this precise with a bound on the forest's error in terms of the **strength** of the individual trees and the **correlation** between them.[^breiman2001]

![[Machine Learning/images/decision-trees-and-ensembles-bagging.svg]]
*Figure 8: decision regions on the half-moon data of Figure 3. One fully grown tree has a jagged boundary with boxes around individual noisy points (87.1% test accuracy). Averaging 200 bootstrap trees smooths the boundary (89.5%), and a random forest (one random feature per split, here $D=2$) does about the same (89.7%). The OOB accuracies, 86.3% and 87.0%, are close to the test accuracies without using any held-out data.*

Two practical facts about forests:
- **More trees never hurt** on average. By the law of large numbers the forest's prediction converges as $M\to\infty$, and (3) only decreases with $M$. So $M$ is not a regularization knob: make it large enough that the error has flattened. The trees themselves are usually grown deep (unpruned), since their variance is what the averaging removes.
- Forests need little tuning. $D'$ and the minimum leaf size are the main knobs, and the OOB error can tune them.

![[Machine Learning/images/decision-trees-and-ensembles-house-curves.svg]]
*Figure 9: test RMSE on house.csv (prices standardized, so 1.0 means "as good as predicting the mean") against the number of trees, averaged over 10 random 80/20 splits. One deep tree: 0.837. Bagging reaches 0.604 with 300 trees and the random forest 0.575. Both curves flatten and never turn up. Gradient boosting (next section) reaches its best, 0.592, at 54 trees and then slowly gets *worse* (0.616 at 300), because boosting can overfit as trees are added.*

### Stacking

Bagging and forests weight all members equally. **Stacking** learns the combination instead.[^wolpert1992]<sup>,</sup>[^breiman1996stack] Several different base models (say a forest, a boosted ensemble and a logistic regression) produce predictions, and a simple **meta-model** is trained to combine them. The meta-model must be trained on **out-of-fold** predictions (each base model predicts the fold it was not trained on); otherwise it learns to trust whichever base model overfits the training data most. Breiman found that constraining the combination weights to be non-negative works well.[^breiman1996stack]

---

## Boosting

### Weak learners, strong learner

Bagging reduces variance but cannot remove bias: an average of stumps is still a smooth function of a few thresholds. **Boosting** builds an ensemble **sequentially**, and each new member is trained on a version of the data that **emphasizes the points the current ensemble gets wrong**. The members are deliberately simple, typically stumps or shallow trees, whose bias the ensemble removes.

The question behind boosting was theoretical: if a learner can always do slightly better than chance (a **weak learner**), can it be "boosted" into one that is arbitrarily accurate? Schapire showed that it can.[^schapire1990] AdaBoost, by Freund and Schapire, turned the answer into a practical algorithm.[^freund1997]

### AdaBoost

> [!example] Algorithm: AdaBoost (discrete, two classes)
> Labels $y_i\in\{-1,+1\}$. Start with uniform weights $w_i^{(1)}=1/N$. For $m=1,\dots,M$:
> 1. Fit a weak learner $h_m:\mathbb{R}^D\to\{-1,+1\}$ to the data weighted by $w^{(m)}$, and compute its weighted error $\operatorname{err}_m=\sum_i w_i^{(m)}\,\mathbb{1}\{h_m(\mathbf{x}_i)\ne y_i\}$.
> 2. Give it the vote $\alpha_m=\tfrac12\ln\dfrac{1-\operatorname{err}_m}{\operatorname{err}_m}$, which is positive when $\operatorname{err}_m<\tfrac12$.
> 3. Reweight: $w_i^{(m+1)}=w_i^{(m)}\exp\big(-\alpha_m\,y_i\,h_m(\mathbf{x}_i)\big)/Z_m$, where $Z_m$ makes the weights sum to 1.
>
> Output $\hat y(\mathbf{x})=\operatorname{sign}\big(F_M(\mathbf{x})\big)$ with $F_M(\mathbf{x})=\sum_{m=1}^M\alpha_m h_m(\mathbf{x})$.

Step 3 multiplies the weight of every misclassified point by $e^{\alpha_m}=\sqrt{(1-\operatorname{err}_m)/\operatorname{err}_m}$ and that of every correct point by $e^{-\alpha_m}$. After the update, the misclassified points carry exactly half of the total weight, so $h_m$ itself has weighted error exactly $\tfrac12$ under the new weights: the next learner is *forced* to find something new. Figure 10 shows the weights in action. Some texts use $\alpha_m=\ln\frac{1-\operatorname{err}_m}{\operatorname{err}_m}$, twice our value; this scales $F_M$ by 2 and leaves $\hat y$ unchanged.

![[Machine Learning/images/decision-trees-and-ensembles-adaboost-rounds.svg]]
*Figure 10: AdaBoost with stumps on 80 half-moon points. Marker area is proportional to a point's weight after the round, the dashed green line is that round's stump, and the shading is the current ensemble $\operatorname{sign}(F_m)$. After round 1 (weighted error 0.18, $\alpha_1=0.78$) the misclassified points are enlarged, and round 2's stump is chosen to fix them. After 30 rounds the ensemble misclassifies one of the 80 training points (1%), and the weight sits on the hard points near the boundary.*

> [!example]- Code: discrete AdaBoost with stumps
> ```python
> import numpy as np
> from sklearn.tree import DecisionTreeClassifier
>
> def adaboost(X, y, M=100):
>     """y in {-1, +1}. Returns the stumps h_m and their votes alpha_m."""
>     w = np.full(len(y), 1 / len(y))
>     stumps, alphas = [], []
>     for m in range(M):
>         h = DecisionTreeClassifier(max_depth=1).fit(X, y, sample_weight=w)
>         pred = h.predict(X)
>         err = np.clip(w[pred != y].sum(), 1e-12, 1 - 1e-12)   # weighted error (w sums to 1)
>         alpha = 0.5 * np.log((1 - err) / err)
>         w = w * np.exp(-alpha * y * pred)                     # up-weight the mistakes
>         w /= w.sum()                                          # divide by Z_m
>         stumps.append(h); alphas.append(alpha)
>     return stumps, np.array(alphas)
>
> def adaboost_predict(stumps, alphas, X):
>     return np.sign(sum(a * h.predict(X) for a, h in zip(alphas, stumps)))
> ```
> scikit-learn's `AdaBoostClassifier(algorithm="SAMME")` with stumps gives the same predictions; its estimator weights are $2\alpha_m$, the other convention above.

### AdaBoost minimizes the exponential loss

Why these particular weights and votes? Friedman, Hastie and Tibshirani showed that AdaBoost is **forward stagewise additive modelling** with the **exponential loss** $L(y,F)=e^{-yF}$.[^friedman2000] Suppose we have $F_{m-1}$ and want to add one more term $\alpha h$, choosing $\alpha$ and $h$ greedily to minimize

$$
\begin{aligned}
\sum_{i=1}^N\exp\Big(-y_i\big(F_{m-1}(\mathbf{x}_i)+\alpha h(\mathbf{x}_i)\big)\Big)&\propto\sum_{i=1}^Nw_i^{(m)}\,e^{-\alpha y_ih(\mathbf{x}_i)},\\
\text{with}\quad w_i^{(m)}&\propto e^{-y_iF_{m-1}(\mathbf{x}_i)}.
\end{aligned}
$$

The weights are exactly AdaBoost's: unrolling step 3 gives $w_i^{(m)}\propto e^{-y_iF_{m-1}(\mathbf{x}_i)}$, large for points with a negative margin $y_iF_{m-1}(\mathbf{x}_i)$. With the weights normalized, $y_ih(\mathbf{x}_i)=+1$ on correct points and $-1$ on mistakes, so the objective is

$$
e^{-\alpha}\big(1-\operatorname{err}(h)\big)+e^{\alpha}\operatorname{err}(h)=e^{-\alpha}+\big(e^{\alpha}-e^{-\alpha}\big)\operatorname{err}(h).
$$

- For any fixed $\alpha>0$, it is minimized by the $h$ with the smallest **weighted error**: step 1.
- Setting the derivative in $\alpha$ to zero, $-e^{-\alpha}(1-\operatorname{err})+e^{\alpha}\operatorname{err}=0$, gives $e^{2\alpha}=(1-\operatorname{err})/\operatorname{err}$, which is step 2.
- The new weights $e^{-y_iF_m(\mathbf{x}_i)}=e^{-y_iF_{m-1}(\mathbf{x}_i)}e^{-\alpha_my_ih_m(\mathbf{x}_i)}$ are step 3.

This view also says what AdaBoost estimates. Minimizing $\mathbb{E}\big[e^{-yF(\mathbf{x})}\mid\mathbf{x}\big]=\mathbb{P}(y{=}1\mid\mathbf{x})e^{-F}+\mathbb{P}(y{=}{-1}\mid\mathbf{x})e^{F}$ over $F(\mathbf{x})$ gives

$$
F^*(\mathbf{x})=\frac12\ln\frac{\mathbb{P}(y=1\mid\mathbf{x})}{\mathbb{P}(y=-1\mid\mathbf{x})},
$$

half the log-odds, the same target as [[Linear Models#Logistic Regression|logistic regression]] (up to the factor $\tfrac12$). So $\mathbb{P}(y=1\mid\mathbf{x})\approx1/(1+e^{-2F_M(\mathbf{x})})$. The difference between the two losses is in the tails: the exponential loss grows exponentially for badly misclassified points, while the logistic loss grows linearly. A mislabelled point therefore gets an enormous weight in AdaBoost, which makes it sensitive to **label noise**. Boosting the logistic loss instead (LogitBoost, or gradient boosting below) is more robust.[^friedman2000]

### The training error falls exponentially

> [!note] Theorem (training error of AdaBoost)
> With $\gamma_m=\tfrac12-\operatorname{err}_m$, the training error of $\hat y$ satisfies
>
> $$
> \begin{aligned}
> \frac1N\sum_{i=1}^N\mathbb{1}\{\hat y(\mathbf{x}_i)\ne y_i\}&\le\prod_{m=1}^M2\sqrt{\operatorname{err}_m(1-\operatorname{err}_m)}\\
> &=\prod_{m=1}^M\sqrt{1-4\gamma_m^2}\ \le\ \exp\Big(-2\sum_{m=1}^M\gamma_m^2\Big).
> \end{aligned}
> $$

If every weak learner has an edge of at least $\gamma>0$, the training error is at most $e^{-2M\gamma^2}$: **exactly the bound (2) for a majority of independent voters**. Boosting earns this rate *without* assuming independence. The reweighting forces each new learner to be informative on the points where the ensemble is weak, which is what independence gave us for free.[^freund1997]

> [!proof]- Proof
> 1. A point is misclassified only if $y_iF_M(\mathbf{x}_i)\le0$, and then $e^{-y_iF_M(\mathbf{x}_i)}\ge1$. Hence $\mathbb{1}\{\hat y(\mathbf{x}_i)\ne y_i\}\le e^{-y_iF_M(\mathbf{x}_i)}$.
> 2. Unrolling step 3 from $w_i^{(1)}=1/N$ gives $w_i^{(M+1)}=\dfrac{e^{-y_iF_M(\mathbf{x}_i)}}{N\prod_{m=1}^MZ_m}$. The final weights sum to 1, so $\dfrac1N\sum_ie^{-y_iF_M(\mathbf{x}_i)}=\prod_{m=1}^MZ_m$.
> 3. The normalizer is $Z_m=\sum_iw_i^{(m)}e^{-\alpha_my_ih_m(\mathbf{x}_i)}=(1-\operatorname{err}_m)e^{-\alpha_m}+\operatorname{err}_me^{\alpha_m}$. With the $\alpha_m$ of step 2, $e^{\alpha_m}=\sqrt{(1-\operatorname{err}_m)/\operatorname{err}_m}$, both terms equal $\sqrt{\operatorname{err}_m(1-\operatorname{err}_m)}$, so $Z_m=2\sqrt{\operatorname{err}_m(1-\operatorname{err}_m)}$. (The choice of $\alpha_m$ minimizes $Z_m$: AdaBoost greedily minimizes this bound.)
> 4. Substituting $\operatorname{err}_m=\tfrac12-\gamma_m$ gives $Z_m=\sqrt{1-4\gamma_m^2}$, and $1-x\le e^{-x}$ gives $\sqrt{1-4\gamma_m^2}\le e^{-2\gamma_m^2}$.
>
> Averaging step 1 over $i$ and using step 2 bounds the training error by $\prod_mZ_m$; steps 3 and 4 finish the proof.

### Why the test error keeps falling: margins

Figure 11 (left) shows a famous puzzle. The training error reaches zero after 298 rounds, yet the test error keeps falling, from 11.4% at that point to 10.1% after 1000 rounds, although each round makes the model more complex. A naive reading of the [[Bayesian Decision Theory#Learning as risk minimization|estimation–approximation trade-off]] predicts overfitting instead.

The explanation proposed by Schapire, Freund, Bartlett and Lee is the **margin**.[^schapire1998] The normalized margin of a training point,

$$
\operatorname{margin}(\mathbf{x}_i,y_i)=\frac{y_iF_M(\mathbf{x}_i)}{\sum_{m}\alpha_m}\in[-1,1],
$$

is the weighted fraction of votes for the correct class minus the fraction for the wrong one: it measures how *confidently* the point is classified. They proved that, with probability at least $1-\delta$, for every $\theta>0$,

$$
\begin{aligned}
\mathbb{P}_{\text{test}}\big(yF_M(\mathbf{x})\le0\big)\le{}&\widehat{\mathbb{P}}_{\text{train}}\big(\operatorname{margin}\le\theta\big)\\
&+O\bigg(\sqrt{\frac{d\log^2(N/d)}{N\theta^2}+\frac{\log(1/\delta)}{N}}\bigg),
\end{aligned}
$$

where $d$ measures the complexity (VC dimension) of the weak learners. The bound does not depend on the number of rounds $M$. After the training error is zero, AdaBoost keeps **pushing up the smallest margins** (Figure 11, right), which lowers the first term for every $\theta$.

![[Machine Learning/images/decision-trees-and-ensembles-adaboost-margins.svg]]
*Figure 11: AdaBoost with depth-2 trees on 1000 training points of the 10-dimensional Gaussian problem of Hastie et al., Section 10.1 (test error on 11 000 points). Left, the training error reaches 0 at round 298, while the test error keeps falling (30.9% at round 10, 14.7% at 100, 11.4% at 298, 10.1% at 1000). The bound of the theorem is loose but decays exponentially. Right, the cumulative distribution of training margins. Between rounds 100 and 1000 the fraction of points with margin at most 0.02 drops from 10.7% to 0.3%, and the smallest margin rises from $-0.03$ to $+0.02$. AdaBoost buys this by lowering the large margins: the median margin falls from 0.09 to 0.06.*

This connects boosting to [[Support Vector Machines]], which maximize the smallest margin directly. The normalization $\sum_m\alpha_m$ is the $\ell_1$ norm of the vote vector, and boosting with small steps approximately maximizes an **$\ell_1$ margin** over the space of weak-learner outputs, while the SVM maximizes an $\ell_2$ margin in its kernel feature space.[^rosset2004] The margin explanation is not the whole story, though: Breiman built algorithms that achieve larger minimum margins than AdaBoost and yet have higher test error.[^breiman1999]

### Gradient boosting

AdaBoost's derivation suggests a general recipe: pick a differentiable loss $L(y,F)$ and add trees greedily to minimize the empirical risk $\sum_iL\big(y_i,F(\mathbf{x}_i)\big)$. **Gradient boosting** does this by **gradient descent in function space**.[^friedman2001] Think of the $N$ values $F(\mathbf{x}_1),\dots,F(\mathbf{x}_N)$ as parameters. The steepest-descent direction ([[First-Order Optimization#Gradient descent|First-Order Optimization]]) is the negative gradient

$$
g_{im}=-\frac{\partial L\big(y_i,F(\mathbf{x}_i)\big)}{\partial F(\mathbf{x}_i)}\bigg|_{F=F_{m-1}}.
$$

This vector is only defined at the training points. To get a function that also applies to new points, fit a regression tree to the pairs $(\mathbf{x}_i,g_{im})$: the tree is the member of the model class closest to the gradient.

> [!example] Algorithm: gradient tree boosting
> Start from the best constant, $F_0=\arg\min_c\sum_iL(y_i,c)$. Then, for $m=1,\dots,M$:
> 1. Compute the negative gradients ("pseudo-residuals") $g_{im}$ at $F_{m-1}$.
> 2. Fit a regression tree to the pairs $(\mathbf{x}_i,g_{im})$, giving leaf regions $\mathcal{R}_{m1},\dots,\mathcal{R}_{mJ}$.
> 3. In each leaf, choose the value $c_{mj}=\arg\min_c\sum_{\mathbf{x}_i\in\mathcal{R}_{mj}}L\big(y_i,F_{m-1}(\mathbf{x}_i)+c\big)$, a line search per leaf.
> 4. Update $F_m(\mathbf{x})=F_{m-1}(\mathbf{x})+\eta\sum_jc_{mj}\,\mathbb{1}\{\mathbf{x}\in\mathcal{R}_{mj}\}$.

**Squared loss: fitting residuals.** With $L=\tfrac12(y-F)^2$, the negative gradient is the **residual** $y_i-F_{m-1}(\mathbf{x}_i)$, and the best leaf value is the mean residual in the leaf, which the regression tree already predicts. So gradient boosting for regression is "fit a tree to what the current model still gets wrong, add a fraction of it, repeat" (Figure 12, left). This is what the Ensemble-Methods repository implements.

> [!example]- Code: gradient boosting for the squared loss
> ```python
> import numpy as np
> from sklearn.tree import DecisionTreeRegressor
>
> def boost_squared(X, y, M=100, eta=0.1, depth=3):
>     F0 = y.mean()                                  # best constant
>     F = np.full(len(y), F0); trees = []
>     for m in range(M):
>         residual = y - F                           # negative gradient of (y - F)^2 / 2
>         tree = DecisionTreeRegressor(max_depth=depth).fit(X, residual)
>         F += eta * tree.predict(X)                 # a small step along the fitted gradient
>         trees.append(tree)
>     return F0, trees
>
> def boost_predict(F0, trees, X, eta=0.1):
>     return F0 + eta * sum(tree.predict(X) for tree in trees)
> ```
> On the training points it reproduces scikit-learn's `GradientBoostingRegressor` (same depth and learning rate) to floating-point precision, provided ties between equally good splits are broken the same way. Such ties do occur, for example when two features both isolate the same single point, and they can make predictions on new points differ slightly.

**Log-loss: boosting for classification.** With labels $y_i\in\{0,1\}$, let $F$ be the log-odds and $p=1/(1+e^{-F})$ the predicted probability of class 1. The [[Linear Models#Maximum likelihood = binary cross-entropy|binary cross-entropy]] $L=-y\log p-(1-y)\log(1-p)$ has negative gradient $y_i-p_i$, the same "label minus predicted probability" residual as logistic regression. The leaf line search has no closed form, so one **Newton step** is used instead: $c_{mj}=\sum_{i\in\mathcal{R}_{mj}}(y_i-p_i)\big/\sum_{i\in\mathcal{R}_{mj}}p_i(1-p_i)$, and $F_0$ is the log-odds of the class-1 fraction.[^friedman2001] Other losses plug in the same way: the absolute loss gives the signs of the residuals and median leaf values (robust to outliers), and the exponential loss gives back an AdaBoost-like algorithm.

> [!example]- Code: gradient boosting for the log-loss, with Newton leaf values
> ```python
> import numpy as np
> from sklearn.tree import DecisionTreeRegressor
>
> def boost_logloss(X, y, M=100, eta=0.1, depth=3):
>     """y in {0, 1}; F is the log-odds. Returns F0 and the trees (with Newton leaf values)."""
>     F0 = np.log(y.mean() / (1 - y.mean()))
>     F = np.full(len(y), F0); trees = []
>     for m in range(M):
>         p = 1 / (1 + np.exp(-F))
>         tree = DecisionTreeRegressor(max_depth=depth).fit(X, y - p)   # pseudo-residuals
>         leaf = tree.apply(X)
>         for j in np.unique(leaf):                                     # one Newton step per leaf
>             s = leaf == j
>             tree.tree_.value[j, 0, 0] = (y[s] - p[s]).sum() / (p[s] * (1 - p[s])).sum()
>         F += eta * tree.predict(X)
>         trees.append(tree)
>     return F0, trees
> ```
> The predicted probability is $1/(1+e^{-F_M(\mathbf{x})})$ with $F_M=F_0+\eta\sum_m\text{tree}_m$. On the training points, $F_M$ matches scikit-learn's `GradientBoostingClassifier` (log-loss, same depth and learning rate) to floating-point precision, with the same caveat about ties.

**Regularization.** Gradient boosting reduces the training loss with every tree, so unlike a forest it **does overfit** as $M$ grows (Figure 9). Three knobs control it:
- **shrinkage**: a learning rate $\eta\ll1$ (say 0.1 or less) takes small steps along each tree. It needs more trees but generalizes much better, much as early-stopped gradient descent with a small step does;[^friedman2001]
- **subsampling**: fit each tree to a random fraction (say half) of the training points, drawn without replacement. This **stochastic gradient boosting** adds a bagging-like variance reduction and speeds up training;[^friedman2002]
- the **number of trees** $M$, chosen by early stopping on a validation set, and the **tree depth**, which sets the order of feature interactions the model can represent (stumps give an additive model).

![[Machine Learning/images/decision-trees-and-ensembles-gradient-boosting.svg]]
*Figure 12: left, gradient boosting with depth-2 trees and $\eta=0.3$ on noisy samples of $\sin x$: $F_1$ is one coarse step, $F_{10}$ follows the sine, and $F_{100}$ has started to chase the noise. Right, the Friedman #1 problem (500 training points, noise variance 1, averages over 5 datasets). Without shrinkage ($\eta=1$) the test MSE bottoms out at 6.53 after 8 trees and then rises. With $\eta=0.1$ it reaches 2.66 (at 411 trees), and with 50% subsampling 2.41 (at 317 trees).*

**AdaBoost for regression.** The Ensemble-Methods repository also implements **AdaBoost.R2**,[^drucker1997] a regression analogue of AdaBoost. In each round it resamples the training set according to the weights and fits a tree, scales each point's absolute error into a loss $e_i\in[0,1]$ (dividing by the largest error), and computes the weighted average loss $\bar e=\sum_iw_ie_i$. The tree's confidence is $\beta=\bar e/(1-\bar e)$, its vote is $\ln(1/\beta)$, and well-predicted points have their weights shrunk, $w_i\leftarrow w_i\beta^{1-e_i}$ (then renormalized). Boosting stops once $\bar e\ge\tfrac12$, and the final prediction is the vote-weighted **median** of the trees' predictions.

Modern libraries such as XGBoost,[^chen2016] LightGBM and CatBoost are engineered versions of gradient tree boosting, with second-order (Newton) steps, penalties on the leaf values, and fast histogram-based split search; the ideas are the ones above.

---

## Putting it together on real data

The two repositories run all of these models from scratch on the UCI car evaluation data (classification: is a car acceptable?) and on a house-price dataset (regression; prices standardized, so an RMSE of 1 is no better than predicting the mean). The test scores below were reproduced by rerunning the repositories' comparison script.

| model (Ensemble-Methods, from scratch) | car.csv accuracy | house.csv RMSE |
|---|---|---|
| single tree (depth 8) | 0.980 | 0.844 |
| bagging, 21 trees | 0.994 | 0.641 |
| random forest, 21 trees | 0.980 | 0.617 |
| AdaBoost.R2, 20 trees of depth 3 | | 0.691 |
| gradient boosting, 20 trees of depth 3, $\eta=0.2$ | | 0.607 |

The car data are almost deterministic (the label is a fixed rule of six features), so a single tree is already at 98% and bagging gains a little. With only six features, a random forest that sees $\lfloor\sqrt6\rfloor=2$ of them per split gains nothing here. On the noisy house prices every ensemble beats the single tree by a wide margin, and the from-scratch scores are within a few hundredths of scikit-learn's (gradient boosting matches exactly).

| | bagging and random forests | boosting |
|---|---|---|
| members | built **independently** (parallel) | built **sequentially** |
| base learner | deep, low-bias, high-variance trees | shallow, high-bias trees (stumps to depth 6) |
| mainly reduces | variance | bias (and variance) |
| more members | never hurts; the error flattens | eventually overfits; tune $M$ with $\eta$ |
| label noise | robust | AdaBoost is sensitive; use log-loss |
| free validation | out-of-bag error | none (use a validation set) |

## Key takeaways

- A **decision tree** partitions the input space into axis-aligned boxes with a constant prediction in each. It is grown **greedily** by the largest impurity decrease (1); finding the optimal tree is NP-complete.
- Use a **strictly concave** impurity (Gini, entropy; variance for regression) to grow trees. The misclassification error ties too often and is better suited to pruning.
- **Depth** is the bias–variance knob. Grow large, then **cost-complexity prune**, $\hat R(T)+\lambda|T|$, along the nested weakest-link path, with $\lambda$ chosen by cross-validation.
- Trees handle missing values (surrogate splits) and categorical features (the sorting trick for two classes). Impurity-based **importance** favours high-cardinality features; prefer permutation importance on held-out data, or TreeSHAP.
- A majority of $M$ **independent** voters with edge $\gamma$ is wrong with probability at most $e^{-2M\gamma^2}$. Correlation caps the gain: averaging gives variance $\rho\sigma^2+(1-\rho)\sigma^2/M$.
- **Bagging** averages trees grown on bootstrap samples (63.2% unique points, OOB error for free). **Random forests** also subsample features at each split to lower $\rho$. More trees never hurt.
- **AdaBoost** is stagewise minimization of the exponential loss. Its training error is at most $\prod_m2\sqrt{\operatorname{err}_m(1-\operatorname{err}_m)}\le e^{-2\sum_m\gamma_m^2}$, and it keeps raising the small **margins** after the training error is zero.
- **Gradient boosting** is gradient descent in function space: fit each tree to the negative gradient (residuals for squared loss, $y-p$ for log-loss), and regularize with shrinkage, subsampling and early stopping.

## Where this shows up next

- [[Non-parametric Models]], next in the series: k-nearest neighbours and kernel smoothers, the other family of local methods. A tree is a nearest-neighbour rule whose neighbourhoods are learned from the labels.
- [[Neural Networks]]: models that learn their own features. On images, audio and text they beat trees; on tabular data, forests and boosted trees remain hard to beat.
- [[Model-Based Reinforcement Learning]]: bootstrap ensembles of learned dynamics models measure how uncertain the model is, the same bootstrap idea as bagging.
- Back in [[Support Vector Machines]] and [[Linear Models#Logistic Regression|Linear Models]]: the hinge and logistic losses are the margin-based cousins of AdaBoost's exponential loss, and the SVM's $\ell_2$ margin is the counterpart of boosting's $\ell_1$ margin.

<!-- References: footnote definitions below render as the numbered "References" list at the bottom of the page -->

[^grinsztajn2022]: Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). *Why do tree-based models still outperform deep learning on tabular data?* NeurIPS Datasets and Benchmarks. [arXiv:2207.08815](https://arxiv.org/abs/2207.08815)
[^hyafil1976]: Hyafil, L., & Rivest, R. L. (1976). *Constructing optimal binary decision trees is NP-complete*. Information Processing Letters, 5(1), 15–17. [doi:10.1016/0020-0190(76)90095-8](https://doi.org/10.1016/0020-0190(76)90095-8)
[^breiman1984]: Breiman, L., Friedman, J. H., Olshen, R. A., & Stone, C. J. (1984). *Classification and Regression Trees*. Wadsworth (reprinted by Chapman & Hall/CRC). [doi:10.1201/9781315139470](https://doi.org/10.1201/9781315139470)
[^quinlan1986]: Quinlan, J. R. (1986). *Induction of decision trees*. Machine Learning, 1(1), 81–106. [doi:10.1007/BF00116251](https://doi.org/10.1007/BF00116251)
[^fisher1958]: Fisher, W. D. (1958). *On grouping for maximum homogeneity*. Journal of the American Statistical Association, 53(284), 789–798. [doi:10.1080/01621459.1958.10501479](https://doi.org/10.1080/01621459.1958.10501479)
[^breiman2001]: Breiman, L. (2001). *Random forests*. Machine Learning, 45(1), 5–32. [doi:10.1023/A:1010933404324](https://doi.org/10.1023/A:1010933404324)
[^strobl2007]: Strobl, C., Boulesteix, A.-L., Zeileis, A., & Hothorn, T. (2007). *Bias in random forest variable importance measures: Illustrations, sources and a solution*. BMC Bioinformatics, 8, 25. [doi:10.1186/1471-2105-8-25](https://doi.org/10.1186/1471-2105-8-25)
[^lundberg2017]: Lundberg, S. M., & Lee, S.-I. (2017). *A unified approach to interpreting model predictions*. NeurIPS. [arXiv:1705.07874](https://arxiv.org/abs/1705.07874)
[^lundberg2020]: Lundberg, S. M., Erion, G., Chen, H., DeGrave, A., et al. (2020). *From local explanations to global understanding with explainable AI for trees*. Nature Machine Intelligence, 2, 56–67. [doi:10.1038/s42256-019-0138-9](https://doi.org/10.1038/s42256-019-0138-9)
[^grofman1983]: Grofman, B., Owen, G., & Feld, S. L. (1983). *Thirteen theorems in search of the truth*. Theory and Decision, 15, 261–278. [doi:10.1007/BF00125672](https://doi.org/10.1007/BF00125672)
[^geman1992]: Geman, S., Bienenstock, E., & Doursat, R. (1992). *Neural networks and the bias/variance dilemma*. Neural Computation, 4(1), 1–58. [doi:10.1162/neco.1992.4.1.1](https://doi.org/10.1162/neco.1992.4.1.1)
[^efron1979]: Efron, B. (1979). *Bootstrap methods: Another look at the jackknife*. The Annals of Statistics, 7(1), 1–26. [doi:10.1214/aos/1176344552](https://doi.org/10.1214/aos/1176344552)
[^breiman1996]: Breiman, L. (1996). *Bagging predictors*. Machine Learning, 24(2), 123–140. [doi:10.1007/BF00058655](https://doi.org/10.1007/BF00058655)
[^wolpert1992]: Wolpert, D. H. (1992). *Stacked generalization*. Neural Networks, 5(2), 241–259. [doi:10.1016/S0893-6080(05)80023-1](https://doi.org/10.1016/S0893-6080(05)80023-1)
[^breiman1996stack]: Breiman, L. (1996). *Stacked regressions*. Machine Learning, 24(1), 49–64. [doi:10.1007/BF00117832](https://doi.org/10.1007/BF00117832)
[^schapire1990]: Schapire, R. E. (1990). *The strength of weak learnability*. Machine Learning, 5(2), 197–227. [doi:10.1007/BF00116037](https://doi.org/10.1007/BF00116037)
[^freund1997]: Freund, Y., & Schapire, R. E. (1997). *A decision-theoretic generalization of on-line learning and an application to boosting*. Journal of Computer and System Sciences, 55(1), 119–139. [doi:10.1006/jcss.1997.1504](https://doi.org/10.1006/jcss.1997.1504)
[^friedman2000]: Friedman, J., Hastie, T., & Tibshirani, R. (2000). *Additive logistic regression: A statistical view of boosting*. The Annals of Statistics, 28(2), 337–407. [doi:10.1214/aos/1016218223](https://doi.org/10.1214/aos/1016218223)
[^schapire1998]: Schapire, R. E., Freund, Y., Bartlett, P., & Lee, W. S. (1998). *Boosting the margin: A new explanation for the effectiveness of voting methods*. The Annals of Statistics, 26(5), 1651–1686. [doi:10.1214/aos/1024691352](https://doi.org/10.1214/aos/1024691352)
[^rosset2004]: Rosset, S., Zhu, J., & Hastie, T. (2004). *Boosting as a regularized path to a maximum margin classifier*. Journal of Machine Learning Research, 5, 941–973. [JMLR](https://jmlr.org/papers/v5/rosset04a.html)
[^breiman1999]: Breiman, L. (1999). *Prediction games and arcing algorithms*. Neural Computation, 11(7), 1493–1517. [doi:10.1162/089976699300016106](https://doi.org/10.1162/089976699300016106)
[^friedman2001]: Friedman, J. H. (2001). *Greedy function approximation: A gradient boosting machine*. The Annals of Statistics, 29(5), 1189–1232. [doi:10.1214/aos/1013203451](https://doi.org/10.1214/aos/1013203451)
[^friedman2002]: Friedman, J. H. (2002). *Stochastic gradient boosting*. Computational Statistics & Data Analysis, 38(4), 367–378. [doi:10.1016/S0167-9473(01)00065-2](https://doi.org/10.1016/S0167-9473(01)00065-2)
[^drucker1997]: Drucker, H. (1997). *Improving regressors using boosting techniques*. Proceedings of the 14th International Conference on Machine Learning (ICML), 107–115. [dblp](https://dblp.uni-trier.de/db/conf/icml/icml1997.html#Drucker97)
[^chen2016]: Chen, T., & Guestrin, C. (2016). *XGBoost: A scalable tree boosting system*. KDD. [arXiv:1603.02754](https://arxiv.org/abs/1603.02754)
[^hastie2009]: Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning*, 2nd ed., Chapters 9, 10, 15 and 16. Springer. [book page](https://hastie.su.domains/ElemStatLearn/)
