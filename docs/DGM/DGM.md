Here’s a detailed, step-by-step unpacking of **“Parent Selection” (Appendix C.2)** from the paper.

---

## 1. What problem is “parent selection” solving?

At each DGM iteration, you have an **archive** of many coding agents (different versions of the system). You need to choose **which existing agents will be allowed to self-modify next** and produce new “children”.

You want two things at once:

1. **Exploit good agents**: agents that already score well on the benchmark should be chosen often.
2. **Explore diverse agents**: agents that do not yet have many “children” should still get a chance, so the search does not collapse to only one lineage. 

The parent selection rule is exactly a mathematical recipe to balance these two.

---

## 2. Objects and notation

At iteration (t):

* The **archive** is
  [
  A^t = {a^t_1, a^t_2, \dots, a^t_N}
  ]
  Each (a^t_i) is one agent (one codebase).

* Each agent has:

  * A **performance score** on the benchmark:
    [
    \alpha_i = \text{performance}(a^t_i)
    ]
    This is a number between 0 and 1 (fraction of tasks solved).
  * A **children count**:
    [
    n_i = \text{functioning_children_count}(a^t_i)
    ]
    This is how many of its children still have working code-editing ability and therefore can keep self-modifying. 

---

## 3. Filter: “eligible set” (E^t)

They first define the **eligible set**:

[
E^t = {a^t_i \in A^t : \alpha_i < 1}
]

Only agents whose performance is **not perfect** are eligible to be parents.

* Reason: if an agent already solves **all** tasks (score 1.0), there is no direct benefit in pushing it further under the current metric. The system instead tries to improve weaker agents or move along other paths in the search space.

---

## 4. Performance term: sigmoid scaling

For each eligible agent (a^t_i), compute:

1. **Raw performance**
   [
   \alpha_i = \text{performance}(a^t_i)
   ]

2. **Sigmoid-scaled performance**
   [
   s_i = \frac{1}{1 + \exp\big(-\lambda,(\alpha_i - \alpha_0)\big)}
   ]

   where they choose:

   * (\lambda = 10) (controls how steep the curve is)
   * (\alpha_0 = 0.5) (midpoint at 50% success) 

   Intuition:

   * If (\alpha_i) is **much lower** than 0.5, then (s_i \approx 0).
   * If (\alpha_i) is **much higher** than 0.5, then (s_i \approx 1).
   * Around (\alpha = 0.5) the function is steep, so a small improvement in performance near that region increases (s_i) a lot.

   So, **agents better than 50% get sharply higher chances**, and agents worse than that get down-weighted.

---

## 5. Exploration term: “novelty bonus” from children count

They next add a factor that prefers agents that **have not yet been used as parents many times**:

[
h_i = \frac{1}{1 + n_i}
]

* If an agent has **no functioning children yet** ((n_i = 0)), then:
  [
  h_i = 1
  ]
* If it has many children, say (n_i = 9), then:
  [
  h_i = \frac{1}{10} = 0.1
  ]

So, agents with **few children** get a **bigger bonus**. Agents that are already heavily used as parents get a smaller bonus.

This pushes the system to **spawn branches from many different agents**, not just hammer the same one repeatedly.

---

## 6. Combine performance and exploration into a weight

For each eligible agent:

[
w_i = s_i \cdot h_i
]

* (s_i) says “How good is this agent?”
* (h_i) says “How under-explored is this agent as a parent?”

Multiplying them gives a **combined weight**:

* High score **and** few children → large (w_i)
* High score but many children → moderate (w_i)
* Low score but no children → still some weight (due to (h_i))
* Low score and many children → very small weight

---

## 7. Turn weights into probabilities

Now they normalize these weights over all eligible agents:

[
p_i = \frac{w_i}{\sum_{j} w_j}
]

* Each (p_i) is between 0 and 1.
* Sum of all (p_i) over agents in (E^t) is 1.

These (p_i) are the **probabilities of picking each agent as a parent**.

Important detail: no eligible agent has exactly zero weight (unless its score or novelty term is literally zero), so **every agent has a non-zero chance to be sampled**, even if small. 

That means: with enough iterations, you can eventually explore **any** lineage.

---

## 8. Sampling parents

Finally they **sample (k) parents with replacement** from this categorical distribution:

[
{\text{parents}} \sim \text{Categorical}\left({p_i}_{a^t_i \in E^t}\right),
]

* “With replacement” means the same agent can be drawn more than once in the same iteration.
* They use:

  * (k = 2) for the SWE-bench experiments
  * (k = 4) for the Polyglot experiments 

Each chosen parent will then:

1. Analyze its own logs,
2. Propose a self-improvement feature,
3. Modify its code to create a **child agent**,
4. Have that child evaluated and possibly added to the archive.

---

## 9. Why this design matters

Putting it all together:

* The **sigmoid performance term** (s_i) pushes the search to spend more “offspring” on agents that already look promising.
* The **novelty bonus** (h_i) stops a single strong agent from monopolizing all compute and helps keep multiple branches alive.
* The **non-zero probability for all agents** means even mid-range or slightly weaker agents can later become stepping stones to much better designs (which is exactly what happens in the tree plots of the paper). 

So “Parent Selection” is a simple but important rule that balances:

* **Exploit strong agents**, and
* **Explore less-used agents**,

in a way that supports open-ended, branching improvement rather than a single narrow path.

---

If you want, next we can walk through a small numeric toy example with, say, 4 agents and compute all the (s_i, h_i, w_i, p_i) values to see the mechanism in action.
