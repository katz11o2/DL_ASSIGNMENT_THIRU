Deep Reinforcement Learning – Q-Learning on Graph
1. Code Refactoring and Clean-up

Removed Code Duplication

Previously, functions like available_actions, sample_next_action, and update() were written multiple times, making the code confusing and error-prone.

Now, these functions are defined once and reused throughout.

Benefit: Cleaner code, easier to debug and maintain.

Replaced np.matrix with np.array

np.matrix is deprecated and can cause unexpected broadcasting issues.

np.array is now used as the standard for modern, industry-safe, and future-proof implementations.

Fixed Action Sampling Bug

Original bug: sample_next_action used a global variable for available actions, leading to hidden dependencies.

Fixed by defining choose_action(actions) with explicit input.

Benefit: Correct logic with no hidden global dependency.

2. Structured Code Phases

The code is now logically structured into clear phases:

Graph creation and visualization

Reward matrix initialization

Q-learning training

Policy testing

Environment-aware learning

Benefit: Easier to explain in exams, project demos, or viva sessions.

Improved Variable Naming

Old	New
M	R (Reward matrix)
MATRIX_SIZE	N_STATES
update	update_q

Matches standard reinforcement learning terminology.

3. Environment Awareness

Police and drug logic is now handled explicitly through collect_environment() and update_q_with_env().

Benefit: Easier to extend with additional penalties or rewards in the future.

4. Visualization Improvements

Training plots now clearly show total Q value growth, providing a direct indicator of learning convergence.

Graph visualization is deterministic (nx.spring_layout(G, seed=42)), ensuring the same layout in every run.

5. Academic Demonstration

This code demonstrates fundamental reinforcement learning concepts:

Q-learning on a graph-based environment

Reward propagation

Shortest-path discovery

Environment-aware decision making

Reinforcement learning fundamentals without requiring deep neural networks

6. Example Output

Most Efficient Path:
[0, 1, 3, 9, 10]

Training progress plots illustrate Q-value convergence and learning improvement over episodes.

This version emphasizes clarity, reproducibility, and academic explanation, making it suitable for GitHub, reports, or project submission.