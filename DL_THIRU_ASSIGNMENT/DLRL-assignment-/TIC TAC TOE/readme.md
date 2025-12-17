# Tic-Tac-Toe Reinforcement Learning

## Overview
This project is a Tic-Tac-Toe game where an AI learns to play using **reinforcement learning**.  
The AI can train by playing against itself and can also play against a human.

---

## Features
- AI learns optimal moves through self-play.  
- Play against AI with saved trained policies.  
- Simple board representation with reward-based learning.  

---

## Installation
```bash
git clone <repository_url>
cd tic-tac-toe-rl
pip install numpy
```

---

## How to Use

### Train AI
```python
p1 = Player("p1")
p2 = Player("p2")
game = State(p1, p2)
game.play(rounds=50000)
p1.savePolicy()
```

### Play Against AI
```python
ai_player = Player("computer", exp_rate=0)
ai_player.loadPolicy("policy_p1")
human = HumanPlayer("human")
game = State(ai_player, human)
game.playHuman()
```

*Note:* Enter row and column (0-2) to make a move.

---

## How It Works
- Board is 3x3 numpy array (X=1, O=-1, empty=0).  
- AI chooses moves based on state values and updates them using rewards:  
  - Win = 1, Loss = 0, Tie = 0.5  

---

## Files
- `tictactoe.py` – Game logic and AI  
- `policy_p1` – Saved AI policy  
- `README.md` – This file
