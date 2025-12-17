import numpy as np
import pickle

BOARD_ROWS, BOARD_COLS = 3, 3
PLAYER_X, PLAYER_O = 1, -1

# ------------------------------
# Game State
# ------------------------------
class TicTacToe:
    def __init__(self, p1, p2):
        self.board = np.zeros((BOARD_ROWS, BOARD_COLS))
        self.p1 = p1
        self.p2 = p2
        self.current_player = PLAYER_X
        self.is_end = False
        self.board_hash = None

    def get_hash(self):
        self.board_hash = str(self.board.reshape(BOARD_ROWS * BOARD_COLS))
        return self.board_hash

    def check_winner(self):
        # Rows & columns
        for i in range(BOARD_ROWS):
            if abs(sum(self.board[i, :])) == 3:
                self.is_end = True
                return PLAYER_X if sum(self.board[i, :]) == 3 else PLAYER_O
            if abs(sum(self.board[:, i])) == 3:
                self.is_end = True
                return PLAYER_X if sum(self.board[:, i]) == 3 else PLAYER_O
        # Diagonals
        diag1 = sum([self.board[i, i] for i in range(BOARD_ROWS)])
        diag2 = sum([self.board[i, BOARD_COLS - i - 1] for i in range(BOARD_ROWS)])
        if abs(diag1) == 3 or abs(diag2) == 3:
            self.is_end = True
            return PLAYER_X if diag1 == 3 or diag2 == 3 else PLAYER_O
        # Tie
        if not self.available_positions():
            self.is_end = True
            return 0
        return None

    def available_positions(self):
        return [(i, j) for i in range(BOARD_ROWS) for j in range(BOARD_COLS) if self.board[i, j] == 0]

    def make_move(self, position):
        self.board[position] = self.current_player
        self.current_player = PLAYER_O if self.current_player == PLAYER_X else PLAYER_X

    def give_reward(self):
        winner = self.check_winner()
        if winner == PLAYER_X:
            self.p1.feed_reward(1)
            self.p2.feed_reward(0)
        elif winner == PLAYER_O:
            self.p1.feed_reward(0)
            self.p2.feed_reward(1)
        else:
            self.p1.feed_reward(0.5)
            self.p2.feed_reward(0.5)

    def reset(self):
        self.board = np.zeros((BOARD_ROWS, BOARD_COLS))
        self.board_hash = None
        self.is_end = False
        self.current_player = PLAYER_X

    # AI training loop
    def play(self, rounds=100):
        for i in range(rounds):
            if i % 5000 == 0:
                print(f"Training round: {i}")
            while not self.is_end:
                for player in [self.p1, self.p2]:
                    positions = self.available_positions()
                    action = player.choose_action(positions, self.board, self.current_player)
                    self.make_move(action)
                    player.add_state(self.get_hash())
                    if self.check_winner() is not None:
                        self.give_reward()
                        self.p1.reset()
                        self.p2.reset()
                        self.reset()
                        break
                else:
                    continue
                break

    # Human vs AI play
    def play_human(self):
        while not self.is_end:
            for player in [self.p1, self.p2]:
                positions = self.available_positions()
                action = player.choose_action(positions) if isinstance(player, HumanPlayer) else player.choose_action(positions, self.board, self.current_player)
                self.make_move(action)
                self.show_board()
                if self.check_winner() is not None:
                    self.display_winner()
                    self.reset()
                    return

    def show_board(self):
        for i in range(BOARD_ROWS):
            print('-------------')
            row = '| ' + ' | '.join(['x' if self.board[i,j]==PLAYER_X else 'o' if self.board[i,j]==PLAYER_O else ' ' for j in range(BOARD_COLS)]) + ' |'
            print(row)
        print('-------------')

    def display_winner(self):
        winner = self.check_winner()
        if winner == PLAYER_X:
            print(self.p1.name, "wins!")
        elif winner == PLAYER_O:
            print(self.p2.name, "wins!")
        else:
            print("Tie!")

# ------------------------------
# AI Player
# ------------------------------
class Player:
    def __init__(self, name, exp_rate=0.3):
        self.name = name
        self.states = []
        self.lr = 0.2
        self.exp_rate = exp_rate
        self.gamma = 0.9
        self.states_value = {}

    def get_hash(self, board):
        return str(board.reshape(BOARD_ROWS*BOARD_COLS))

    def choose_action(self, positions, board=None, symbol=None):
        if np.random.rand() <= self.exp_rate:
            return positions[np.random.choice(len(positions))]
        value_max = -999
        for p in positions:
            temp_board = board.copy()
            temp_board[p] = symbol
            hash_val = self.get_hash(temp_board)
            value = self.states_value.get(hash_val, 0)
            if value >= value_max:
                value_max = value
                action = p
        return action

    def add_state(self, state):
        self.states.append(state)

    def feed_reward(self, reward):
        for st in reversed(self.states):
            self.states_value[st] = self.states_value.get(st, 0) + self.lr * (self.gamma * reward - self.states_value.get(st, 0))
            reward = self.states_value[st]

    def reset(self):
        self.states = []

    def save_policy(self):
        with open(f'policy_{self.name}', 'wb') as f:
            pickle.dump(self.states_value, f)

    def load_policy(self, file):
        with open(file, 'rb') as f:
            self.states_value = pickle.load(f)

# ------------------------------
# Human Player
# ------------------------------
class HumanPlayer:
    def __init__(self, name):
        self.name = name

    def choose_action(self, positions):
        while True:
            try:
                row = int(input("Row (0-2): "))
                col = int(input("Col (0-2): "))
                if (row, col) in positions:
                    return (row, col)
            except:
                print("Invalid input. Try again.")

# ------------------------------
# Main
# ------------------------------
if __name__ == "__main__":
    # Train AI
    p1 = Player("p1")
    p2 = Player("p2")
    game = TicTacToe(p1, p2)
    print("Training AI...")
    game.play(50000)
    p1.save_policy()

    # Human vs AI
    ai_player = Player("computer", exp_rate=0)
    ai_player.load_policy("policy_p1")
    human = HumanPlayer("human")
    game = TicTacToe(ai_player, human)

    cont = 'y'
    while cont.lower() == 'y':
        game.play_human()
        cont = input("Play again? (y/n): ")
