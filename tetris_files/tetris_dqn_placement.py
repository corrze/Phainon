# tetris_dqn_placement.py
# VERSION: 2.4 - Cleaned and optimized

import os
import numpy as np
import random
import time
from collections import deque, namedtuple
from typing import List, Tuple, Optional
# FIXED: Correct import for newer PyTorch versions
try:
    # Try new API first (PyTorch 2.0+)
    from torch.amp import GradScaler, autocast
    USE_NEW_AMP = True
except ImportError:
    # Fallback to old API (PyTorch 1.x)
    from torch.cuda.amp import GradScaler, autocast
    USE_NEW_AMP = False
    
import torch
import torch.nn as nn
import torch.optim as optim

# ============================== TETRIS CORE =====================================

BOARD_W, BOARD_H = 10, 20

# Base piece shapes (starting orientations)
BASE_PIECES = {
    "I": np.array([[1, 1, 1, 1]], dtype=np.uint8),
    "O": np.array([[1, 1], [1, 1]], dtype=np.uint8),
    "T": np.array([[0,1,0], [1,1,1]], dtype=np.uint8),
    "S": np.array([[0,1,1], [1,1,0]], dtype=np.uint8),
    "Z": np.array([[1,1,0], [0,1,1]], dtype=np.uint8),
    "J": np.array([[1,0,0], [1,1,1]], dtype=np.uint8),
    "L": np.array([[0,0,1], [1,1,1]], dtype=np.uint8),
}

def unique_rotations(shape: np.ndarray) -> List[np.ndarray]:
    """Generate unique rotations for a piece shape"""
    rots, seen = [], set()
    cur = shape
    for _ in range(4):
        normalized = tuple(tuple(row) for row in cur)
        if normalized not in seen:
            rots.append(cur.copy())
            seen.add(normalized)
        cur = np.rot90(cur)
    return rots

PIECES = {name: unique_rotations(shape) for name, shape in BASE_PIECES.items()}
PIECE_NAMES = ["I","O","T","S","Z","J","L"]
PIECE_INDEX = {n:i for i,n in enumerate(PIECE_NAMES)}

# Verify piece rotations
print("🔍 VERIFYING PIECE ROTATIONS:")
expected_rotations = {"I": 2, "O": 1, "T": 4, "S": 2, "Z": 2, "J": 4, "L": 4}
for piece_name in PIECE_NAMES:
    actual = len(PIECES[piece_name])
    expected = expected_rotations[piece_name]
    status = "✅" if actual == expected else "❌"
    print(f"  {status} {piece_name}: {actual} rotations (expected {expected})")

def fits(board: np.ndarray, shape: np.ndarray, x: int, y: int) -> bool:
    """Check if piece fits at given position"""
    h, w = shape.shape
    if x < 0 or x + w > BOARD_W or y < 0 or y + h > BOARD_H:
        return False
    region = board[y:y+h, x:x+w]
    return np.all(region + shape <= 1)

def hard_drop(board: np.ndarray, shape: np.ndarray, x: int) -> Optional[int]:
    """Find the lowest valid y position for the piece at column x"""
    for y in range(BOARD_H):
        if not fits(board, shape, x, y):
            return y - 1 if y > 0 else None
    return BOARD_H - shape.shape[0]

def place_and_clear(board: np.ndarray, shape: np.ndarray, x: int, y: int) -> Tuple[np.ndarray, int]:
    """Place piece and clear full lines"""
    new_board = board.copy()
    h, w = shape.shape
    new_board[y:y+h, x:x+w] |= shape
    full_rows = np.where(np.all(new_board == 1, axis=1))[0]
    lines = len(full_rows)
    if lines > 0:
        new_board = np.delete(new_board, full_rows, axis=0)
        new_board = np.vstack([np.zeros((lines, BOARD_W), dtype=np.uint8), new_board])
    return new_board, lines

# ============================== ACTION SPACE ===================================

class PlacementAction:
    def __init__(self, piece_name: str, rotation: int, x: int):
        self.piece_name = piece_name
        self.rotation = rotation
        self.x = x
    
    def __repr__(self):
        return f"Place({self.piece_name}, rot={self.rotation}, x={self.x})"

def generate_all_placements():
    """Generate all possible placement actions for all pieces"""
    all_actions = []
    for piece_name, rotations in PIECES.items():
        for rot_idx, shape in enumerate(rotations):
            shape_width = shape.shape[1]
            for x in range(BOARD_W - shape_width + 1):
                all_actions.append(PlacementAction(piece_name, rot_idx, x))
    return all_actions

ALL_PLACEMENTS = generate_all_placements()
print(f"Total placement actions: {len(ALL_PLACEMENTS)}")

def get_valid_placements(board: np.ndarray, piece_name: str) -> List[int]:
    """Get list of valid placement action indices for the current piece"""
    valid_indices = []
    for i, action in enumerate(ALL_PLACEMENTS):
        if action.piece_name == piece_name:
            shape = PIECES[piece_name][action.rotation]
            y = hard_drop(board, shape, action.x)
            if y is not None and y >= 0:
                valid_indices.append(i)
    return valid_indices

def create_action_mask(board: np.ndarray, piece_name: str) -> np.ndarray:
    """Create action mask for valid placements"""
    mask = np.zeros(len(ALL_PLACEMENTS), dtype=np.float32)
    valid_indices = get_valid_placements(board, piece_name)
    mask[valid_indices] = 1.0
    return mask

# ============================== TETRIS ENVIRONMENT ===============================

class TetrisEnv:
    """Tetris environment with placement-based actions"""
    def __init__(self, seed: Optional[int] = None):
        self.rng = random.Random(seed)
        self.board = np.zeros((BOARD_H, BOARD_W), dtype=np.uint8)
        self.cur_piece = None
        self.next_piece = None
        self.done = False
        self.bag = []
        self.total_lines = 0
        self.total_pieces = 0
        self.held_piece = None
        self.can_hold = True
        self.piece_preview = []
        
        # Hold tracking
        self._just_used_hold = False
        self._just_held_smart = False
        self.hold_usage_stats = {
            'total_holds': 0,
            'held_pieces_used': 0
        }

    def _fill_piece_preview(self):
        """Ensure we have at least 3 pieces in preview"""
        while len(self.piece_preview) < 3:
            self.piece_preview.append(self._draw_piece())

    def hold_piece(self):
        """Hold current piece or swap with held piece"""
        if not self.can_hold:
            return False
        
        if self.held_piece is None:
            self.held_piece = self.cur_piece
            self._spawn_piece()
            self._just_held_smart = True
            self.hold_usage_stats['total_holds'] += 1
        else:
            self.cur_piece, self.held_piece = self.held_piece, self.cur_piece
            self._just_used_hold = True
            self.hold_usage_stats['held_pieces_used'] += 1
            self.hold_usage_stats['total_holds'] += 1

        self.can_hold = False
        return True

    def _refill_bag(self):
        """Refill piece bag with shuffled pieces"""
        self.bag = PIECE_NAMES[:]
        self.rng.shuffle(self.bag)

    def _draw_piece(self):
        """Draw next piece from bag"""
        if not self.bag:
            self._refill_bag()
        return self.bag.pop()

    def _spawn_piece(self):
        """Spawn new piece and update preview"""
        self.cur_piece = self.next_piece if self.next_piece else self._draw_piece()
        
        self._fill_piece_preview()
        self.next_piece = self.piece_preview.pop(0) if self.piece_preview else self._draw_piece()
        self.piece_preview.append(self._draw_piece())
        
        self.total_pieces += 1
        
        # Check game over
        valid_placements = get_valid_placements(self.board, self.cur_piece)
        if not valid_placements:
            self.done = True

    def reset(self):
        """Reset environment to initial state"""
        self.board[:] = 0
        self.done = False
        self.bag = []
        self.next_piece = None
        self.held_piece = None
        self.can_hold = True
        self.piece_preview = []
        self.total_lines = 0
        self.total_pieces = 0
        
        # Reset hold tracking
        self._just_used_hold = False
        self._just_held_smart = False
        self.hold_usage_stats = {'total_holds': 0, 'held_pieces_used': 0}
        
        # Initialize episode counter if not exists
        if not hasattr(self, 'current_episode'):
            self.current_episode = 0
        
        self._spawn_piece()
        
        # Verify valid state
        state = self.get_state()
        mask = self.get_valid_actions()
        if np.sum(mask) == 0:
            print("🚨 CRITICAL: Invalid environment after reset!")
            self.board[:] = 0
            self.done = False
            self.cur_piece = "O"  # Force valid piece
        
        return self.get_state()

    def step(self, action_idx: int) -> Tuple:
        """Execute action and return next state"""
        if self.done:
            return self.get_state(), 0.0, True, {}
        
        # Hold action
        if action_idx == len(ALL_PLACEMENTS):
            if self.hold_piece():
                return self.get_state(), 30.0, self.done, {"action": "hold"}
            else:
                return self.get_state(), -20.0, self.done, {"action": "hold_failed"}
        
        # Regular placement
        if action_idx >= len(ALL_PLACEMENTS):
            return self.get_state(), -10.0, True, {"action": "invalid"}
        
        action = ALL_PLACEMENTS[action_idx]
        
        if action.piece_name != self.cur_piece:
            return self.get_state(), -10.0, True, {}
        
        shape = PIECES[self.cur_piece][action.rotation]
        y = hard_drop(self.board, shape, action.x)
        
        if y is None or y < 0:
            return self.get_state(), -10.0, True, {}
        
        self.board, lines_cleared = place_and_clear(self.board, shape, action.x, y)
        self.total_lines += lines_cleared
        
        reward = self._calculate_reward(lines_cleared, y)
        self._spawn_piece()
        
        info = {
            "lines": lines_cleared,
            "total_lines": self.total_lines,
            "total_pieces": self.total_pieces,
            "placement_height": y
        }
        
        return self.get_state(), reward, self.done, info

    def _calculate_reward(self, lines_cleared: int, placement_y: int) -> float:
        """Calculate reward for current move"""
        if self.done:
            return -50.0
        
        # Line clearing rewards
        if lines_cleared == 0:
            base_reward = -1.0
        else:
            line_rewards = {1: 100.0, 2: 250.0, 3: 600.0, 4: 1500.0}
            base_reward = line_rewards[lines_cleared]
        
        # Survival bonus
        survival_bonus = min(self.total_pieces * 0.5, 20.0)
        
        # Height penalty  
        max_height = 20 - np.min(np.where(np.any(self.board == 1, axis=1))[0]) if np.any(self.board == 1) else 0
        height_penalty = max(0, (max_height - 17) * 5.0)
        
        return base_reward + survival_bonus - height_penalty

    def get_state(self):
        """Get current state representation"""
        # One-hot encode pieces
        cur_piece_vec = np.zeros(7, dtype=np.float32)
        next_piece_vec = np.zeros(7, dtype=np.float32)
        held_piece_vec = np.zeros(7, dtype=np.float32)

        # Future pieces preview
        future_pieces = np.zeros((3, 7), dtype=np.float32)
        for i, piece in enumerate(self.piece_preview[:3]):
            if piece:
                future_pieces[i, PIECE_INDEX[piece]] = 1.0

        if self.cur_piece:
            cur_piece_vec[PIECE_INDEX[self.cur_piece]] = 1.0
        if self.next_piece:
            next_piece_vec[PIECE_INDEX[self.next_piece]] = 1.0
        if self.held_piece:
            held_piece_vec[PIECE_INDEX[self.held_piece]] = 1.0
            
        return {
            "board": self.board.astype(np.float32),
            "cur_piece": cur_piece_vec,
            "next_piece": next_piece_vec,
            "held_piece": held_piece_vec,
            "can_hold": float(self.can_hold),
            "future_pieces": future_pieces.flatten()
        }
    
    def get_valid_actions(self):
        """Get mask of valid actions"""
        if self.done or self.cur_piece is None:
            total_actions = len(ALL_PLACEMENTS) + 1
            return np.zeros(total_actions, dtype=np.float32)
        
        placement_mask = create_action_mask(self.board, self.cur_piece)
        hold_mask = np.array([1.0 if self.can_hold else 0.0], dtype=np.float32)
        
        return np.concatenate([placement_mask, hold_mask])

# ============================== BOARD ANALYSIS =================================

def analyze_board(board: np.ndarray) -> np.ndarray:
    """Extract board features for the neural network"""
    features = []
    
    # Column heights
    heights = np.zeros(BOARD_W)
    for c in range(BOARD_W):
        col = board[:, c]
        filled_rows = np.where(col != 0)[0]
        if len(filled_rows) > 0:
            heights[c] = BOARD_H - filled_rows[0]
    
    features.extend(heights)  # 10 features
    
    # Aggregate height features
    features.append(heights.max())  # Max height
    features.append(heights.mean())  # Average height
    features.append(heights.std())   # Height variance
    
    # Holes (empty cells with filled cells above)
    holes = 0
    for c in range(BOARD_W):
        col = board[:, c]
        filled_rows = np.where(col != 0)[0]
        if len(filled_rows) > 0:
            top_filled = filled_rows[0]
            holes += (col[top_filled:] == 0).sum()
    features.append(holes)
    
    # Bumpiness (height differences between adjacent columns)
    bumpiness = np.abs(np.diff(heights)).sum()
    features.append(bumpiness)
    
    # Complete lines
    complete_lines = np.sum(np.all(board == 1, axis=1))
    features.append(complete_lines)
    
    # Wells (deep single-width gaps)
    wells = 0
    for c in range(BOARD_W):
        if c == 0:  # Left edge
            if heights[c] < heights[c+1]:
                wells += heights[c+1] - heights[c]
        elif c == BOARD_W-1:  # Right edge
            if heights[c] < heights[c-1]:
                wells += heights[c-1] - heights[c]
        else:  # Middle columns
            left_higher = heights[c-1] > heights[c]
            right_higher = heights[c+1] > heights[c]
            if left_higher and right_higher:
                wells += min(heights[c-1], heights[c+1]) - heights[c]
    features.append(wells)
    
    return np.array(features, dtype=np.float32)

# ============================== NEURAL NETWORK ====================================

class TetrisPlacementNet(nn.Module):
    """Neural network for placement-based Tetris"""
    def __init__(self, n_actions: int):
        super().__init__()
        
        # Multi-scale CNN for board analysis
        self.conv_blocks = nn.ModuleList([
            # Local patterns (3x3)
            nn.Sequential(
                nn.Conv2d(1, 32, kernel_size=3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(),
                nn.Conv2d(32, 32, kernel_size=3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU()
            ),
            # Medium patterns (5x5)
            nn.Sequential(
                nn.Conv2d(1, 32, kernel_size=5, padding=2),
                nn.BatchNorm2d(32),
                nn.ReLU(),
            ),
            # Global patterns (7x7)
            nn.Sequential(
                nn.Conv2d(1, 16, kernel_size=7, padding=3),
                nn.BatchNorm2d(16),
                nn.ReLU()
            )
        ])

        # Attention mechanism
        self.attention = nn.Sequential(
            nn.Conv2d(80, 1, kernel_size=1),
            nn.Sigmoid()
        )

        # Adaptive pooling to fixed size
        self.adaptive_pool = nn.AdaptiveAvgPool2d((5, 5))
        
        # Process board features
        self.board_features_fc = nn.Sequential(
            nn.Linear(17, 32),
            nn.ReLU()
        )
        
        # Process piece information
        piece_input_size = 7 + 7 + 7 + 1 + (3*7)  # cur + next + held + can_hold + future_pieces
        self.piece_fc = nn.Sequential(
            nn.Linear(piece_input_size, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU()
        )
        
        # Combine all features
        conv_features = 80 * 5 * 5  # 80 channels, 5x5 from adaptive pooling
        total_features = conv_features + 32 + 32  # conv + board_features + pieces
        
        self.fc = nn.Sequential(
            nn.Linear(total_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, n_actions)
        )

    def forward(self, board, cur_piece, next_piece, held_piece, can_hold, future_pieces, board_features, mask=None):
        batch_size = board.size(0)
        
        # Process board through multi-scale CNN
        conv_outputs = []
        board_input = board.unsqueeze(1)  # Add channel dimension
        
        for conv_block in self.conv_blocks:
            conv_out = conv_block(board_input)
            conv_outputs.append(conv_out)
        
        # Concatenate multi-scale features
        multi_scale_features = torch.cat(conv_outputs, dim=1)  # [batch, 80, 20, 10]
        
        # Apply attention
        attention_weights = self.attention(multi_scale_features)
        attended_features = multi_scale_features * attention_weights
        
        # Pool to fixed size
        conv_features = self.adaptive_pool(attended_features)
        conv_features = conv_features.view(batch_size, -1)
        
        # Process board features
        board_feat = self.board_features_fc(board_features)
        
        # Process pieces
        piece_combined = torch.cat([
            cur_piece,      # [batch_size, 7]
            next_piece,     # [batch_size, 7] 
            held_piece,     # [batch_size, 7]
            can_hold,       # [batch_size, 1]
            future_pieces   # [batch_size, 21]
        ], dim=1)
        
        piece_features = self.piece_fc(piece_combined)
        
        # Combine all features
        combined = torch.cat([conv_features, board_feat, piece_features], dim=1)
        q_values = self.fc(combined)
        
        # Apply action mask - FIXED for mixed precision
        if mask is not None:
            # Ensure mask has valid actions
            mask_sum = mask.sum(dim=1, keepdim=True)
            safe_mask = torch.where(mask_sum > 0, mask, torch.ones_like(mask))
            
            # FIXED: Use smaller negative value for half precision
            # -1e6 is too large for fp16, use -1e4 instead
            large_negative = -1e4 if q_values.dtype == torch.float16 else -1e6
            
            masked_q_values = torch.where(
                safe_mask > 0,
                q_values,
                torch.full_like(q_values, large_negative)
            )
            return masked_q_values
        else:
            return q_values

# ============================== REPLAY BUFFER ===================================

Transition = namedtuple("Transition", ["state", "action", "reward", "next_state", "done", "mask", "next_mask"])

class ReplayBuffer:
    def __init__(self, capacity=500000):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, *args):
        self.buffer.append(Transition(*args))
    
    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        return Transition(*zip(*batch))
    
    def __len__(self):
        return len(self.buffer)

# ============================== AGENT ==========================================

class PlacementDQNAgent:
    """DQN Agent for placement-based Tetris"""
    def __init__(self, n_actions, device="cpu", lr=3e-5, gamma=0.99, 
                 eps_start=0.99, eps_end=0.15, eps_decay=200000):
        self.device = device
        self.n_actions = n_actions
        self.gamma = gamma
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eps_decay = eps_decay
        self.steps = 0
        
        # Networks
        self.q_net = TetrisPlacementNet(n_actions).to(device)
        self.target_net = TetrisPlacementNet(n_actions).to(device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        
        # Optimizer
        self.optimizer = optim.Adam(self.q_net.parameters(), lr=lr)
        
        # Buffer
        self.buffer = ReplayBuffer()
        
        # FIXED: Updated mixed precision for newer PyTorch
        self.scaler = GradScaler('cuda') if device == "cuda" else None
        self.use_amp = device == "cuda"


    def get_epsilon(self):
        """Get current epsilon value"""
        if self.steps >= self.eps_decay:
            return self.eps_end
        return self.eps_start - (self.eps_start - self.eps_end) * (self.steps / self.eps_decay)

    def select_action(self, env):
        """Select action using epsilon-greedy policy with hold strategy"""
        state = env.get_state()
        mask = env.get_valid_actions()
        
        valid_indices = np.where(mask > 0)[0]
        if len(valid_indices) == 0:
            return 0
        
        # Strategic hold decision after learning basics
        if (env.held_piece and env.can_hold and self.steps > 2000):
            current_value = self._quick_evaluate_piece(env, env.cur_piece)
            held_value = self._quick_evaluate_piece(env, env.held_piece)
            
            hold_action = len(ALL_PLACEMENTS)
            if (hold_action in valid_indices and 
                held_value > current_value + 50):
                if random.random() < 0.3:  # 30% chance to use strategic hold
                    return hold_action
        
        # Epsilon-greedy action selection
        if random.random() < self.get_epsilon():
            # Exploration with hold bias
            if (len(ALL_PLACEMENTS) in valid_indices and 
                random.random() < 0.15):  # 15% of random actions are holds
                return len(ALL_PLACEMENTS)
            return random.choice(valid_indices)
        
        return self._get_best_action(state, mask)
    
    def _quick_evaluate_piece(self, env, piece_name):
        """Quick heuristic evaluation of piece value"""
        if not piece_name:
            return 0
        
        best_value = -1000
        valid_placements = get_valid_placements(env.board, piece_name)
        
        # Check top 3 placements for speed
        for action_idx in valid_placements[:3]:
            action = ALL_PLACEMENTS[action_idx]
            shape = PIECES[piece_name][action.rotation]
            y = hard_drop(env.board, shape, action.x)
            
            if y is not None and y >= 0:
                test_board, lines = place_and_clear(env.board, shape, action.x, y)
                value = lines * 200 - y * 5  # Prioritize line clears, penalize high placements
                best_value = max(best_value, value)
        
        return best_value

    def _get_best_action(self, state, mask):
        """Get best action from Q-network"""
        # Convert mask to tensor
        if isinstance(mask, np.ndarray):
            mask_tensor = torch.FloatTensor(mask).unsqueeze(0).to(self.device)
        else:
            mask_tensor = mask.unsqueeze(0) if mask.dim() == 1 else mask
        
        # Check for valid actions
        valid_indices = torch.where(mask_tensor.squeeze() > 0)[0]
        if len(valid_indices) == 0:
            print("🚨 EMERGENCY: No valid actions in mask!")
            return 0
        
        try:
            # Get state tensors
            board = torch.FloatTensor(state["board"]).unsqueeze(0).to(self.device)
            cur_piece = torch.FloatTensor(state["cur_piece"]).unsqueeze(0).to(self.device)
            next_piece = torch.FloatTensor(state["next_piece"]).unsqueeze(0).to(self.device)
            held_piece = torch.FloatTensor(state["held_piece"]).unsqueeze(0).to(self.device)
            can_hold = torch.FloatTensor([state["can_hold"]]).unsqueeze(0).to(self.device)
            future_pieces = torch.FloatTensor(state["future_pieces"]).unsqueeze(0).to(self.device)
            
            # Board features
            board_features = analyze_board(state["board"])
            board_feat_tensor = torch.FloatTensor(board_features).unsqueeze(0).to(self.device)
            
            # Forward pass
            with torch.no_grad():
                q_values = self.q_net(board, cur_piece, next_piece, held_piece, can_hold, 
                                    future_pieces, board_feat_tensor, mask_tensor)
            
            # Get best valid action
            valid_q_values = q_values.squeeze()[valid_indices]
            best_valid_idx = valid_indices[valid_q_values.argmax()]
            action = best_valid_idx.item()
            
            # Verify action validity
            if mask_tensor.squeeze()[action] <= 0:
                print(f"🚨 WARNING: Selected invalid action {action}!")
                action = valid_indices[0].item()
            
            return action
            
        except Exception as e:
            print(f"🚨 ERROR in _get_best_action: {e}")
            return valid_indices[0].item() if len(valid_indices) > 0 else 0

    def store_transition(self, state, action, reward, next_state, done, mask, next_mask):
        """Store transition in replay buffer"""
        self.buffer.push(state, action, reward, next_state, done, mask, next_mask)

    def train(self, batch_size=128):
        """Train the Q-network with mixed precision"""
        if len(self.buffer) < batch_size:
            return None
                    
        self.steps += 1
        batch = self.buffer.sample(batch_size)
        
        # Convert batch to tensors
        boards = torch.tensor(np.stack([s["board"] for s in batch.state]), dtype=torch.float32, device=self.device)
        cur_pieces = torch.tensor(np.stack([s["cur_piece"] for s in batch.state]), dtype=torch.float32, device=self.device)
        next_pieces = torch.tensor(np.stack([s["next_piece"] for s in batch.state]), dtype=torch.float32, device=self.device)
        held_pieces = torch.tensor(np.stack([s["held_piece"] for s in batch.state]), dtype=torch.float32, device=self.device)
        can_holds = torch.tensor([[s["can_hold"]] for s in batch.state], dtype=torch.float32, device=self.device)
        future_pieces = torch.tensor(np.stack([s["future_pieces"] for s in batch.state]), dtype=torch.float32, device=self.device)
        
        # Analyze boards
        board_features = torch.tensor(np.stack([analyze_board(s["board"]) for s in batch.state]), dtype=torch.float32, device=self.device)
        next_board_features = torch.tensor(np.stack([analyze_board(s["board"]) for s in batch.next_state]), dtype=torch.float32, device=self.device)
        
        actions = torch.tensor(batch.action, dtype=torch.long, device=self.device)
        rewards = torch.tensor(batch.reward, dtype=torch.float32, device=self.device)
        dones = torch.tensor(batch.done, dtype=torch.bool, device=self.device)
        masks = torch.tensor(np.stack(batch.mask), dtype=torch.float32, device=self.device)
        
        # Next state tensors
        next_boards = torch.tensor(np.stack([s["board"] for s in batch.next_state]), dtype=torch.float32, device=self.device)
        next_cur_pieces = torch.tensor(np.stack([s["cur_piece"] for s in batch.next_state]), dtype=torch.float32, device=self.device)
        next_next_pieces = torch.tensor(np.stack([s["next_piece"] for s in batch.next_state]), dtype=torch.float32, device=self.device)
        next_held_pieces = torch.tensor(np.stack([s["held_piece"] for s in batch.next_state]), dtype=torch.float32, device=self.device)
        next_can_holds = torch.tensor([[s["can_hold"]] for s in batch.next_state], dtype=torch.float32, device=self.device)
        next_future_pieces = torch.tensor(np.stack([s["future_pieces"] for s in batch.next_state]), dtype=torch.float32, device=self.device)
        next_masks = torch.tensor(np.stack(batch.next_mask), dtype=torch.float32, device=self.device)

        # FIXED: Proper mixed precision implementation
        if self.use_amp:
            # Current Q values with autocast
            with autocast('cuda'):
                current_q = self.q_net(boards, cur_pieces, next_pieces, held_pieces, can_holds, 
                                    future_pieces, board_features, masks)
                current_q = current_q.gather(1, actions.unsqueeze(1)).squeeze(1)
            
            # Next Q values (Double DQN) - Keep in torch.no_grad() but outside autocast
            with torch.no_grad():
                with autocast('cuda'):
                    # Use online network to select actions
                    next_q_online = self.q_net(next_boards, next_cur_pieces, next_next_pieces, 
                                            next_held_pieces, next_can_holds, next_future_pieces, 
                                            next_board_features, next_masks)
                    next_actions = next_q_online.argmax(1)
                    
                    # Use target network to evaluate actions
                    next_q_target = self.target_net(next_boards, next_cur_pieces, next_next_pieces,
                                                next_held_pieces, next_can_holds, next_future_pieces,
                                                next_board_features, next_masks)
                    next_q_values = next_q_target.gather(1, next_actions.unsqueeze(1)).squeeze(1)
                
                target_q = rewards + (self.gamma * next_q_values * ~dones)
            
            # Loss calculation with autocast
            with autocast('cuda'):
                loss = nn.functional.mse_loss(current_q, target_q)
            
            # Optimization with proper scaling
            self.optimizer.zero_grad()
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.q_net.parameters(), 1.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            
        else:
            # Standard precision fallback
            current_q = self.q_net(boards, cur_pieces, next_pieces, held_pieces, can_holds, 
                                future_pieces, board_features, masks)
            current_q = current_q.gather(1, actions.unsqueeze(1)).squeeze(1)
            
            with torch.no_grad():
                next_q_online = self.q_net(next_boards, next_cur_pieces, next_next_pieces, 
                                        next_held_pieces, next_can_holds, next_future_pieces, 
                                        next_board_features, next_masks)
                next_actions = next_q_online.argmax(1)
                
                next_q_target = self.target_net(next_boards, next_cur_pieces, next_next_pieces,
                                            next_held_pieces, next_can_holds, next_future_pieces,
                                            next_board_features, next_masks)
                next_q_values = next_q_target.gather(1, next_actions.unsqueeze(1)).squeeze(1)
                
                target_q = rewards + (self.gamma * next_q_values * ~dones)
            
            loss = nn.functional.mse_loss(current_q, target_q)
            
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.q_net.parameters(), 1.0)
            self.optimizer.step()
        
        return loss.item()
    
    def update_target(self):
        """Update target network"""
        self.target_net.load_state_dict(self.q_net.state_dict())

    def save(self, path, episode=None, metrics=None):
        """Save agent state"""
        save_dict = {
            'q_net': self.q_net.state_dict(),
            'target_net': self.target_net.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'steps': self.steps,
            'hyperparams': {
                'gamma': self.gamma,
                'eps_start': self.eps_start,
                'eps_end': self.eps_end,
                'eps_decay': self.eps_decay,
                'learning_rate': self.optimizer.param_groups[0]['lr']
            }
        }
        
        # Save scaler state if using mixed precision
        if self.scaler is not None:
            save_dict['scaler'] = self.scaler.state_dict()
        
        if episode is not None:
            save_dict['episode'] = episode
        if metrics is not None:
            save_dict['metrics'] = metrics
            
        save_dict['random_states'] = {
            'python': random.getstate(),
            'torch': torch.get_rng_state().cpu().numpy().tolist(),
        }
        
        torch.save(save_dict, path)

    def load(self, path, reset_epsilon=False):
        """Load agent state"""
        checkpoint = torch.load(path, map_location=self.device)
        
        # Load network states
        self.q_net.load_state_dict(checkpoint['q_net'])
        self.target_net.load_state_dict(checkpoint['target_net'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        
        # Load scaler state if it exists
        if 'scaler' in checkpoint and self.scaler is not None:
            self.scaler.load_state_dict(checkpoint['scaler'])
        
        # Handle epsilon schedule
        if reset_epsilon:
            print("Resetting epsilon schedule for continued exploration")
            self.steps = 0
        else:
            self.steps = checkpoint.get('steps', 0)
        
        # Restore hyperparameters
        if 'hyperparams' in checkpoint and not reset_epsilon:
            hp = checkpoint['hyperparams']
            self.gamma = hp.get('gamma', self.gamma)
            self.eps_start = hp.get('eps_start', self.eps_start)
            self.eps_end = hp.get('eps_end', self.eps_end)
            self.eps_decay = hp.get('eps_decay', self.eps_decay)
        
        # Restore RNG states
        if 'random_states' in checkpoint and not reset_epsilon:
            try:
                random.setstate(checkpoint['random_states']['python'])
                torch.set_rng_state(torch.tensor(checkpoint['random_states']['torch']))
            except Exception as e:
                print(f"Warning: Could not restore RNG states: {e}")
        
        return {
            'episode': checkpoint.get('episode', 0),
            'metrics': checkpoint.get('metrics', {}),
            'steps': self.steps,
            'epsilon_reset': reset_epsilon
        }

# ============================== UTILITY FUNCTIONS ===============================

def find_latest_checkpoint(checkpoint_dir="checkpoints", prefix="placement_tetris_ep"):
    """Find the most recent checkpoint file"""
    if not os.path.exists(checkpoint_dir):
        return None
    
    checkpoint_files = [f for f in os.listdir(checkpoint_dir) 
                       if f.startswith(prefix) and f.endswith('.pth')]
    if not checkpoint_files:
        return None
    
    episodes = []
    for filename in checkpoint_files:
        try:
            episode_str = filename.replace(prefix, "").replace(".pth", "")
            episodes.append((int(episode_str), filename))
        except ValueError:
            continue
    
    if episodes:
        latest_episode, latest_file = max(episodes)
        return os.path.join(checkpoint_dir, latest_file), latest_episode
    
    return None



def evaluate_agent(agent, episodes=10):
    """Evaluate agent performance"""
    total_rewards = []
    total_lines = []
    total_pieces = []
    
    # Temporarily disable exploration
    original_epsilon = agent.get_epsilon
    agent.get_epsilon = lambda: 0.0
    
    for _ in range(episodes):
        env = TetrisEnv(seed=random.randint(0, 9999))
        state = env.reset()
        episode_reward = 0
        step = 0
        
        while not env.done and step < 10000:
            mask = env.get_valid_actions()
            action = agent._get_best_action(state, mask)
            state, reward, done, info = env.step(action)
            episode_reward += reward
            step += 1
        
        total_rewards.append(episode_reward)
        total_lines.append(info.get("total_lines", 0))
        total_pieces.append(info.get("total_pieces", 0))
    
    # Restore exploration
    agent.get_epsilon = original_epsilon
    
    return np.mean(total_rewards), np.mean(total_lines), np.mean(total_pieces)


# ============================== TRAINING FUNCTION ===============================

def train_placement_tetris(episodes=25000, save_every=2500, eval_every=1000, resume=True, reset_epsilon=False):
    """IMPROVED training with better hyperparameters"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🚀 IMPROVED TRAINING SETUP")
    print(f"Using device: {device}")
    print(f"Total placement actions: {len(ALL_PLACEMENTS) + 1} (including HOLD)")
    
    env = TetrisEnv(seed=42)
    
    # CORRECTED HYPERPARAMETERS FOR BETTER PERFORMANCE
    agent = PlacementDQNAgent(
        n_actions=len(ALL_PLACEMENTS) + 1, 
        device=device,
        lr=1e-4,           # Higher learning rate
        eps_start=0.8,     # Much more exploration
        eps_end=0.1,       # Higher final exploration
        eps_decay=40000,   # Longer exploration period
        gamma=0.995        # Higher gamma for long-term planning
    )
    
    # Initialize tracking
    episode_rewards = []
    episode_lines = []
    episode_pieces = []
    start_episode = 1
    
    # OPTIONAL: Load checkpoint if resuming
    if resume and os.path.exists("checkpoints"):
        result = find_latest_checkpoint()
        if result:
            checkpoint_path, latest_ep = result
            print(f"Loading checkpoint: {checkpoint_path}")
            
            try:
                checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
                
                # Load agent state
                agent.q_net.load_state_dict(checkpoint['q_net'])
                agent.target_net.load_state_dict(checkpoint['target_net'])
                agent.optimizer.load_state_dict(checkpoint['optimizer'])
                
                # FIX: Handle epsilon based on parameter
                if reset_epsilon:
                    agent.steps = 0  # Reset epsilon schedule
                    print("🔄 EPSILON RESET for better exploration!")
                else:
                    agent.steps = checkpoint.get('steps', 0)  # Keep original epsilon
                    print(f"✅ Epsilon preserved: {agent.get_epsilon():.3f}")
                
                # Restore training data
                if 'episode' in checkpoint:
                    start_episode = checkpoint['episode'] + 1
                    print(f"✅ Resumed from episode {start_episode}")
                
                if 'metrics' in checkpoint:
                    metrics = checkpoint['metrics']
                    episode_rewards = metrics.get('episode_rewards', [])
                    episode_lines = metrics.get('episode_lines', [])
                    episode_pieces = metrics.get('episode_pieces', [])
                    print(f"✅ Loaded {len(episode_rewards)} episodes of history")
                
                print(f"✅ Current epsilon: {agent.get_epsilon():.3f}")
                
            except Exception as e:
                print(f"❌ Failed to load checkpoint: {e}")
                print("Starting fresh...")
                start_episode = 1
    
    # Enhanced settings
    batch_size = 64  # Smaller batches for more frequent updates
    
    print("🎯 TRAINING TARGETS:")
    print("  Episode 5000: 0.5+ lines/game")
    print("  Episode 10000: 1.0+ lines/game") 
    print("  Episode 20000: 2.0+ lines/game")
    print("  Episode 30000: 3.0+ lines/game")
    print()
    print("Training started...")
    
    for episode in range(start_episode, episodes + 1):
        env.current_episode = episode
        state = env.reset()
        total_reward = 0
        step = 0
        
        while not env.done and step < 500:  # Shorter episodes to prevent stalling
            mask = env.get_valid_actions()
            
            if np.sum(mask) == 0:
                break
            
            action = agent.select_action(env)
            next_state, reward, done, info = env.step(action)
            
            # Store meaningful transitions
            if not done or reward > -50:
                agent.store_transition(state, action, reward, next_state, done, mask, env.get_valid_actions())
            
            # More frequent training
            if len(agent.buffer) > 2000:
                agent.train(batch_size=batch_size)
            
            state = next_state
            total_reward += reward
            step += 1
            
            # Early termination for very poor performance
            if total_reward < -300:
                break
        
        # Update tracking
        episode_rewards.append(total_reward)
        episode_lines.append(info.get("total_lines", 0))
        episode_pieces.append(info.get("total_pieces", 0))


        #----------------------------------------------------------
        # Add this around episode 5000-5100 in your current training
        if episode == 5100:  # Right after your 5K checkpoint
            print("🚀 APPLYING PERFORMANCE BOOSTS")
            
            # Boost learning rate
            for param_group in agent.optimizer.param_groups:
                param_group['lr'] = 2e-4
            
            # Reset exploration 
            agent.steps = max(0, agent.steps - 20000)
            
            print(f"New LR: {agent.optimizer.param_groups[0]['lr']}")
            print(f"New epsilon: {agent.get_epsilon():.3f}")


        # Add this around line where you have "if episode % 100 == 0:" or similar
        if episode == 10001:
            print("🚀 APPLYING MODERATE ACCELERATION AT EPISODE 10000")
            
            # Boost learning rate moderately  
            for param_group in agent.optimizer.param_groups:
                param_group['lr'] = 3e-4  # 50% increase from 2e-4
            
            # Small epsilon boost for more exploration
            agent.steps = max(0, agent.steps - 5000)
            
            print(f"New LR: {agent.optimizer.param_groups[0]['lr']}")
            print(f"New epsilon: {agent.get_epsilon():.3f}")
                
        #----------------------------------------------------------

        # Add this right after loading checkpoint in your training function
        if start_episode >= 10001:  # Use start_episode, and correct threshold
            # Restore the boosted learning rate
            for param_group in agent.optimizer.param_groups:
                param_group['lr'] = 3e-4

        """if episode == start_episode:  # First episode after resume
            print(f"🔍 Verification - Current LR: {agent.optimizer.param_groups[0]['lr']}")
            if agent.optimizer.param_groups[0]['lr'] == 3e-4:
                print("✅ LR boost successfully restored!")
            else:
                print("❌ LR boost failed - still at default rate!")"""

        #----------------------------------------------------------


        # More frequent target updates for faster learning
        if episode % 250 == 0:
            agent.update_target()
        
        # Enhanced progress reporting
        if episode % 100 == 0:
            avg_reward = np.mean(episode_rewards[-100:])
            avg_lines = np.mean(episode_lines[-100:])
            avg_pieces = np.mean(episode_pieces[-100:])
            efficiency = avg_lines / max(avg_pieces, 1) * 100
            
            
            print(f"Episode {episode:5d} | Reward: {avg_reward:6.1f} | Lines: {avg_lines:4.1f} | Pieces: {avg_pieces:4.1f}")
            print(f"  Epsilon: {agent.get_epsilon():.3f} | Efficiency: {efficiency:.1f}% | Buffer: {len(agent.buffer)}")
            
            # Progress assessment
            if episode >= 5000:
                if avg_lines < 0.3:
                    print("  ⚠️  WARNING: Very low line clearing")
                    if episode > 10000:
                        print("  💡 SUGGESTION: Consider restarting with different seed")
                elif avg_lines < 0.5:
                    print("  📈 SLOW PROGRESS: Learning basics")
                elif avg_lines < 1.0:
                    print("  ✅ GOOD PROGRESS: Developing strategy") 
                elif avg_lines < 2.0:
                    print("  🚀 EXCELLENT: Advanced play")
                else:
                    print("  🏆 MASTER LEVEL: Expert performance")
            
            print()
        
        # Evaluation
        if episode % eval_every == 0:
            eval_reward, eval_lines, eval_pieces = evaluate_agent(agent, episodes=20)
            print(f"🔍 EVAL - Reward: {eval_reward:.1f}, Lines: {eval_lines:.1f}, Pieces: {eval_pieces:.1f}")
            
            if not hasattr(agent, 'best_eval_lines'):
                agent.best_eval_lines = 0

            if eval_lines > agent.best_eval_lines:
                agent.best_eval_lines = eval_lines
                
                # IMMEDIATELY save the best model
                agent.save(f"checkpoints/BEST_tetris_{eval_lines:.1f}lines_ep{episode}.pth")
                print(f"🏆 NEW BEST SAVED: {eval_lines:.1f} lines")

        
        # Save checkpoints
        if episode % save_every == 0:
            os.makedirs("checkpoints", exist_ok=True)
            checkpoint_path = f"checkpoints/placement_tetris_ep{episode}.pth"
            agent.save(checkpoint_path, 
                      episode=episode, 
                      metrics={'episode_rewards': episode_rewards, 
                              'episode_lines': episode_lines, 
                              'episode_pieces': episode_pieces})
            print(f"💾 Model saved: {checkpoint_path}")

    
    # Calculate final performance
    final_rewards = episode_rewards[-1000:] if len(episode_rewards) >= 1000 else episode_rewards
    final_lines = episode_lines[-1000:] if len(episode_lines) >= 1000 else episode_lines
    
    print(f"Final average reward: {np.mean(final_rewards):.2f}")
    print(f"Final average lines: {np.mean(final_lines):.1f}")
    
    # Final evaluation
    if len(episode_rewards) > 100:  # Only if we actually trained
        final_reward, final_lines_eval, final_pieces = evaluate_agent(agent, episodes=100)
        print(f"Final evaluation over 100 games:")
        print(f"  Average reward: {final_reward:.2f}")
        print(f"  Average lines cleared: {final_lines_eval:.1f}")
        print(f"  Average pieces placed: {final_pieces:.1f}")
    
    return agent, episode_rewards, episode_lines

# ============================== MAIN EXECUTION ==================================

if __name__ == "__main__":
    print("Training Placement-Based Tetris DQN")
    print("=" * 60)
    
    agent, rewards, lines = train_placement_tetris(
        episodes=75000,
        save_every=2500,
        eval_every=1000,
        resume=True,
        reset_epsilon=False
    )
    
    print("\nTraining completed!")
    print(f"Final average reward: {np.mean(rewards[-1000:]):.2f}")
    print(f"Final average lines: {np.mean(lines[-1000:]):.1f}")
    
    # Final evaluation
    final_reward, final_lines, final_pieces = evaluate_agent(agent, episodes=100)
    print(f"Final evaluation over 100 games:")
    print(f"  Average reward: {final_reward:.2f}")
    print(f"  Average lines cleared: {final_lines:.1f}")
    print(f"  Average pieces placed: {final_pieces:.1f}")