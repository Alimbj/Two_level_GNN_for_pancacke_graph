# Two_level_GNN_for_pancacke_graph
# Neural Pancake Sorting via Reinforcement Learning

Deep reinforcement learning approach to solving the pancake sorting problem. Compares Transformer and Dual-stream GNN encoders with multi-hop MPNN neighbor aggregation.

## Problem Statement

Given a stack of `n` pancakes of distinct sizes, sort them using only prefix reversals (flipping the top `k` pancakes). The state space grows as `n!`, making this a challenging combinatorial optimization problem.

## Architecture

The codebase implements two encoder architectures, both using the same multi-hop MPNN neighbor aggregator:

### Transformer Encoder + MPNN
- Value and position embeddings
- Transformer encoder with 2 layers
- Multi-hop MPNN for neighbor context
- Value head (distance prediction) + Policy head (action logits)

### Dual-stream GNN Encoder + MPNN
- Two parallel GATv2 streams:
  - Value stream: edges between value-adjacent pancakes
  - Position stream: edges between position-adjacent pancakes
- Self-loop edge type for GATv2
- Readout: mean + max pooling + special node features
- Multi-hop MPNN for neighbor context
- Value head + Policy head

### Multi-hop MPNN Neighbor Aggregator
Both encoders use the same MPNN component that:
- Expands a sampled frontier of neighbor states over multiple hops
- Aggregates embeddings back to the root state via learned message-passing
- Uses action embeddings and hop embeddings as edge features
- Memory-bounded with configurable frontier size limit

## Key Components

### Training Pipeline
1. **Curriculum Sampling**: Generate states at increasing distances from goal
   - Strategies: random, advanced_random (non-backtracking), deep_gap (gap-ascent), hybrid, mixed
   - Progressive difficulty: starts with short trajectories, increases to `max_walk_length`

2. **Bellman Targets**: Compute value targets using target network
   - `V(s) = 1 + γ * mellowmin_a V(s')`
   - Mellowmin provides smoothed minimum for stability

3. **Replay Buffer**: Source-weighted prioritized experience replay
   - Stores states, targets, confidence, priorities, source labels
   - Different data sources have different sampling weights
   - Ring buffer with in-batch deduplication

4. **Gradient Step**: Train value and policy heads
   - Value loss: smooth L1 on predicted vs target values
   - Policy loss: KL divergence to softmax over Q-values (optional)

5. **Target Network Update**: EMA (exponential moving average)

6. **Evaluation**: Periodic beam search on test states

### Neural Beam Search
- Batched vectorized beam search across multiple test states
- Configurable beam width and max steps
- Path reconstruction with parent tracking
- Independent path verification (simulates flips from scratch)

## Usage

```python
from pancake_sorting import TrainConfig, MPNNConfig, PancakeRLModel, train_model

# Training configuration
config = TrainConfig(
    n=100,                        # Problem size
    d_model=256,                  # Embedding dimension
    iterations=10000,             # Training iterations
    batch_size=256,               # Batch size
    max_walk_length=115,          # Maximum trajectory length in curriculum
    replay_capacity=900_000,      # Replay buffer size
    sampling_strategy="mixed",    # Curriculum strategy
    train_use_neighbors=True,     # Use MPNN during training
)

# MPNN configuration
mpnn_config = MPNNConfig(
    max_neighbors_per_hop=75,     # Max neighbors per hop
    num_hops=2,                   # Number of hops
    max_frontier_states=100000,   # Memory limit for frontier
)

# Create and train model
model = PancakeRLModel(
    n=config.n,
    d_model=config.d_model,
    encoder_type="value_graph",   # or "transformer"
    mpnn_config=mpnn_config,
)

results = train_model(
    model, 
    config, 
    checkpoint_path="checkpoint.pt",
    save_every=1200
)
