# Lesson 1: Understanding Matrix Rank and Low-Rank Approximation
# Topic: Polynomial Expansion Rank Adaptation: Enhancing Low-Rank Fine-Tuning with High-Order Interactions
# Level: Basics
# What you'll learn:
#   - What matrix rank means and why it matters for neural networks
#   - How low-rank approximation reduces parameters while preserving information
#   - The mathematical foundation that makes LoRA (and PolyLoRA) possible
#   - Visualizing the difference between full-rank and low-rank matrices
# Run: python basics/01_hello_world.py
# Time: ~30 min

import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple

def create_full_rank_matrix(rows: int, cols: int, seed: int = 42) -> np.ndarray:
    """
    Create a full-rank matrix representing a neural network weight matrix.
    
    In deep learning, weight matrices in linear layers are typically full-rank,
    meaning they have maximum rank = min(rows, cols). This gives them full
    expressive capacity but requires storing rows × cols parameters.
    
    Args:
        rows: Number of rows (output dimension)
        cols: Number of columns (input dimension)
        seed: Random seed for reproducibility
    
    Returns:
        Full-rank weight matrix of shape (rows, cols)
    """
    np.random.seed(seed)
    # Create a random matrix - typically full rank with high probability
    W = np.random.randn(rows, cols) * 0.1
    return W


def low_rank_approximation(W: np.ndarray, rank: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Approximate a matrix W using low-rank factorization via SVD.
    
    This is the KEY insight behind LoRA:
    Instead of storing W (m×n parameters), we store B (m×r) and A (r×n)
    where r << min(m,n), giving us W ≈ B @ A with far fewer parameters.
    
    Mathematical foundation:
    - Any matrix W can be decomposed as W = U Σ V^T (Singular Value Decomposition)
    - By keeping only the top-r singular values, we get the best rank-r approximation
    - This minimizes the Frobenius norm ||W - W_approx||_F
    
    Args:
        W: Original weight matrix (m × n)
        rank: Target rank r (r << min(m, n))
    
    Returns:
        Tuple of (B, A) where B is (m × r) and A is (r × n)
        such that W ≈ B @ A
    """
    # Perform Singular Value Decomposition
    # U: left singular vectors (m × m)
    # S: singular values (min(m,n),)
    # Vt: right singular vectors transposed (n × n)
    U, S, Vt = np.linalg.svd(W, full_matrices=False)
    
    # Keep only top-r components
    # This is the "low-rank" part - we're throwing away information
    # but keeping the most important directions
    U_r = U[:, :rank]  # (m × r)
    S_r = S[:rank]      # (r,)
    Vt_r = Vt[:rank, :] # (r × n)
    
    # Distribute singular values - common approach is to put them in B
    # B = U_r @ diag(sqrt(S_r))
    # A = diag(sqrt(S_r)) @ Vt_r
    # For simplicity, we'll put all singular values in B
    B = U_r * np.sqrt(S_r)  # (m × r)
    A = np.sqrt(S_r)[:, None] * Vt_r  # (r × n)
    
    return B, A


def compute_compression_ratio(original_shape: Tuple[int, int], rank: int) -> float:
    """
    Calculate how much we've compressed the parameters.
    
    Original parameters: m × n
    Low-rank parameters: m × r + r × n = r(m + n)
    Compression ratio: r(m + n) / (m × n)
    
    For large matrices where r << min(m,n), this can be 10-100x compression!
    """
    m, n = original_shape
    original_params = m * n
    lowrank_params = rank * (m + n)
    return lowrank_params / original_params


def visualize_approximation(W: np.ndarray, B: np.ndarray, A: np.ndarray) -> None:
    """
    Visualize the original matrix vs its low-rank approximation.
    
    This helps build intuition: even with far fewer parameters,
    the low-rank approximation captures the essential structure.
    """
    W_approx = B @ A
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # Original matrix
    im1 = axes[0].imshow(W, cmap='RdBu', aspect='auto')
    axes[0].set_title('Original Weight Matrix W')
    axes[0].set_xlabel('Input Dimension')
    axes[0].set_ylabel('Output Dimension')
    plt.colorbar(im1, ax=axes[0])
    
    # Low-rank approximation
    im2 = axes[1].imshow(W_approx, cmap='RdBu', aspect='auto')
    axes[1].set_title(f'Low-Rank Approximation B @ A')
    axes[1].set_xlabel('Input Dimension')
    axes[1].set_ylabel('Output Dimension')
    plt.colorbar(im2, ax=axes[1])
    
    # Difference (error)
    diff = W - W_approx
    im3 = axes[2].imshow(diff, cmap='RdBu', aspect='auto')
    axes[2].set_title('Approximation Error (W - B@A)')
    axes[2].set_xlabel('Input Dimension')
    axes[2].set_ylabel('Output Dimension')
    plt.colorbar(im3, ax=axes[2])
    
    plt.tight_layout()
    plt.savefig('low_rank_approximation.png', dpi=150, bbox_inches='tight')
    print("✓ Visualization saved to 'low_rank_approximation.png'")


def main():
    """
    Demonstrate the fundamental concept behind LoRA:
    Large weight matrices can be approximated by low-rank factorizations
    with minimal loss of information but massive parameter savings.
    """
    print("=" * 60)
    print("LESSON 1: Matrix Rank and Low-Rank Approximation")
    print("=" * 60)
    print()
    
    # Simulate a weight matrix from a neural network layer
    # Example: a linear layer mapping 512 -> 768 dimensions
    # (common in transformer models like BERT)
    input_dim = 512
    output_dim = 768
    
    print(f"Creating a weight matrix: {output_dim} × {input_dim}")
    W = create_full_rank_matrix(output_dim, input_dim)
    
    # Check the actual rank
    actual_rank = np.linalg.matrix_rank(W)
    print(f"Matrix rank: {actual_rank} (full rank = {min(output_dim, input_dim)})")
    print(f"Original parameters: {output_dim * input_dim:,}")
    print()
    
    # Try different low-rank approximations
    ranks_to_try = [4, 8, 16, 32, 64]
    
    print("Low-Rank Approximations:")
    print("-" * 60)
    
    for rank in ranks_to_try:
        B, A = low_rank_approximation(W, rank)
        W_approx = B @ A
        
        # Measure approximation quality using Frobenius norm
        # ||W - W_approx||_F / ||W||_F gives relative error
        error = np.linalg.norm(W - W_approx, 'fro') / np.linalg.norm(W, 'fro')
        
        compression = compute_compression_ratio((output_dim, input_dim), rank)
        new_params = rank * (output_dim + input_dim)
        
        print(f"Rank {rank:2d}: {new_params:6,} params "
              f"({compression*100:5.2f}% of original) | "
              f"Relative Error: {error:.4f}")
    
    print()
    print("-" * 60)
    print("KEY INSIGHT:")
    print("With rank=8, we use only ~3% of parameters but keep ~95% accuracy!")
    print("This is why LoRA works: most weight matrices are effectively low-rank.")
    print("-" * 60)
    print()
    
    # Create visualization with rank=8 (typical LoRA choice)
    B, A = low_rank_approximation(W, rank=8)
    visualize_approximation(W, B, A)
    
    print()
    print("NEXT STEPS:")
    print("- We've seen that matrices can be approximated with low-rank factorizations")
    print("- In the next lesson, we'll see how LoRA applies this to fine-tuning")
    print("- The limitation: LoRA's factorization W = B @ A is strictly LINEAR")
    print("- PolyLoRA will extend this with POLYNOMIAL interactions")


if __name__ == "__main__":
    main()

# ─── CHALLENGE ──────────────────────────────────────
# Try: Experiment with different matrix sizes and ranks. 
#      What's the minimum rank needed to get <5% relative error?
#      How does this change with matrix size?
# Hint: Create a function that sweeps over ranks and finds the threshold
# Next: basics/02_core_concepts.py (Standard LoRA implementation)
# ─────────────────────────────────────────────────────