import jax
import jax.numpy as jnp

def weighted_histogram(counts: jax.Array, indices: jax.Array, weights: jax.Array) -> jax.Array:
    """
    Returns a new float32 array of shape (K,) holding counts plus every weight added into the bin named by its index, with out-of-range indices ignored.
    """
    # Chỉ giữ lại các index nằm trong khoảng [0, len(counts) - 1]
    valid = (indices >= 0) & (indices < len(counts))
    
    # Index không hợp lệ sẽ được thay bằng weight = 0 (không làm thay đổi counts)
    safe_weights = jnp.where(valid, weights, 0.0)
    
    # Cộng dồn tất cả cùng lúc
    return counts.at[indices].add(safe_weights)