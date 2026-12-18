import jax
import jax.numpy as jnp

@jax.jit(static_argnames=('L',))
def _pad_and_mask(
    tokens: jax.Array,
    lengths: jax.Array,
    L: int,
    pad_id: int
) -> dict[str, jax.Array]: 
    start_offsets = jnp.cumsum(lengths) - lengths 
    positions = jnp.arange(L)
    indices = start_offsets[:, None] + positions[None, :] 
    gathered = tokens[indices] 
    mask = positions[None, :] < lengths[:, None]
    padded_tokens = jnp.where(mask, gathered, pad_id).astype(jnp.int32) 
    return {"tokens":padded_tokens, "mask":mask}

def pad_to_bucket(tokens: jax.Array, lengths: jax.Array, buckets: list[int], pad_id: int) -> dict:
    """
    Returns a dict with tokens, an int32 JAX array of shape (B, L), and mask, a bool JAX array of shape (B, L).
    """
    max_length = int(jnp.max(lengths))
    L = min(b for b in buckets if b >= max_length)

    return _pad_and_mask(tokens, lengths, L, pad_id)
    
