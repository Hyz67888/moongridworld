///|
/// PCG32 deterministic random number generator for reproducible reinforcement learning simulations.
pub(all) struct RNG {
  mut state : UInt64
  inc : UInt64
}

///|
/// Create a new RNG with a given seed.
pub fn RNG::new(seed : UInt64) -> RNG {
  let rng = { state: 0UL, inc: 1442695040888963407UL }
  rng.state = rng.state + seed
  let _ = rng.next_uint()
  rng
}

///|
/// Reseed an existing RNG instance.
pub fn RNG::reseed(self : RNG, seed : UInt64) -> Unit {
  self.state = seed
  let _ = self.next_uint()
}

///|
/// Generate next 32-bit unsigned integer.
pub fn RNG::next_uint(self : RNG) -> UInt {
  let old_state = self.state
  self.state = old_state * 6364136223846793005UL + self.inc
  let xorshifted = (((old_state >> 18) ^ old_state) >> 27).to_uint()
  let rot = (old_state >> 59).to_uint()
  (xorshifted >> rot.reinterpret_as_int()) | (xorshifted << ((-rot.reinterpret_as_int()) & 31))
}

///|
/// Generate a random integer in [0, max_val).
pub fn RNG::int(self : RNG, max_val : Int) -> Int {
  if max_val <= 0 {
    return 0
  }
  let umax = max_val.reinterpret_as_uint()
  (self.next_uint() % umax).reinterpret_as_int()
}

///|
/// Generate a random integer in range [min_val, max_val].
pub fn RNG::range(self : RNG, min_val : Int, max_val : Int) -> Int {
  if min_val >= max_val {
    return min_val
  }
  min_val + self.int(max_val - min_val + 1)
}

///|
/// Generate a random floating-point number uniformly in [0.0, 1.0).
pub fn RNG::double(self : RNG) -> Double {
  let u = self.next_uint()
  // Use upper 24 bits for mantissa equivalent
  (u & 0xFFFFFFU).to_double() / 16777216.0
}

///|
/// Return true with probability `p` (where `p` is between 0.0 and 1.0).
pub fn RNG::bernoulli(self : RNG, p : Double) -> Bool {
  if p <= 0.0 {
    false
  } else if p >= 1.0 {
    true
  } else {
    self.double() < p
  }
}

///|
/// Generate a random choice from an array of indices according to discrete probabilities.
pub fn RNG::choice_weighted(self : RNG, weights : Array[Double]) -> Int {
  let mut sum = 0.0
  for w in weights {
    sum = sum + w
  }
  if sum <= 0.0 || weights.length() == 0 {
    return 0
  }
  let target = self.double() * sum
  let mut accum = 0.0
  for i = 0; i < weights.length(); i = i + 1 {
    accum = accum + weights[i]
    if target <= accum {
      return i
    }
  }
  weights.length() - 1
}

///|
/// Randomly shuffle an array in place using Fisher-Yates algorithm.
pub fn[T] RNG::shuffle(self : RNG, arr : Array[T]) -> Unit {
  let len = arr.length()
  if len <= 1 {
    return
  }
  for i = len - 1; i > 0; i = i - 1 {
    let j = self.int(i + 1)
    let temp = arr[i]
    arr[i] = arr[j]
    arr[j] = temp
  }
}
