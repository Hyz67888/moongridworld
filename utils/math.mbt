///|
/// Find the index of the maximum value in a double array.
/// If multiple indices share the maximum, returns the first one.
pub fn argmax(arr : Array[Double]) -> Int {
  if arr.length() == 0 {
    return -1
  }
  let mut best_idx = 0
  let mut best_val = arr[0]
  for i = 1; i < arr.length(); i = i + 1 {
    if arr[i] > best_val {
      best_val = arr[i]
      best_idx = i
    }
  }
  best_idx
}

///|
/// Find the index of the maximum value using tie-breaking with RNG.
pub fn argmax_random_tie(arr : Array[Double], rng : RNG) -> Int {
  if arr.length() == 0 {
    return -1
  }
  let mut best_val = arr[0]
  let candidates = [0]
  for i = 1; i < arr.length(); i = i + 1 {
    if arr[i] > best_val + 1.0e-9 {
      best_val = arr[i]
      candidates.clear()
      candidates.push(i)
    } else if (arr[i] - best_val).abs() <= 1.0e-9 {
      candidates.push(i)
    }
  }
  if candidates.length() == 1 {
    candidates[0]
  } else {
    candidates[rng.int(candidates.length())]
  }
}

///|
/// Calculate the arithmetic mean of an array of doubles.
pub fn mean(arr : Array[Double]) -> Double {
  if arr.length() == 0 {
    return 0.0
  }
  let mut sum = 0.0
  for x in arr {
    sum = sum + x
  }
  sum / arr.length().to_double()
}

///|
/// Calculate standard deviation of an array of doubles.
pub fn std_dev(arr : Array[Double]) -> Double {
  let len = arr.length()
  if len <= 1 {
    return 0.0
  }
  let m = mean(arr)
  let mut sum_sq = 0.0
  for x in arr {
    let diff = x - m
    sum_sq = sum_sq + diff * diff
  }
  (sum_sq / (len - 1).to_double()).sqrt()
}

///|
/// Compute the moving average of an array with a window size `w`.
pub fn moving_average(arr : Array[Double], window : Int) -> Array[Double] {
  if window <= 0 || arr.length() == 0 {
    return []
  }
  let result = []
  let mut sum = 0.0
  for i = 0; i < arr.length(); i = i + 1 {
    sum = sum + arr[i]
    if i >= window {
      sum = sum - arr[i - window]
      result.push(sum / window.to_double())
    } else {
      result.push(sum / (i + 1).to_double())
    }
  }
  result
}

///|
/// Manhattan distance between two 2D grid coordinates `(r1, c1)` and `(r2, c2)`.
pub fn manhattan_distance(r1 : Int, c1 : Int, r2 : Int, c2 : Int) -> Int {
  (r1 - r2).abs() + (c1 - c2).abs()
}

///|
/// Calculate L2 norm (Euclidean norm) of a double array vector.
pub fn l2_norm(arr : Array[Double]) -> Double {
  let mut sum_sq = 0.0
  for x in arr {
    sum_sq = sum_sq + x * x
  }
  sum_sq.sqrt()
}

///|
/// Calculate cosine similarity between two vectors. Returns 0.0 if dimensions mismatch or norms are zero.
pub fn cosine_similarity(v1 : Array[Double], v2 : Array[Double]) -> Double {
  if v1.length() != v2.length() || v1.length() == 0 {
    return 0.0
  }
  let mut dot = 0.0
  for i = 0; i < v1.length(); i = i + 1 {
    dot = dot + v1[i] * v2[i]
  }
  let norm1 = l2_norm(v1)
  let norm2 = l2_norm(v2)
  if norm1 < 1.0e-12 || norm2 < 1.0e-12 {
    0.0
  } else {
    dot / (norm1 * norm2)
  }
}
