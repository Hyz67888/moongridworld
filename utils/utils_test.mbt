test "RNG determinism" {
  let rng1 = RNG::new(42UL)
  let rng2 = RNG::new(42UL)
  for _ in 0..<20 {
    assert_eq(rng1.next_uint(), rng2.next_uint())
  }
}

test "RNG range and distribution check" {
  let rng = RNG::new(12345UL)
  for _ in 0..<100 {
    let val = rng.range(-5, 5)
    assert_true(val >= -5 && val <= 5)
    let d = rng.double()
    assert_true(d >= 0.0 && d < 1.0)
  }
}

test "RNG choice_weighted" {
  let rng = RNG::new(999UL)
  let weights = [0.1, 0.8, 0.1]
  let counts = [0, 0, 0]
  for _ in 0..<500 {
    let idx = rng.choice_weighted(weights)
    counts[idx] = counts[idx] + 1
  }
  // The second element should be chosen far more often than the first or third
  assert_true(counts[1] > counts[0] && counts[1] > counts[2])
}

test "math argmax and argmax_random_tie" {
  let arr = [1.0, 3.5, 2.0, 3.5]
  assert_eq(argmax(arr), 1) // first occurrence
  let rng = RNG::new(101UL)
  let mut saw_1 = false
  let mut saw_3 = false
  for _ in 0..<50 {
    let idx = argmax_random_tie(arr, rng)
    if idx == 1 {
      saw_1 = true
    }
    if idx == 3 {
      saw_3 = true
    }
  }
  assert_true(saw_1 && saw_3)
}

test "math statistical functions" {
  let arr = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]
  assert_eq(mean(arr), 5.0)
  assert_eq(manhattan_distance(0, 0, 3, 4), 7)
}
