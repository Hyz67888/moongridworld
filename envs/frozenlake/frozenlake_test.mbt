test "FrozenLake deterministic 4x4 traversal" {
  let env = FrozenLakeEnv::new(FrozenLakeConfig::map_4x4(false))
  assert_eq(env.reset(), 0)
  assert_eq(env.action_space().discrete_n(), 4)
  assert_eq(env.observation_space().discrete_n(), 16)

  // Actions: 0: Left, 1: Down, 2: Right, 3: Up
  // Path to goal (3, 3) avoiding holes:
  // (0,0) -> Right(2) -> (0,1) -> Right(2) -> (0,2) -> Down(1) -> (1,2) -> Down(1) -> (2,2) -> Down(1) -> (3,2) -> Right(2) -> (3,3) Goal!
  let _ = env.step(2) // (0,1)
  let _ = env.step(2) // (0,2)
  let _ = env.step(1) // (1,2)
  let _ = env.step(1) // (2,2)
  let _ = env.step(1) // (3,2)
  let res = env.step(2) // (3,3) Goal
  assert_eq(res.obs, 15)
  assert_eq(res.reward, 1.0)
  assert_true(res.terminated)
  assert_eq(res.info, "goal")
}

test "FrozenLake falling into a hole" {
  let env = FrozenLakeEnv::new(FrozenLakeConfig::map_4x4(false))
  let _ = env.reset() // (0,0)
  let _ = env.step(1) // Down(1) to (1,0)
  let hole_step = env.step(2) // Right(2) to (1,1) which is Hole in 4x4 (`FHFH`)!
  assert_eq(hole_step.obs, 5) // index 1*4 + 1 = 5
  assert_eq(hole_step.reward, 0.0)
  assert_true(hole_step.terminated)
  assert_eq(hole_step.info, "hole")
}

test "FrozenLake 8x8 config check" {
  let env = FrozenLakeEnv::new(FrozenLakeConfig::map_8x8(true))
  assert_eq(env.reset(), 0)
  assert_eq(env.observation_space().discrete_n(), 64)
  let render_ascii = env.render(Ascii)
  assert_true(render_ascii.contains("A "))
}
