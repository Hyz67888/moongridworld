test "GridWorld reset and basic step" {
  let env = GridWorldEnv::new(GridWorldConfig::default())
  assert_eq(env.reset(), env.state_index(4, 0))
  assert_eq(env.action_space().discrete_n(), 4)
  assert_eq(env.observation_space().discrete_n(), 25)

  // Move right to (4, 1)
  let step1 = env.step(1)
  assert_eq(step1.obs, env.state_index(4, 1))
  assert_true(!step1.is_done())

  // Move up into wall/obstacle or valid cell
  let step2 = env.step(0) // up to (3, 1)
  assert_eq(step2.obs, env.state_index(3, 1))
  assert_true(!step2.is_done())
}

test "GridWorld obstacle collision" {
  let env = GridWorldEnv::new(GridWorldConfig::default())
  let _ = env.reset() // at (4,0)
  let _ = env.step(0) // (3,0)
  let _ = env.step(0) // (2,0)
  let _ = env.step(1) // (2,1)
  let _ = env.step(1) // (2,2) is obstacle in default config! Should stay at (2,1)
  assert_eq(env.curr_r.val, 2)
  assert_eq(env.curr_c.val, 1)
}

test "GridWorld reaching goal and pit" {
  let env = GridWorldEnv::new(GridWorldConfig::default())
  let _ = env.reset()
  // Move all the way up and right to goal (0, 4)
  for _ in 0..<4 {
    let _ = env.step(0)
  }
  assert_eq(env.curr_r.val, 0)
  assert_eq(env.curr_c.val, 0)
  let mut final_res = env.step(1)
  for _ in 0..<3 {
    final_res = env.step(1)
  }
  assert_eq(env.curr_r.val, 0)
  assert_eq(env.curr_c.val, 4)
  assert_true(final_res.terminated)
  assert_eq(final_res.reward, 10.0)
  assert_eq(final_res.info, "goal")

  let ascii_render = env.render(Ascii)
  assert_true(ascii_render.contains("A "))
}

test "GridWorld reset_with_seed" {
  let cfg = GridWorldConfig::default()
  let env = GridWorldEnv::new(cfg)
  let obs = env.reset_with_seed(999UL)
  assert_eq(obs, env.state_index(cfg.start_r, cfg.start_c))
}
