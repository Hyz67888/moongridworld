test "Multi-Agent competitive race 2 agents" {
  let env = MultiAgentEnv::new(MultiAgentConfig::competitive_race_2a())
  let obs0 = env.reset()
  assert_eq(obs0.length(), 2)
  assert_eq(env.curr_r[0], 5)
  assert_eq(env.curr_c[0], 0)
  assert_eq(env.curr_r[1], 5)
  assert_eq(env.curr_c[1], 5)

  // Step jointly: A0 moves up (0), A1 moves left (3)
  let step1 = env.step([0, 3])
  assert_eq(env.curr_r[0], 4)
  assert_eq(env.curr_c[0], 0)
  assert_eq(env.curr_r[1], 5)
  assert_eq(env.curr_c[1], 4)
  assert_eq(step1.rewards[0], -0.1)
  assert_eq(step1.rewards[1], -0.1)
  assert_true(!step1.terminated)

  // Let Agent 0 reach row 0 at (0, 0)
  for _ in 0..<4 {
    let _ = env.step([0, 3])
  }
  assert_eq(env.curr_r[0], 0)
  assert_eq(env.curr_c[0], 0)

  // Now move Agent 0 right twice to reach goal_c[0] = 2 -> (0, 2)
  let _ = env.step([1, 0]) // (0, 1)
  let final_step = env.step([1, 0]) // (0, 2) Goal!
  assert_true(final_step.terminated)
  assert_true(final_step.rewards[0] >= 9.8)
  assert_true(final_step.rewards[1] <= -9.8)
}
