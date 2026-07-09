test "CliffWalking reset and basic step" {
  let env = CliffWalkingEnv::new(CliffWalkingConfig::default())
  assert_eq(env.reset(), env.state_index(3, 0))
  assert_eq(env.action_space().discrete_n(), 4)
  assert_eq(env.observation_space().discrete_n(), 48)

  // Move up to safe path (2, 0)
  let step1 = env.step(0)
  assert_eq(step1.obs, env.state_index(2, 0))
  assert_eq(step1.reward, -1.0)
  assert_true(!step1.is_done())
}

test "CliffWalking falling off cliff reset" {
  let env = CliffWalkingEnv::new(CliffWalkingConfig::default())
  let _ = env.reset() // at (3,0)
  // Move right directly into cliff (3,1)
  let fall_step = env.step(1)
  assert_eq(fall_step.reward, -100.0)
  assert_eq(fall_step.info, "cliff")
  assert_true(!fall_step.is_done())
  // Agent should be immediately reset back to start (3,0)
  assert_eq(fall_step.obs, env.state_index(3, 0))
  assert_eq(env.curr_r.val, 3)
  assert_eq(env.curr_c.val, 0)
}

test "CliffWalking safe traversal along upper path" {
  let env = CliffWalkingEnv::new(CliffWalkingConfig::default())
  let _ = env.reset()
  let _ = env.step(0) // up to (2,0)
  for _ in 0..<11 {
    let _ = env.step(1) // right to (2,11)
  }
  assert_eq(env.curr_r.val, 2)
  assert_eq(env.curr_c.val, 11)

  let goal_step = env.step(2) // down to goal (3,11)
  assert_true(goal_step.terminated)
  assert_eq(goal_step.info, "goal")
  assert_eq(goal_step.reward, -1.0)
}
