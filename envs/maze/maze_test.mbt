test "Key-Door Maze interaction flow" {
  let env = MazeEnv::new(MazeConfig::default_5x5())
  let _ = env.reset() // at (0, 0)
  assert_eq(env.observation_space().discrete_n(), 100)

  // Try to go down to door (2, 2) without key first
  // Move right to (0, 2) then down
  let _ = env.step(1) // (0, 1)
  let _ = env.step(1) // (0, 2) which is wall in default_5x5 (`walls[0*5+2]=true`)! So stays at (0,1)
  assert_eq(env.curr_r.val, 0)
  assert_eq(env.curr_c.val, 1)

  // Move down in left room to pick up key at (4, 0)
  let _ = env.step(3) // (0, 0)
  for _ in 0..<4 {
    let _ = env.step(2) // down towards (4, 0)
  }
  assert_eq(env.curr_r.val, 4)
  assert_eq(env.curr_c.val, 0)
  assert_true(env.has_key.val)
  assert_true(env.key_collected.val)

  // Now go to door at (2, 2)
  let _ = env.step(0) // (3, 0)
  let _ = env.step(0) // (2, 0)
  let _ = env.step(1) // (2, 1)
  let door_step = env.step(1) // step into (2, 2) with key!
  assert_true(env.door_open.val)
  assert_eq(door_step.info, "open door")
  assert_true(door_step.reward >= 2.9) // door_reward is 3.0 + step_reward (-0.1) = 2.9

  // Now go to goal at (4, 4) in right room
  let _ = env.step(1) // (2, 3)
  let _ = env.step(1) // (2, 4)
  let _ = env.step(2) // (3, 4)
  let goal_step = env.step(2) // (4, 4) Goal!
  assert_true(goal_step.terminated)
  assert_eq(goal_step.info, "goal")
}
