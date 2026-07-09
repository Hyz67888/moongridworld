test "RandomSolver action generation" {
  let solver = RandomSolver::new(4, 12345UL)
  let a1 = solver.select_action(0)
  assert_true(a1 >= 0 && a1 < 4)
}

test "Tabular Q-Learning update and epsilon decay" {
  let cfg = TabularConfig::default(10, 4)
  let agent = TabularQLearning::new(cfg)
  assert_eq(agent.get_q(2, 1), 0.0)

  let td = agent.update(2, 1, 10.0, 3, true)
  // target = 10.0 + gamma*0 (done) = 10.0. td_error = 10.0. new_q = 0 + 0.1 * 10 = 1.0.
  assert_true((agent.get_q(2, 1) - 1.0).abs() < 1.0e-9)
  assert_true((td - 10.0).abs() < 1.0e-9)

  let initial_eps = agent.epsilon.val
  agent.decay_epsilon()
  assert_true(agent.epsilon.val < initial_eps)
}

test "Tabular Q-Learning model persistence" {
  let cfg = TabularConfig::default(4, 2)
  let agent1 = TabularQLearning::new(cfg)
  let _ = agent1.update(1, 0, 5.0, 2, true)
  let dump = agent1.q_table_dump()

  let agent2 = TabularQLearning::new(cfg)
  assert_true(agent2.q_table_load(dump))
  assert_true((agent2.get_q(1, 0) - agent1.get_q(1, 0)).abs() < 1.0e-9)
  assert_true(!agent2.q_table_load([1.0]))
}

test "Tabular SARSA update and policy extraction" {
  let cfg = TabularConfig::default(5, 2)
  let agent = TabularSARSA::new(cfg)
  let _ = agent.update(0, 0, 5.0, 1, 1, false)
  // Q(0,0) becomes 0.1 * 5.0 = 0.5
  assert_true((agent.get_q(0, 0) - 0.5).abs() < 1.0e-9)

  let policy = agent.extract_policy()
  assert_eq(policy.length(), 5)
  assert_eq(policy[0], 0) // action 0 has Q=0.5, action 1 has Q=0.0 -> best action is 0!
}
