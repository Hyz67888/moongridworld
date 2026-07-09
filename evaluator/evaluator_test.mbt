test "Evaluator benchmark running and table formatting" {
  let cfg = @solvers.TabularConfig::default(4, 4)
  // Let's create a quick dummy env via closure construction
  let state : Ref[Int] = { val: 0 }
  let any_env = @core.AnyDiscreteEnv::new(
    fn() {
      state.val = 0
      state.val
    },
    fn(action) {
      state.val = state.val + action
      let done = state.val >= 3
      {
        obs: state.val,
        reward: if done { 10.0 } else { -1.0 },
        terminated: done,
        truncated: false,
        info: if done { "goal" } else { "step" },
      }
    },
    fn(_mode) { "State: " + state.val.to_string() },
    fn() { Discrete(4) },
    fn() { Discrete(4) },
    fn() { () },
  )

  let res_q = eval_q_learning(any_env, "DummyEnv", 5, cfg)
  assert_eq(res_q.solver_name, "Tabular Q-Learning")
  assert_true(res_q.episodes == 5)
  assert_true(res_q.success_rate >= 0.0)

  let row = res_q.to_markdown_row()
  assert_true(row.contains("| DummyEnv | Tabular Q-Learning |"))

  let json = res_q.to_json()
  assert_true(json.contains("\"env\":\"DummyEnv\""))
  assert_true(json.contains("\"episodes\":5"))
}
