///|
/// Results of evaluating a reinforcement learning algorithm on a specific environment.
pub(all) struct EvalResult {
  env_name : String
  solver_name : String
  episodes : Int
  mean_return : Double
  std_return : Double
  success_rate : Double
  avg_steps : Double
  sample_trajectory_json : String
}

///|
/// Format evaluation results as a readable markdown table row.
pub fn EvalResult::to_markdown_row(self : EvalResult) -> String {
  "| " +
  self.env_name +
  " | " +
  self.solver_name +
  " | " +
  self.mean_return.to_string() +
  " +- " +
  self.std_return.to_string() +
  " | " +
  (self.success_rate * 100.0).to_string() +
  "% | " +
  self.avg_steps.to_string() +
  " |"
}

///|
/// Serialize evaluation result to a structured JSON string report.
pub fn EvalResult::to_json(self : EvalResult) -> String {
  "{\"env\":\"" + self.env_name + "\",\"solver\":\"" + self.solver_name + "\",\"episodes\":" + self.episodes.to_string() + ",\"mean_return\":" + self.mean_return.to_string() + ",\"std_return\":" + self.std_return.to_string() + ",\"success_rate\":" + self.success_rate.to_string() + ",\"avg_steps\":" + self.avg_steps.to_string() + "}"
}

///|
/// Evaluate Tabular Q-Learning on any discrete environment for `episodes` runs.
pub fn eval_q_learning(
  env : @core.AnyDiscreteEnv,
  env_name : String,
  episodes : Int,
  cfg : @solvers.TabularConfig
) -> EvalResult {
  let agent = @solvers.TabularQLearning::new(cfg)
  let returns = []
  let mut successes = 0
  let mut total_steps = 0
  let mut last_trajectory_json = ""

  for ep = 0; ep < episodes; ep = ep + 1 {
    let mut state = env.reset()
    let mut done = false
    let mut ep_return = 0.0
    let mut steps = 0
    let recorder = @trajectory.EpisodeRecorder::new(ep, env_name)

    while !done && steps < 1000 {
      steps = steps + 1
      let action = agent.select_action(state)
      let res = env.step(action)
      ep_return = ep_return + res.reward
      let _ = agent.update(state, action, res.reward, res.obs, res.is_done())
      if ep == episodes - 1 {
        recorder.record_step(steps, res.obs, action, res.reward, res.is_done(), res.info)
      }
      state = res.obs
      if res.is_done() {
        done = true
        if res.info == "goal" {
          successes = successes + 1
        }
      }
    }
    agent.decay_epsilon()
    returns.push(ep_return)
    total_steps = total_steps + steps
    if ep == episodes - 1 {
      last_trajectory_json = recorder.to_json()
    }
  }

  let mean_return = @utils.mean(returns)
  let std_return = @utils.std_dev(returns)
  let success_rate = if episodes > 0 {
    successes.to_double() / episodes.to_double()
  } else {
    0.0
  }
  let avg_steps = if episodes > 0 {
    total_steps.to_double() / episodes.to_double()
  } else {
    0.0
  }

  {
    env_name,
    solver_name: "Tabular Q-Learning",
    episodes,
    mean_return,
    std_return,
    success_rate,
    avg_steps,
    sample_trajectory_json: last_trajectory_json,
  }
}

///|
/// Evaluate Tabular SARSA on any discrete environment for `episodes` runs.
pub fn eval_sarsa(
  env : @core.AnyDiscreteEnv,
  env_name : String,
  episodes : Int,
  cfg : @solvers.TabularConfig
) -> EvalResult {
  let agent = @solvers.TabularSARSA::new(cfg)
  let returns = []
  let mut successes = 0
  let mut total_steps = 0
  let mut last_trajectory_json = ""

  for ep = 0; ep < episodes; ep = ep + 1 {
    let mut state = env.reset()
    let mut action = agent.select_action(state)
    let mut done = false
    let mut ep_return = 0.0
    let mut steps = 0
    let recorder = @trajectory.EpisodeRecorder::new(ep, env_name)

    while !done && steps < 1000 {
      steps = steps + 1
      let res = env.step(action)
      ep_return = ep_return + res.reward
      let next_action = if res.is_done() {
        0
      } else {
        agent.select_action(res.obs)
      }
      let _ = agent.update(state, action, res.reward, res.obs, next_action, res.is_done())
      if ep == episodes - 1 {
        recorder.record_step(steps, res.obs, action, res.reward, res.is_done(), res.info)
      }
      state = res.obs
      action = next_action
      if res.is_done() {
        done = true
        if res.info == "goal" {
          successes = successes + 1
        }
      }
    }
    agent.decay_epsilon()
    returns.push(ep_return)
    total_steps = total_steps + steps
    if ep == episodes - 1 {
      last_trajectory_json = recorder.to_json()
    }
  }

  let mean_return = @utils.mean(returns)
  let std_return = @utils.std_dev(returns)
  let success_rate = if episodes > 0 {
    successes.to_double() / episodes.to_double()
  } else {
    0.0
  }
  let avg_steps = if episodes > 0 {
    total_steps.to_double() / episodes.to_double()
  } else {
    0.0
  }

  {
    env_name,
    solver_name: "Tabular SARSA",
    episodes,
    mean_return,
    std_return,
    success_rate,
    avg_steps,
    sample_trajectory_json: last_trajectory_json,
  }
}

///|
/// Evaluate baseline Random policy on any discrete environment.
pub fn eval_random(
  env : @core.AnyDiscreteEnv,
  env_name : String,
  episodes : Int,
  seed : UInt64
) -> EvalResult {
  let n_act = env.action_space().discrete_n()
  let agent = @solvers.RandomSolver::new(n_act, seed)
  let returns = []
  let mut successes = 0
  let mut total_steps = 0
  let mut last_trajectory_json = ""

  for ep = 0; ep < episodes; ep = ep + 1 {
    let mut state = env.reset()
    let mut done = false
    let mut ep_return = 0.0
    let mut steps = 0
    let recorder = @trajectory.EpisodeRecorder::new(ep, env_name)

    while !done && steps < 1000 {
      steps = steps + 1
      let action = agent.select_action(state)
      let res = env.step(action)
      ep_return = ep_return + res.reward
      if ep == episodes - 1 {
        recorder.record_step(steps, res.obs, action, res.reward, res.is_done(), res.info)
      }
      state = res.obs
      if res.is_done() {
        done = true
        if res.info == "goal" {
          successes = successes + 1
        }
      }
    }
    returns.push(ep_return)
    total_steps = total_steps + steps
    if ep == episodes - 1 {
      last_trajectory_json = recorder.to_json()
    }
  }

  let mean_return = @utils.mean(returns)
  let std_return = @utils.std_dev(returns)
  let success_rate = if episodes > 0 {
    successes.to_double() / episodes.to_double()
  } else {
    0.0
  }
  let avg_steps = if episodes > 0 {
    total_steps.to_double() / episodes.to_double()
  } else {
    0.0
  }

  {
    env_name,
    solver_name: "Random Baseline",
    episodes,
    mean_return,
    std_return,
    success_rate,
    avg_steps,
    sample_trajectory_json: last_trajectory_json,
  }
}
