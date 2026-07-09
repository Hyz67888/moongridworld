///|
/// Result of a multi-agent environment step.
pub(all) struct MultiStepResult {
  obs : Array[Int]
  rewards : Array[Double]
  terminated : Bool
  truncated : Bool
  info : String
}

///|
/// Configuration for Multi-Agent GridWorld.
pub(all) struct MultiAgentConfig {
  height : Int
  width : Int
  n_agents : Int
  is_competitive : Bool
  obstacles : Array[Bool]
  start_r : Array[Int]
  start_c : Array[Int]
  goal_r : Array[Int]
  goal_c : Array[Int]
  step_reward : Double
  win_reward : Double
  lose_reward : Double
  slip_prob : Double
  max_steps : Int
  seed : UInt64
}

///|
/// Default 2-agent competitive race to goal (`6x6` grid).
pub fn MultiAgentConfig::competitive_race_2a() -> MultiAgentConfig {
  let height = 6
  let width = 6
  let obstacles = Array::make(height * width, false)
  obstacles[2 * width + 2] = true
  obstacles[2 * width + 3] = true
  obstacles[3 * width + 2] = true
  obstacles[3 * width + 3] = true
  {
    height,
    width,
    n_agents: 2,
    is_competitive: true,
    obstacles,
    start_r: [5, 5],
    start_c: [0, 5],
    goal_r: [0, 0],
    goal_c: [2, 3],
    step_reward: -0.1,
    win_reward: 10.0,
    lose_reward: -10.0,
    slip_prob: 0.0,
    max_steps: 150,
    seed: 505UL,
  }
}

///|
/// Multi-Agent GridWorld Environment.
pub(all) struct MultiAgentEnv {
  config : MultiAgentConfig
  curr_r : Array[Int]
  curr_c : Array[Int]
  steps : Ref[Int]
  rng : @utils.RNG
}

///|
/// Create a new MultiAgentEnv from configuration.
pub fn MultiAgentEnv::new(config : MultiAgentConfig) -> MultiAgentEnv {
  let curr_r = []
  let curr_c = []
  for i = 0; i < config.n_agents; i = i + 1 {
    curr_r.push(config.start_r[i])
    curr_c.push(config.start_c[i])
  }
  {
    config,
    curr_r,
    curr_c,
    steps: { val: 0 },
    rng: @utils.RNG::new(config.seed),
  }
}

///|
/// Convert `(r, c)` to 1D spatial index.
pub fn MultiAgentEnv::state_index(self : MultiAgentEnv, r : Int, c : Int) -> Int {
  r * self.config.width + c
}

///|
/// Reset multi-agent environment to initial positions.
pub fn MultiAgentEnv::reset(self : MultiAgentEnv) -> Array[Int] {
  for i = 0; i < self.config.n_agents; i = i + 1 {
    self.curr_r[i] = self.config.start_r[i]
    self.curr_c[i] = self.config.start_c[i]
  }
  self.steps.val = 0
  let obs = []
  for i = 0; i < self.config.n_agents; i = i + 1 {
    obs.push(self.state_index(self.curr_r[i], self.curr_c[i]))
  }
  obs
}

///|
/// Execute joint step where `actions[i]` is integer action for agent `i` (`0`: Up, `1`: Right, `2`: Down, `3`: Left).
pub fn MultiAgentEnv::step(self : MultiAgentEnv, actions : Array[Int]) -> MultiStepResult {
  self.steps.val = self.steps.val + 1

  let rewards = Array::make(self.config.n_agents, self.config.step_reward)
  let mut terminated = false
  let mut info = "step"

  // Move each agent sequentially checking boundaries and obstacles
  for i = 0; i < self.config.n_agents; i = i + 1 {
    let mut act = if i < actions.length() { actions[i] } else { 0 }
    if self.config.slip_prob > 0.0 && self.rng.double() < self.config.slip_prob {
      let shift = self.rng.range(1, 3)
      act = (act + shift) % 4
    }
    let mut dr = 0
    let mut dc = 0
    if act == 0 { dr = -1 }
    else if act == 1 { dc = 1 }
    else if act == 2 { dr = 1 }
    else if act == 3 { dc = -1 }

    let nr = self.curr_r[i] + dr
    let nc = self.curr_c[i] + dc
    if nr >= 0 && nr < self.config.height && nc >= 0 && nc < self.config.width {
      if !self.config.obstacles[nr * self.config.width + nc] {
        self.curr_r[i] = nr
        self.curr_c[i] = nc
      }
    }
  }

  // Check goal reaching & competition/cooperation rewards
  for i = 0; i < self.config.n_agents; i = i + 1 {
    if self.curr_r[i] == self.config.goal_r[i] && self.curr_c[i] == self.config.goal_c[i] {
      terminated = true
      info = "agent " + i.to_string() + " reached goal"
      if self.config.is_competitive {
        rewards[i] = rewards[i] + self.config.win_reward
        for j = 0; j < self.config.n_agents; j = j + 1 {
          if j != i {
            rewards[j] = rewards[j] + self.config.lose_reward
          }
        }
      } else {
        rewards[i] = rewards[i] + self.config.win_reward
      }
      break
    }
  }

  let truncated = !terminated && self.steps.val >= self.config.max_steps
  let obs = []
  for i = 0; i < self.config.n_agents; i = i + 1 {
    obs.push(self.state_index(self.curr_r[i], self.curr_c[i]))
  }

  {
    obs,
    rewards,
    terminated,
    truncated,
    info,
  }
}

///|
/// Render Multi-Agent GridWorld state.
pub fn MultiAgentEnv::render(self : MultiAgentEnv, mode : @core.RenderMode) -> String {
  match mode {
    Ascii => {
      let mut s = ""
      for r = 0; r < self.config.height; r = r + 1 {
        for c = 0; c < self.config.width; c = c + 1 {
          let mut agent_str = ""
          for i = 0; i < self.config.n_agents; i = i + 1 {
            if r == self.curr_r[i] && c == self.curr_c[i] {
              agent_str = agent_str + "A" + i.to_string()
              break
            }
          }
          if agent_str != "" {
            if agent_str.length() == 2 {
              s = s + agent_str + " "
            } else {
              s = s + agent_str
            }
          } else if self.config.obstacles[r * self.config.width + c] {
            s = s + " #  "
          } else {
            let mut is_goal = false
            for i = 0; i < self.config.n_agents; i = i + 1 {
              if r == self.config.goal_r[i] && c == self.config.goal_c[i] {
                s = s + "G" + i.to_string() + " "
                is_goal = true
                break
              }
            }
            if !is_goal {
              s = s + " .  "
            }
          }
        }
        s = s + "\n"
      }
      s
    }
    Json => {
      let mut s = "{\"agents\":["
      for i = 0; i < self.config.n_agents; i = i + 1 {
        s = s + "{\"id\":" + i.to_string() + ",\"r\":" + self.curr_r[i].to_string() + ",\"c\":" + self.curr_c[i].to_string() + "}"
        if i < self.config.n_agents - 1 { s = s + "," }
      }
      s = s + "],\"steps\":" + self.steps.val.to_string() + "}"
      s
    }
    _ => ""
  }
}
