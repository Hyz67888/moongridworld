///|
/// Cell types in GridWorld.
pub(all) enum CellType {
  Empty
  Obstacle
  Pit
  Goal
  Start
}

///|
/// Configuration for a GridWorld environment.
pub(all) struct GridWorldConfig {
  height : Int
  width : Int
  start_r : Int
  start_c : Int
  goal_r : Int
  goal_c : Int
  obstacles : Array[Bool]
  pits : Array[Bool]
  step_reward : Double
  goal_reward : Double
  pit_reward : Double
  slip_prob : Double
  max_steps : Int
  seed : UInt64
}

///|
/// Default configuration for a 5x5 GridWorld with one pit and one obstacle.
pub fn GridWorldConfig::default() -> GridWorldConfig {
  let height = 5
  let width = 5
  let obstacles = Array::make(height * width, false)
  obstacles[2 * width + 2] = true // center obstacle
  let pits = Array::make(height * width, false)
  pits[1 * width + 3] = true // pit near goal
  {
    height,
    width,
    start_r: 4,
    start_c: 0,
    goal_r: 0,
    goal_c: 4,
    obstacles,
    pits,
    step_reward: -0.1,
    goal_reward: 10.0,
    pit_reward: -10.0,
    slip_prob: 0.0,
    max_steps: 100,
    seed: 42UL,
  }
}

///|
/// GridWorld Reinforcement Learning Environment.
pub(all) struct GridWorldEnv {
  config : GridWorldConfig
  curr_r : Ref[Int]
  curr_c : Ref[Int]
  steps : Ref[Int]
  rng : @utils.RNG
}

///|
/// Create a new GridWorld environment from configuration.
pub fn GridWorldEnv::new(config : GridWorldConfig) -> GridWorldEnv {
  {
    config,
    curr_r: { val: config.start_r },
    curr_c: { val: config.start_c },
    steps: { val: 0 },
    rng: @utils.RNG::new(config.seed),
  }
}

///|
/// Convert `(r, c)` to 1D observation state index.
pub fn GridWorldEnv::state_index(self : GridWorldEnv, r : Int, c : Int) -> Int {
  r * self.config.width + c
}

///|
/// Convert 1D observation state index to `(r, c)`.
pub fn GridWorldEnv::index_to_coord(self : GridWorldEnv, index : Int) -> (Int, Int) {
  (index / self.config.width, index % self.config.width)
}

///|
/// Reset environment to start state and return initial observation (`state_index`).
pub fn GridWorldEnv::reset(self : GridWorldEnv) -> Int {
  self.curr_r.val = self.config.start_r
  self.curr_c.val = self.config.start_c
  self.steps.val = 0
  self.state_index(self.curr_r.val, self.curr_c.val)
}

///|
/// Reset environment with a new RNG seed and return initial observation.
pub fn GridWorldEnv::reset_with_seed(self : GridWorldEnv, seed : UInt64) -> Int {
  self.rng.reseed(seed)
  self.reset()
}

///|
/// Check if coordinate `(r, c)` is inside grid boundaries and not an obstacle.
fn GridWorldEnv::is_valid_cell(self : GridWorldEnv, r : Int, c : Int) -> Bool {
  if r < 0 || r >= self.config.height || c < 0 || c >= self.config.width {
    false
  } else {
    !self.config.obstacles[r * self.config.width + c]
  }
}

///|
/// Execute one step with integer action `0`: Up, `1`: Right, `2`: Down, `3`: Left.
pub fn GridWorldEnv::step(self : GridWorldEnv, action : Int) -> @core.StepResult[Int] {
  self.steps.val = self.steps.val + 1
  let mut actual_action = action
  if self.config.slip_prob > 0.0 && self.rng.double() < self.config.slip_prob {
    // Slip randomly to one of the other 3 actions
    let shift = self.rng.range(1, 3)
    actual_action = (action + shift) % 4
  }

  let mut dr = 0
  let mut dc = 0
  if actual_action == 0 { dr = -1 }
  else if actual_action == 1 { dc = 1 }
  else if actual_action == 2 { dr = 1 }
  else if actual_action == 3 { dc = -1 }

  let next_r = self.curr_r.val + dr
  let next_c = self.curr_c.val + dc

  if self.is_valid_cell(next_r, next_c) {
    self.curr_r.val = next_r
    self.curr_c.val = next_c
  }

  let curr_idx = self.state_index(self.curr_r.val, self.curr_c.val)
  let is_goal = self.curr_r.val == self.config.goal_r && self.curr_c.val == self.config.goal_c
  let is_pit = self.config.pits[curr_idx]

  let mut reward = self.config.step_reward
  let mut terminated = false
  if is_goal {
    reward = self.config.goal_reward
    terminated = true
  } else if is_pit {
    reward = self.config.pit_reward
    terminated = true
  }

  let truncated = !terminated && self.steps.val >= self.config.max_steps

  {
    obs: curr_idx,
    reward,
    terminated,
    truncated,
    info: if is_goal { "goal" } else if is_pit { "pit" } else { "step" },
  }
}

///|
/// Render the environment state.
pub fn GridWorldEnv::render(self : GridWorldEnv, mode : @core.RenderMode) -> String {
  match mode {
    Ascii => {
      let mut s = ""
      for r = 0; r < self.config.height; r = r + 1 {
        for c = 0; c < self.config.width; c = c + 1 {
          if r == self.curr_r.val && c == self.curr_c.val {
            s = s + "A "
          } else if r == self.config.goal_r && c == self.config.goal_c {
            s = s + "G "
          } else if self.config.obstacles[r * self.config.width + c] {
            s = s + "# "
          } else if self.config.pits[r * self.config.width + c] {
            s = s + "X "
          } else if r == self.config.start_r && c == self.config.start_c {
            s = s + "S "
          } else {
            s = s + ". "
          }
        }
        s = s + "\n"
      }
      s
    }
    Json => {
      let r_str = self.curr_r.val.to_string()
      let c_str = self.curr_c.val.to_string()
      let st_str = self.steps.val.to_string()
      "{\"agent_r\":" + r_str + ",\"agent_c\":" + c_str + ",\"steps\":" + st_str + "}"
    }
    _ => ""
  }
}

///|
/// Action space specification (`Discrete(4)`).
pub fn GridWorldEnv::action_space(_self : GridWorldEnv) -> @core.Space {
  Discrete(4)
}

///|
/// Observation space specification (`Discrete(height * width)`).
pub fn GridWorldEnv::observation_space(self : GridWorldEnv) -> @core.Space {
  Discrete(self.config.height * self.config.width)
}

///|
/// Close environment.
pub fn GridWorldEnv::close(_self : GridWorldEnv) -> Unit {
  // no-op
}

///|
/// Convert to type-erased AnyDiscreteEnv.
pub fn GridWorldEnv::to_any(self : GridWorldEnv) -> @core.AnyDiscreteEnv {
  @core.AnyDiscreteEnv::new(
    fn() { self.reset() },
    fn(act) { self.step(act) },
    fn(mode) { self.render(mode) },
    fn() { self.action_space() },
    fn() { self.observation_space() },
    fn() { self.close() },
  )
}
