///|
/// Cell type in FrozenLake.
pub(all) enum LakeCell {
  Start
  Frozen
  Hole
  Goal
}

///|
/// Configuration for FrozenLake environment.
pub(all) struct FrozenLakeConfig {
  height : Int
  width : Int
  grid : Array[LakeCell]
  is_slippery : Bool
  slip_prob : Double
  step_reward : Double
  hole_reward : Double
  goal_reward : Double
  max_steps : Int
  seed : UInt64
}

///|
/// Create standard 4x4 FrozenLake map (`SFFF`, `FHFH`, `FFFH`, `HFFG`).
pub fn FrozenLakeConfig::map_4x4(is_slippery : Bool) -> FrozenLakeConfig {
  let grid = [
    Start, Frozen, Frozen, Frozen,
    Frozen, Hole, Frozen, Hole,
    Frozen, Frozen, Frozen, Hole,
    Hole, Frozen, Frozen, Goal,
  ]
  {
    height: 4,
    width: 4,
    grid,
    is_slippery,
    slip_prob: if is_slippery { 0.6666666666666666 } else { 0.0 },
    step_reward: 0.0,
    hole_reward: 0.0,
    goal_reward: 1.0,
    max_steps: 100,
    seed: 101UL,
  }
}

///|
/// Create standard 8x8 FrozenLake map.
pub fn FrozenLakeConfig::map_8x8(is_slippery : Bool) -> FrozenLakeConfig {
  let grid = [
    Start, Frozen, Frozen, Frozen, Frozen, Frozen, Frozen, Frozen,
    Frozen, Frozen, Frozen, Frozen, Frozen, Frozen, Frozen, Frozen,
    Frozen, Frozen, Frozen, Hole, Frozen, Frozen, Frozen, Frozen,
    Frozen, Frozen, Frozen, Frozen, Frozen, Hole, Frozen, Frozen,
    Frozen, Frozen, Frozen, Hole, Frozen, Frozen, Frozen, Frozen,
    Frozen, Hole, Hole, Frozen, Frozen, Frozen, Hole, Frozen,
    Hole, Frozen, Frozen, Hole, Frozen, Hole, Frozen, Frozen,
    Frozen, Frozen, Frozen, Hole, Frozen, Frozen, Frozen, Goal,
  ]
  {
    height: 8,
    width: 8,
    grid,
    is_slippery,
    slip_prob: if is_slippery { 0.6666666666666666 } else { 0.0 },
    step_reward: 0.0,
    hole_reward: 0.0,
    goal_reward: 1.0,
    max_steps: 200,
    seed: 202UL,
  }
}

///|
/// FrozenLake Reinforcement Learning Environment.
pub(all) struct FrozenLakeEnv {
  config : FrozenLakeConfig
  curr_r : Ref[Int]
  curr_c : Ref[Int]
  steps : Ref[Int]
  rng : @utils.RNG
}

///|
/// Create a new FrozenLake environment from config.
pub fn FrozenLakeEnv::new(config : FrozenLakeConfig) -> FrozenLakeEnv {
  let mut start_r = 0
  let mut start_c = 0
  for r = 0; r < config.height; r = r + 1 {
    for c = 0; c < config.width; c = c + 1 {
      match config.grid[r * config.width + c] {
        Start => {
          start_r = r
          start_c = c
        }
        _ => ()
      }
    }
  }
  {
    config,
    curr_r: { val: start_r },
    curr_c: { val: start_c },
    steps: { val: 0 },
    rng: @utils.RNG::new(config.seed),
  }
}

///|
/// Convert `(r, c)` to 1D state index.
pub fn FrozenLakeEnv::state_index(self : FrozenLakeEnv, r : Int, c : Int) -> Int {
  r * self.config.width + c
}

///|
/// Reset environment to start cell.
pub fn FrozenLakeEnv::reset(self : FrozenLakeEnv) -> Int {
  for r = 0; r < self.config.height; r = r + 1 {
    for c = 0; c < self.config.width; c = c + 1 {
      match self.config.grid[r * self.config.width + c] {
        Start => {
          self.curr_r.val = r
          self.curr_c.val = c
        }
        _ => ()
      }
    }
  }
  self.steps.val = 0
  self.state_index(self.curr_r.val, self.curr_c.val)
}

///|
/// Step environment with action (`0`: Left, `1`: Down, `2`: Right, `3`: Up). Note standard Gym ordering for FrozenLake!
pub fn FrozenLakeEnv::step(self : FrozenLakeEnv, action : Int) -> @core.StepResult[Int] {
  self.steps.val = self.steps.val + 1

  let mut actual_action = action
  if self.config.is_slippery && self.rng.double() < self.config.slip_prob {
    // In standard OpenAI Gym FrozenLake, 1/3 intended, 1/3 left-perpendicular, 1/3 right-perpendicular.
    // Since total slip_prob is 2/3 (~0.666), if we enter slip branch, we pick equally between (action + 1) % 4 and (action + 3) % 4
    if self.rng.bernoulli(0.5) {
      actual_action = (action + 1) % 4
    } else {
      actual_action = (action + 3) % 4
    }
  }

  let mut dr = 0
  let mut dc = 0
  if actual_action == 0 { dc = -1 }      // Left
  else if actual_action == 1 { dr = 1 }  // Down
  else if actual_action == 2 { dc = 1 }  // Right
  else if actual_action == 3 { dr = -1 } // Up

  let next_r = self.curr_r.val + dr
  let next_c = self.curr_c.val + dc

  if next_r >= 0 && next_r < self.config.height && next_c >= 0 && next_c < self.config.width {
    self.curr_r.val = next_r
    self.curr_c.val = next_c
  }

  let curr_cell = self.config.grid[self.curr_r.val * self.config.width + self.curr_c.val]
  let mut reward = self.config.step_reward
  let mut terminated = false
  let mut info = "step"

  match curr_cell {
    Goal => {
      reward = self.config.goal_reward
      terminated = true
      info = "goal"
    }
    Hole => {
      reward = self.config.hole_reward
      terminated = true
      info = "hole"
    }
    _ => ()
  }

  let truncated = !terminated && self.steps.val >= self.config.max_steps
  let obs = self.state_index(self.curr_r.val, self.curr_c.val)

  {
    obs,
    reward,
    terminated,
    truncated,
    info,
  }
}

///|
/// Render FrozenLake ASCII board.
pub fn FrozenLakeEnv::render(self : FrozenLakeEnv, mode : @core.RenderMode) -> String {
  match mode {
    Ascii => {
      let mut s = ""
      for r = 0; r < self.config.height; r = r + 1 {
        for c = 0; c < self.config.width; c = c + 1 {
          if r == self.curr_r.val && c == self.curr_c.val {
            s = s + "A "
          } else {
            match self.config.grid[r * self.config.width + c] {
              Start => s = s + "S "
              Frozen => s = s + "F "
              Hole => s = s + "H "
              Goal => s = s + "G "
            }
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
/// Action space (`Discrete(4)`).
pub fn FrozenLakeEnv::action_space(_self : FrozenLakeEnv) -> @core.Space {
  Discrete(4)
}

///|
/// Observation space (`Discrete(height * width)`).
pub fn FrozenLakeEnv::observation_space(self : FrozenLakeEnv) -> @core.Space {
  Discrete(self.config.height * self.config.width)
}

///|
/// Close environment.
pub fn FrozenLakeEnv::close(_self : FrozenLakeEnv) -> Unit {
  // no-op
}

///|
/// Convert to AnyDiscreteEnv.
pub fn FrozenLakeEnv::to_any(self : FrozenLakeEnv) -> @core.AnyDiscreteEnv {
  @core.AnyDiscreteEnv::new(
    fn() { self.reset() },
    fn(act) { self.step(act) },
    fn(mode) { self.render(mode) },
    fn() { self.action_space() },
    fn() { self.observation_space() },
    fn() { self.close() },
  )
}
