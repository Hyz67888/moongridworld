///|
/// Configuration for the CliffWalking environment.
pub(all) struct CliffWalkingConfig {
  height : Int
  width : Int
  step_reward : Double
  cliff_reward : Double
  slip_prob : Double
  max_steps : Int
  seed : UInt64
}

///|
/// Standard Sutton & Barto 4x12 CliffWalking configuration.
pub fn CliffWalkingConfig::default() -> CliffWalkingConfig {
  {
    height: 4,
    width: 12,
    step_reward: -1.0,
    cliff_reward: -100.0,
    slip_prob: 0.0,
    max_steps: 500,
    seed: 42UL,
  }
}

///|
/// CliffWalking Reinforcement Learning Environment.
pub(all) struct CliffWalkingEnv {
  config : CliffWalkingConfig
  curr_r : Ref[Int]
  curr_c : Ref[Int]
  steps : Ref[Int]
  rng : @utils.RNG
}

///|
/// Create a new CliffWalking environment from configuration.
pub fn CliffWalkingEnv::new(config : CliffWalkingConfig) -> CliffWalkingEnv {
  {
    config,
    curr_r: { val: config.height - 1 },
    curr_c: { val: 0 },
    steps: { val: 0 },
    rng: @utils.RNG::new(config.seed),
  }
}

///|
/// Check if coordinate `(r, c)` is a cliff cell.
pub fn CliffWalkingEnv::is_cliff(self : CliffWalkingEnv, r : Int, c : Int) -> Bool {
  r == self.config.height - 1 && c > 0 && c < self.config.width - 1
}

///|
/// Convert `(r, c)` to 1D state index.
pub fn CliffWalkingEnv::state_index(self : CliffWalkingEnv, r : Int, c : Int) -> Int {
  r * self.config.width + c
}

///|
/// Reset CliffWalking environment to start state and return initial observation (`state_index`).
pub fn CliffWalkingEnv::reset(self : CliffWalkingEnv) -> Int {
  self.curr_r.val = self.config.height - 1
  self.curr_c.val = 0
  self.steps.val = 0
  self.state_index(self.curr_r.val, self.curr_c.val)
}

///|
/// Reset CliffWalking environment with a new RNG seed.
pub fn CliffWalkingEnv::reset_with_seed(self : CliffWalkingEnv, seed : UInt64) -> Int {
  self.rng.reseed(seed)
  self.reset()
}

///|
/// Execute one step (`0`: Up, `1`: Right, `2`: Down, `3`: Left).
pub fn CliffWalkingEnv::step(self : CliffWalkingEnv, action : Int) -> @core.StepResult[Int] {
  self.steps.val = self.steps.val + 1

  let mut actual_action = action
  if self.config.slip_prob > 0.0 && self.rng.double() < self.config.slip_prob {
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

  if next_r >= 0 && next_r < self.config.height && next_c >= 0 && next_c < self.config.width {
    self.curr_r.val = next_r
    self.curr_c.val = next_c
  }

  let mut reward = self.config.step_reward
  let mut terminated = false
  let mut info = "step"

  if self.is_cliff(self.curr_r.val, self.curr_c.val) {
    reward = self.config.cliff_reward
    info = "cliff"
    // Reset position to start when falling off cliff
    self.curr_r.val = self.config.height - 1
    self.curr_c.val = 0
  } else if self.curr_r.val == self.config.height - 1 && self.curr_c.val == self.config.width - 1 {
    terminated = true
    info = "goal"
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
/// Render CliffWalking ASCII board.
pub fn CliffWalkingEnv::render(self : CliffWalkingEnv, mode : @core.RenderMode) -> String {
  match mode {
    Ascii => {
      let mut s = ""
      for r = 0; r < self.config.height; r = r + 1 {
        for c = 0; c < self.config.width; c = c + 1 {
          if r == self.curr_r.val && c == self.curr_c.val {
            s = s + "A "
          } else if r == self.config.height - 1 && c == 0 {
            s = s + "S "
          } else if r == self.config.height - 1 && c == self.config.width - 1 {
            s = s + "G "
          } else if self.is_cliff(r, c) {
            s = s + "C "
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
/// Action space (`Discrete(4)`).
pub fn CliffWalkingEnv::action_space(_self : CliffWalkingEnv) -> @core.Space {
  Discrete(4)
}

///|
/// Observation space (`Discrete(height * width)`).
pub fn CliffWalkingEnv::observation_space(self : CliffWalkingEnv) -> @core.Space {
  Discrete(self.config.height * self.config.width)
}

///|
/// Close environment.
pub fn CliffWalkingEnv::close(_self : CliffWalkingEnv) -> Unit {
  // no-op
}

///|
/// Convert to AnyDiscreteEnv.
pub fn CliffWalkingEnv::to_any(self : CliffWalkingEnv) -> @core.AnyDiscreteEnv {
  @core.AnyDiscreteEnv::new(
    fn() { self.reset() },
    fn(act) { self.step(act) },
    fn(mode) { self.render(mode) },
    fn() { self.action_space() },
    fn() { self.observation_space() },
    fn() { self.close() },
  )
}
