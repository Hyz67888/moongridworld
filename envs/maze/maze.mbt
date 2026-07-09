///|
/// Configuration for Key-Door Maze Environment.
pub(all) struct MazeConfig {
  height : Int
  width : Int
  walls : Array[Bool]
  key_r : Int
  key_c : Int
  door_r : Int
  door_c : Int
  start_r : Int
  start_c : Int
  goal_r : Int
  goal_c : Int
  step_reward : Double
  key_reward : Double
  door_reward : Double
  goal_reward : Double
  slip_prob : Double
  max_steps : Int
  seed : UInt64
}

///|
/// Create a standard 5x5 key-door maze configuration.
pub fn MazeConfig::default_5x5() -> MazeConfig {
  let height = 5
  let width = 5
  let walls = Array::make(height * width, false)
  // Wall dividing left room and right room except at door (2, 2)
  walls[0 * width + 2] = true
  walls[1 * width + 2] = true
  walls[3 * width + 2] = true
  walls[4 * width + 2] = true
  {
    height,
    width,
    walls,
    key_r: 4,
    key_c: 0,
    door_r: 2,
    door_c: 2,
    start_r: 0,
    start_c: 0,
    goal_r: 4,
    goal_c: 4,
    step_reward: -0.1,
    key_reward: 2.0,
    door_reward: 3.0,
    goal_reward: 10.0,
    slip_prob: 0.0,
    max_steps: 200,
    seed: 303UL,
  }
}

///|
/// Key-Door Maze Reinforcement Learning Environment.
pub(all) struct MazeEnv {
  config : MazeConfig
  curr_r : Ref[Int]
  curr_c : Ref[Int]
  has_key : Ref[Bool]
  door_open : Ref[Bool]
  key_collected : Ref[Bool]
  steps : Ref[Int]
  rng : @utils.RNG
}

///|
/// Create a new Maze environment from configuration.
pub fn MazeEnv::new(config : MazeConfig) -> MazeEnv {
  {
    config,
    curr_r: { val: config.start_r },
    curr_c: { val: config.start_c },
    has_key: { val: false },
    door_open: { val: false },
    key_collected: { val: false },
    steps: { val: 0 },
    rng: @utils.RNG::new(config.seed),
  }
}

///|
/// Convert state `(r, c, has_key, door_open)` to discrete state index.
/// Total state space size = `height * width * 2 * 2`.
pub fn MazeEnv::state_index(self : MazeEnv) -> Int {
  let spatial = self.curr_r.val * self.config.width + self.curr_c.val
  let k_offset = if self.has_key.val { 1 } else { 0 }
  let d_offset = if self.door_open.val { 1 } else { 0 }
  (spatial * 2 + k_offset) * 2 + d_offset
}

///|
/// Reset maze to start state without key or open door.
pub fn MazeEnv::reset(self : MazeEnv) -> Int {
  self.curr_r.val = self.config.start_r
  self.curr_c.val = self.config.start_c
  self.has_key.val = false
  self.door_open.val = false
  self.key_collected.val = false
  self.steps.val = 0
  self.state_index()
}

///|
/// Step maze with integer action (`0`: Up, `1`: Right, `2`: Down, `3`: Left).
pub fn MazeEnv::step(self : MazeEnv, action : Int) -> @core.StepResult[Int] {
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

  let mut reward = self.config.step_reward
  let mut info = "step"

  if next_r >= 0 && next_r < self.config.height && next_c >= 0 && next_c < self.config.width {
    let idx = next_r * self.config.width + next_c
    if self.config.walls[idx] {
      // Wall collision, stay in place
      info = "hit wall"
    } else if next_r == self.config.door_r && next_c == self.config.door_c && !self.door_open.val {
      if self.has_key.val {
        // Unlock door and enter
        self.door_open.val = true
        self.curr_r.val = next_r
        self.curr_c.val = next_c
        reward = reward + self.config.door_reward
        info = "open door"
      } else {
        // Door is locked, acts as wall
        info = "locked door"
      }
    } else {
      self.curr_r.val = next_r
      self.curr_c.val = next_c
    }
  }

  // Check key pickup
  if self.curr_r.val == self.config.key_r && self.curr_c.val == self.config.key_c && !self.key_collected.val {
    self.has_key.val = true
    self.key_collected.val = true
    reward = reward + self.config.key_reward
    info = "pickup key"
  }

  // Check goal reached
  let is_goal = self.curr_r.val == self.config.goal_r && self.curr_c.val == self.config.goal_c
  let mut terminated = false
  if is_goal {
    reward = reward + self.config.goal_reward
    terminated = true
    info = "goal"
  }

  let truncated = !terminated && self.steps.val >= self.config.max_steps
  let obs = self.state_index()

  {
    obs,
    reward,
    terminated,
    truncated,
    info,
  }
}

///|
/// Render Maze ASCII map.
pub fn MazeEnv::render(self : MazeEnv, mode : @core.RenderMode) -> String {
  match mode {
    Ascii => {
      let mut s = ""
      for r = 0; r < self.config.height; r = r + 1 {
        for c = 0; c < self.config.width; c = c + 1 {
          if r == self.curr_r.val && c == self.curr_c.val {
            s = s + "A "
          } else if r == self.config.goal_r && c == self.config.goal_c {
            s = s + "G "
          } else if r == self.config.key_r && c == self.config.key_c && !self.key_collected.val {
            s = s + "K "
          } else if r == self.config.door_r && c == self.config.door_c {
            if self.door_open.val { s = s + "_ " } else { s = s + "D " }
          } else if self.config.walls[r * self.config.width + c] {
            s = s + "# "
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
      let k_str = if self.has_key.val { "true" } else { "false" }
      let d_str = if self.door_open.val { "true" } else { "false" }
      "{\"agent_r\":" + r_str + ",\"agent_c\":" + c_str + ",\"has_key\":" + k_str + ",\"door_open\":" + d_str + "}"
    }
    _ => ""
  }
}

///|
/// Action space (`Discrete(4)`).
pub fn MazeEnv::action_space(_self : MazeEnv) -> @core.Space {
  Discrete(4)
}

///|
/// Observation space (`Discrete(height * width * 4)`).
pub fn MazeEnv::observation_space(self : MazeEnv) -> @core.Space {
  Discrete(self.config.height * self.config.width * 4)
}

///|
/// Close environment.
pub fn MazeEnv::close(_self : MazeEnv) -> Unit {
  // no-op
}

///|
/// Convert to AnyDiscreteEnv.
pub fn MazeEnv::to_any(self : MazeEnv) -> @core.AnyDiscreteEnv {
  @core.AnyDiscreteEnv::new(
    fn() { self.reset() },
    fn(act) { self.step(act) },
    fn(mode) { self.render(mode) },
    fn() { self.action_space() },
    fn() { self.observation_space() },
    fn() { self.close() },
  )
}
