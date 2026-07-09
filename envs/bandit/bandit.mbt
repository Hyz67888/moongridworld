///|
/// Type of reward distribution for each arm in Multi-Armed Bandit.
pub(all) enum BanditType {
  /// Bernoulli bandit: each arm yields reward 1.0 with probability `p` and 0.0 with probability `1-p`.
  Bernoulli(Array[Double])
  /// Gaussian bandit: each arm yields reward drawn from `N(mean, std)`.
  Gaussian(Array[Double], Array[Double])
  /// Non-stationary Gaussian bandit whose means do a random walk with std `step_std`.
  NonStationaryGaussian(Array[Double], Array[Double], Double)
}

///|
/// Configuration for Multi-Armed Bandit environment.
pub(all) struct BanditConfig {
  bandit_type : BanditType
  max_steps : Int
  seed : UInt64
}

///|
/// Default 10-arm Gaussian bandit (`k=10` testbed from Sutton & Barto).
pub fn BanditConfig::default_10_arm(seed : UInt64) -> BanditConfig {
  let means = [0.2, -0.8, 1.5, 0.5, 1.2, -1.5, -0.2, -1.0, 0.8, -0.5]
  let stds = Array::make(10, 1.0)
  {
    bandit_type: Gaussian(means, stds),
    max_steps: 1000,
    seed,
  }
}

///|
/// Default 5-arm Bernoulli bandit.
pub fn BanditConfig::bernoulli_5_arm(seed : UInt64) -> BanditConfig {
  let probs = [0.1, 0.3, 0.8, 0.5, 0.2]
  {
    bandit_type: Bernoulli(probs),
    max_steps: 500,
    seed,
  }
}

///|
/// Multi-Armed Bandit Reinforcement Learning Environment.
pub(all) struct BanditEnv {
  config : BanditConfig
  current_means : Array[Double]
  steps : Ref[Int]
  rng : @utils.RNG
}

///|
/// Create a new Multi-Armed Bandit environment.
pub fn BanditEnv::new(config : BanditConfig) -> BanditEnv {
  let current_means = match config.bandit_type {
    Bernoulli(p) => {
      let copy = []
      for x in p { copy.push(x) }
      copy
    }
    Gaussian(m, _) => {
      let copy = []
      for x in m { copy.push(x) }
      copy
    }
    NonStationaryGaussian(m, _, _) => {
      let copy = []
      for x in m { copy.push(x) }
      copy
    }
  }
  {
    config,
    current_means,
    steps: { val: 0 },
    rng: @utils.RNG::new(config.seed),
  }
}

///|
/// Return the number of arms `k`.
pub fn BanditEnv::num_arms(self : BanditEnv) -> Int {
  self.current_means.length()
}

///|
/// Return the index of the optimal arm (highest expected reward right now).
pub fn BanditEnv::optimal_arm(self : BanditEnv) -> Int {
  @utils.argmax(self.current_means)
}

///|
/// Reset bandit environment to initial state (step 0).
pub fn BanditEnv::reset(self : BanditEnv) -> Int {
  self.steps.val = 0
  match self.config.bandit_type {
    NonStationaryGaussian(initial_m, _, _) => {
      for i = 0; i < self.current_means.length(); i = i + 1 {
        self.current_means[i] = initial_m[i]
      }
    }
    _ => ()
  }
  0
}

///|
/// Generate a standard normal `N(0, 1)` sample using 12-uniform Central Limit approximation.
fn BanditEnv::sample_normal(self : BanditEnv) -> Double {
  let mut sum = 0.0
  for _ in 0..<12 {
    sum = sum + self.rng.double()
  }
  sum - 6.0
}

///|
/// Execute one step by pulling arm `action` (index from `0` to `k-1`).
pub fn BanditEnv::step(self : BanditEnv, action : Int) -> @core.StepResult[Int] {
  self.steps.val = self.steps.val + 1
  let k = self.num_arms()
  let arm = if action < 0 || action >= k { 0 } else { action }

  let reward = match self.config.bandit_type {
    Bernoulli(_) => {
      let p = self.current_means[arm]
      if self.rng.bernoulli(p) { 1.0 } else { 0.0 }
    }
    Gaussian(_, stds) => {
      let mean = self.current_means[arm]
      let std = if arm < stds.length() { stds[arm] } else { 1.0 }
      mean + std * self.sample_normal()
    }
    NonStationaryGaussian(_, stds, step_std) => {
      let mean = self.current_means[arm]
      let std = if arm < stds.length() { stds[arm] } else { 1.0 }
      let r = mean + std * self.sample_normal()
      // Perform random walk across all arm means
      for i = 0; i < k; i = i + 1 {
        self.current_means[i] = self.current_means[i] + step_std * self.sample_normal()
      }
      r
    }
  }

  let truncated = self.steps.val >= self.config.max_steps

  {
    obs: 0,
    reward,
    terminated: false,
    truncated,
    info: "pull arm " + arm.to_string(),
  }
}

///|
/// Render bandit state summary.
pub fn BanditEnv::render(self : BanditEnv, mode : @core.RenderMode) -> String {
  match mode {
    Ascii => {
      let mut s = "Multi-Armed Bandit (" + self.num_arms().to_string() + " arms)\n"
      for i = 0; i < self.num_arms(); i = i + 1 {
        s = s + "Arm " + i.to_string() + " mean: " + self.current_means[i].to_string() + "\n"
      }
      s
    }
    Json => {
      let steps_str = self.steps.val.to_string()
      "{\"arms\":" + self.num_arms().to_string() + ",\"steps\":" + steps_str + "}"
    }
    _ => ""
  }
}

///|
/// Action space (`Discrete(k)`).
pub fn BanditEnv::action_space(self : BanditEnv) -> @core.Space {
  Discrete(self.num_arms())
}

///|
/// Observation space (`Discrete(1)`).
pub fn BanditEnv::observation_space(_self : BanditEnv) -> @core.Space {
  Discrete(1)
}

///|
/// Close environment.
pub fn BanditEnv::close(_self : BanditEnv) -> Unit {
  // no-op
}

///|
/// Convert to AnyDiscreteEnv.
pub fn BanditEnv::to_any(self : BanditEnv) -> @core.AnyDiscreteEnv {
  @core.AnyDiscreteEnv::new(
    fn() { self.reset() },
    fn(act) { self.step(act) },
    fn(mode) { self.render(mode) },
    fn() { self.action_space() },
    fn() { self.observation_space() },
    fn() { self.close() },
  )
}
