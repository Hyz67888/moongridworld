///|
/// Random policy baseline solver that chooses actions uniformly at random.
pub(all) struct RandomSolver {
  n_actions : Int
  rng : @utils.RNG
}

///|
/// Create a new RandomSolver.
pub fn RandomSolver::new(n_actions : Int, seed : UInt64) -> RandomSolver {
  {
    n_actions,
    rng: @utils.RNG::new(seed),
  }
}

///|
/// Select a random action.
pub fn RandomSolver::select_action(self : RandomSolver, _state : Int) -> Int {
  self.rng.range(0, self.n_actions)
}

///|
/// Configuration for Tabular Q-Learning and SARSA agents.
pub(all) struct TabularConfig {
  n_states : Int
  n_actions : Int
  alpha : Double
  gamma : Double
  initial_epsilon : Double
  epsilon_decay : Double
  min_epsilon : Double
  seed : UInt64
}

///|
/// Default tabular hyperparameter configuration.
pub fn TabularConfig::default(n_states : Int, n_actions : Int) -> TabularConfig {
  {
    n_states,
    n_actions,
    alpha: 0.1,
    gamma: 0.99,
    initial_epsilon: 1.0,
    epsilon_decay: 0.995,
    min_epsilon: 0.05,
    seed: 42UL,
  }
}

///|
/// Tabular Q-Learning Agent (off-policy TD control).
pub(all) struct TabularQLearning {
  config : TabularConfig
  q_table : Array[Double]
  epsilon : Ref[Double]
  rng : @utils.RNG
}

///|
/// Create a new Tabular Q-Learning agent.
pub fn TabularQLearning::new(config : TabularConfig) -> TabularQLearning {
  let q_table = Array::make(config.n_states * config.n_actions, 0.0)
  {
    config,
    q_table,
    epsilon: { val: config.initial_epsilon },
    rng: @utils.RNG::new(config.seed),
  }
}

///|
/// Get Q-value for pair `(state, action)`.
pub fn TabularQLearning::get_q(self : TabularQLearning, state : Int, action : Int) -> Double {
  if state < 0 || state >= self.config.n_states || action < 0 || action >= self.config.n_actions {
    0.0
  } else {
    self.q_table[state * self.config.n_actions + action]
  }
}

///|
/// Set Q-value for pair `(state, action)`.
fn TabularQLearning::set_q(self : TabularQLearning, state : Int, action : Int, value : Double) -> Unit {
  if state >= 0 && state < self.config.n_states && action >= 0 && action < self.config.n_actions {
    self.q_table[state * self.config.n_actions + action] = value
  }
}

///|
/// Select action using epsilon-greedy strategy.
pub fn TabularQLearning::select_action(self : TabularQLearning, state : Int) -> Int {
  if self.rng.double() < self.epsilon.val {
    self.rng.range(0, self.config.n_actions)
  } else {
    self.best_action(state)
  }
}

///|
/// Find the greedy best action for `state` using argmax with tie-breaking.
pub fn TabularQLearning::best_action(self : TabularQLearning, state : Int) -> Int {
  let q_vals = []
  for a = 0; a < self.config.n_actions; a = a + 1 {
    q_vals.push(self.get_q(state, a))
  }
  @utils.argmax_random_tie(q_vals, self.rng)
}

///|
/// Update Q-table with Q-Learning rule. Returns TD error absolute magnitude.
pub fn TabularQLearning::update(
  self : TabularQLearning,
  state : Int,
  action : Int,
  reward : Double,
  next_state : Int,
  done : Bool
) -> Double {
  let current_q = self.get_q(state, action)
  let mut max_next_q = 0.0
  if !done {
    for a = 0; a < self.config.n_actions; a = a + 1 {
      let q = self.get_q(next_state, a)
      if a == 0 || q > max_next_q {
        max_next_q = q
      }
    }
  }
  let target = reward + self.config.gamma * max_next_q
  let td_error = target - current_q
  let new_q = current_q + self.config.alpha * td_error
  self.set_q(state, action, new_q)
  if td_error < 0.0 { -td_error } else { td_error }
}

///|
/// Decay epsilon exploration rate according to schedule.
pub fn TabularQLearning::decay_epsilon(self : TabularQLearning) -> Unit {
  let next_eps = self.epsilon.val * self.config.epsilon_decay
  self.epsilon.val = if next_eps < self.config.min_epsilon {
    self.config.min_epsilon
  } else {
    next_eps
  }
}

///|
/// Extract deterministic greedy policy array over all states (`n_states`).
pub fn TabularQLearning::extract_policy(self : TabularQLearning) -> Array[Int] {
  let policy = []
  for s = 0; s < self.config.n_states; s = s + 1 {
    policy.push(self.best_action(s))
  }
  policy
}

///|
/// Dump Q-table weights to array for checkpoint saving.
pub fn TabularQLearning::q_table_dump(self : TabularQLearning) -> Array[Double] {
  let weights = []
  for i = 0; i < self.q_table.length(); i = i + 1 {
    weights.push(self.q_table[i])
  }
  weights
}

///|
/// Load Q-table weights from array checkpoint. Returns true if dimension matches and loaded successfully.
pub fn TabularQLearning::q_table_load(self : TabularQLearning, weights : Array[Double]) -> Bool {
  if weights.length() != self.q_table.length() {
    return false
  }
  for i = 0; i < weights.length(); i = i + 1 {
    self.q_table[i] = weights[i]
  }
  true
}

///|
/// Tabular SARSA Agent (on-policy TD control).
pub(all) struct TabularSARSA {
  config : TabularConfig
  q_table : Array[Double]
  epsilon : Ref[Double]
  rng : @utils.RNG
}

///|
/// Create a new Tabular SARSA agent.
pub fn TabularSARSA::new(config : TabularConfig) -> TabularSARSA {
  let q_table = Array::make(config.n_states * config.n_actions, 0.0)
  {
    config,
    q_table,
    epsilon: { val: config.initial_epsilon },
    rng: @utils.RNG::new(config.seed),
  }
}

///|
/// Get Q-value for pair `(state, action)`.
pub fn TabularSARSA::get_q(self : TabularSARSA, state : Int, action : Int) -> Double {
  if state < 0 || state >= self.config.n_states || action < 0 || action >= self.config.n_actions {
    0.0
  } else {
    self.q_table[state * self.config.n_actions + action]
  }
}

///|
/// Set Q-value for pair `(state, action)`.
fn TabularSARSA::set_q(self : TabularSARSA, state : Int, action : Int, value : Double) -> Unit {
  if state >= 0 && state < self.config.n_states && action >= 0 && action < self.config.n_actions {
    self.q_table[state * self.config.n_actions + action] = value
  }
}

///|
/// Select action using epsilon-greedy strategy.
pub fn TabularSARSA::select_action(self : TabularSARSA, state : Int) -> Int {
  if self.rng.double() < self.epsilon.val {
    self.rng.range(0, self.config.n_actions)
  } else {
    self.best_action(state)
  }
}

///|
/// Find the greedy best action for `state`.
pub fn TabularSARSA::best_action(self : TabularSARSA, state : Int) -> Int {
  let q_vals = []
  for a = 0; a < self.config.n_actions; a = a + 1 {
    q_vals.push(self.get_q(state, a))
  }
  @utils.argmax_random_tie(q_vals, self.rng)
}

///|
/// Update Q-table with on-policy SARSA rule (`next_action` required). Returns TD error absolute magnitude.
pub fn TabularSARSA::update(
  self : TabularSARSA,
  state : Int,
  action : Int,
  reward : Double,
  next_state : Int,
  next_action : Int,
  done : Bool
) -> Double {
  let current_q = self.get_q(state, action)
  let next_q = if done { 0.0 } else { self.get_q(next_state, next_action) }
  let target = reward + self.config.gamma * next_q
  let td_error = target - current_q
  let new_q = current_q + self.config.alpha * td_error
  self.set_q(state, action, new_q)
  if td_error < 0.0 { -td_error } else { td_error }
}

///|
/// Decay epsilon exploration rate according to schedule.
pub fn TabularSARSA::decay_epsilon(self : TabularSARSA) -> Unit {
  let next_eps = self.epsilon.val * self.config.epsilon_decay
  self.epsilon.val = if next_eps < self.config.min_epsilon {
    self.config.min_epsilon
  } else {
    next_eps
  }
}

///|
/// Extract deterministic greedy policy over all states.
pub fn TabularSARSA::extract_policy(self : TabularSARSA) -> Array[Int] {
  let policy = []
  for s = 0; s < self.config.n_states; s = s + 1 {
    policy.push(self.best_action(s))
  }
  policy
}
