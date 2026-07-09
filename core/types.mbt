///|
/// Render mode for environment visualization.
pub(all) enum RenderMode {
  Ascii
  Json
  Svg
  NoneMode
}

///|
/// Specification of action or observation space.
pub(all) enum Space {
  /// Discrete space with `n` mutually exclusive actions or states: `0, 1, ..., n - 1`.
  Discrete(Int)
  /// Box space with lower bounds and upper bounds for continuous/multidimensional spaces.
  Box(Array[Double], Array[Double])
}

///|
/// Return the number of discrete elements if the space is Discrete.
pub fn Space::discrete_n(self : Space) -> Int {
  match self {
    Discrete(n) => n
    _ => 0
  }
}

///|
/// Check whether an integer action is valid within a discrete space.
pub fn Space::contains_discrete(self : Space, action : Int) -> Bool {
  match self {
    Discrete(n) => action >= 0 && action < n
    _ => false
  }
}

///|
/// Check whether a vector is valid within a box continuous space bounds.
pub fn Space::contains_box(self : Space, val : Array[Double]) -> Bool {
  match self {
    Box(low, high) => {
      if val.length() != low.length() || val.length() != high.length() {
        return false
      }
      for i = 0; i < val.length(); i = i + 1 {
        if val[i] < low[i] || val[i] > high[i] {
          return false
        }
      }
      true
    }
    _ => false
  }
}

///|
/// Result of executing one environment step (`action`).
pub(all) struct StepResult[S] {
  obs : S
  reward : Double
  terminated : Bool
  truncated : Bool
  info : String
}

///|
/// Check if the episode has ended either by termination or truncation.
pub fn[S] StepResult::is_done(self : StepResult[S]) -> Bool {
  self.terminated || self.truncated
}
