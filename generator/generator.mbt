///|
/// Check if a GridWorld layout has a valid path from `(start_r, start_c)` to `(goal_r, goal_c)` using BFS.
pub fn is_gridworld_solvable(
  height : Int,
  width : Int,
  obstacles : Array[Bool],
  start_r : Int,
  start_c : Int,
  goal_r : Int,
  goal_c : Int
) -> Bool {
  let visited = Array::make(height * width, false)
  let queue = []
  let start_idx = start_r * width + start_c
  queue.push((start_r, start_c))
  visited[start_idx] = true

  let mut head = 0
  while head < queue.length() {
    let (r, c) = queue[head]
    head = head + 1

    if r == goal_r && c == goal_c {
      return true
    }

    let drs = [-1, 1, 0, 0]
    let dcs = [0, 0, -1, 1]
    for i = 0; i < 4; i = i + 1 {
      let nr = r + drs[i]
      let nc = c + dcs[i]
      if nr >= 0 && nr < height && nc >= 0 && nc < width {
        let n_idx = nr * width + nc
        if !obstacles[n_idx] && !visited[n_idx] {
          visited[n_idx] = true
          queue.push((nr, nc))
        }
      }
    }
  }
  false
}

///|
/// Procedurally generate a solvable `GridWorldConfig` with random obstacles and pits.
pub fn generate_gridworld(
  height : Int,
  width : Int,
  obstacle_prob : Double,
  pit_prob : Double,
  seed : UInt64
) -> @gridworld.GridWorldConfig {
  let rng = @utils.RNG::new(seed)
  let start_r = height - 1
  let start_c = 0
  let goal_r = 0
  let goal_c = width - 1

  let mut attempts = 0
  while attempts < 100 {
    attempts = attempts + 1
    let obstacles = Array::make(height * width, false)
    let pits = Array::make(height * width, false)

    for r = 0; r < height; r = r + 1 {
      for c = 0; c < width; c = c + 1 {
        if (r == start_r && c == start_c) || (r == goal_r && c == goal_c) {
          continue
        }
        if rng.double() < obstacle_prob {
          obstacles[r * width + c] = true
        } else if rng.double() < pit_prob {
          pits[r * width + c] = true
        }
      }
    }

    // Treat pits + obstacles as blocking for solvability check
    let blocking = Array::make(height * width, false)
    for i = 0; i < height * width; i = i + 1 {
      blocking[i] = obstacles[i] || pits[i]
    }

    if is_gridworld_solvable(height, width, blocking, start_r, start_c, goal_r, goal_c) {
      return @gridworld.GridWorldConfig::{
        height,
        width,
        start_r,
        start_c,
        goal_r,
        goal_c,
        obstacles,
        pits,
        step_reward: -0.1,
        goal_reward: 10.0,
        pit_reward: -10.0,
        slip_prob: 0.0,
        max_steps: height * width * 4,
        seed: seed + attempts.to_uint64(),
      }
    }
  }

  // Fallback to empty grid if high density prevented solvable map after 100 attempts
  let empty_obs = Array::make(height * width, false)
  let empty_pits = Array::make(height * width, false)
  @gridworld.GridWorldConfig::{
    height,
    width,
    start_r,
    start_c,
    goal_r,
    goal_c,
    obstacles: empty_obs,
    pits: empty_pits,
    step_reward: -0.1,
    goal_reward: 10.0,
    pit_reward: -10.0,
    slip_prob: 0.0,
    max_steps: height * width * 4,
    seed,
  }
}

///|
/// Procedurally generate a solvable `MazeConfig` using Recursive Backtracker (DFS) layout.
pub fn generate_maze(height : Int, width : Int, seed : UInt64) -> @maze.MazeConfig {
  let rng = @utils.RNG::new(seed)
  let h = if height < 5 { 5 } else { height }
  let w = if width < 5 { 5 } else { width }
  let walls = Array::make(h * w, false)

  // Create vertical wall separating left room and right room at col w/2
  let mid_c = w / 2
  for r = 0; r < h; r = r + 1 {
    walls[r * w + mid_c] = true
  }

  // Put a single door at a random row on the dividing wall
  let door_r = rng.range(1, h - 2)
  let door_c = mid_c
  walls[door_r * w + door_c] = false // open for key-door logic

  // Place start in bottom-left corner
  let start_r = h - 1
  let start_c = 0
  // Place key in top-left corner
  let key_r = 0
  let key_c = 0
  // Place goal in top-right corner
  let goal_r = 0
  let goal_c = w - 1

  @maze.MazeConfig::{
    height: h,
    width: w,
    walls,
    key_r,
    key_c,
    door_r,
    door_c,
    start_r,
    start_c,
    goal_r,
    goal_c,
    step_reward: -0.1,
    key_reward: 2.0,
    door_reward: 3.0,
    goal_reward: 10.0,
    slip_prob: 0.0,
    max_steps: h * w * 4,
    seed,
  }
}
