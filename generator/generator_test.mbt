test "BFS solvability check on simple grid" {
  let obstacles = Array::make(25, false)
  // Completely block row 2 -> unsolvable
  for c = 0; c < 5; c = c + 1 {
    obstacles[2 * 5 + c] = true
  }
  assert_true(!is_gridworld_solvable(5, 5, obstacles, 4, 0, 0, 4))

  // Open up col 2 in row 2 -> solvable!
  obstacles[2 * 5 + 2] = false
  assert_true(is_gridworld_solvable(5, 5, obstacles, 4, 0, 0, 4))
}

test "generate_gridworld guaranteed solvability" {
  let config = generate_gridworld(6, 6, 0.3, 0.1, 12345UL)
  let blocking = Array::make(36, false)
  for i = 0; i < 36; i = i + 1 {
    blocking[i] = config.obstacles[i] || config.pits[i]
  }
  assert_true(
    is_gridworld_solvable(
      config.height,
      config.width,
      blocking,
      config.start_r,
      config.start_c,
      config.goal_r,
      config.goal_c,
    ),
  )
}

test "generate_maze structure verification" {
  let maze_cfg = generate_maze(7, 9, 888UL)
  assert_eq(maze_cfg.height, 7)
  assert_eq(maze_cfg.width, 9)
  assert_eq(maze_cfg.door_c, 4) // mid_c = 9 / 2 = 4
  assert_true(!maze_cfg.walls[maze_cfg.door_r * maze_cfg.width + maze_cfg.door_c])
}
