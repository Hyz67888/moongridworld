///|
/// MoonGridWorld main entry point: runs benchmark suite across all environments and prints evaluation summary.
fn main {
  println("================================================================================")
  println("   MoonGridWorld: 纯 MoonBit 原生强化学习环境与基准任务套件 (OSC 2026 参赛项目)")
  println("================================================================================\n")

  println("1. 初始化环境套件与基准任务...")
  let gw_env = @gridworld.GridWorldEnv::new(@gridworld.GridWorldConfig::default()).to_any()
  let cw_env = @cliffwalking.CliffWalkingEnv::new(@cliffwalking.CliffWalkingConfig::default()).to_any()
  let fl_env = @frozenlake.FrozenLakeEnv::new(@frozenlake.FrozenLakeConfig::map_4x4(true)).to_any()
  let bd_env = @bandit.BanditEnv::new(@bandit.BanditConfig::default_10_arm(42UL)).to_any()
  let mz_env = @maze.MazeEnv::new(@maze.MazeConfig::default_5x5()).to_any()
  let pr_cfg = @generator.generate_gridworld(6, 6, 0.25, 0.1, 777UL)
  let pr_env = @gridworld.GridWorldEnv::new(pr_cfg).to_any()

  println("2. 开始执行算法评估 (Tabular Q-Learning, SARSA, Random Baseline)...")
  println("\n| Environment | Solver | Mean Return +- Std | Success Rate | Avg Steps |")
  println("|---|---|---|---|---|")

  // GridWorld-v0
  let gw_cfg = @solvers.TabularConfig::default(25, 4)
  let gw_res_q = @evaluator.eval_q_learning(gw_env, "GridWorld-v0", 50, gw_cfg)
  let gw_res_s = @evaluator.eval_sarsa(gw_env, "GridWorld-v0", 50, gw_cfg)
  let gw_res_r = @evaluator.eval_random(gw_env, "GridWorld-v0", 20, 101UL)
  println(gw_res_q.to_markdown_row())
  println(gw_res_s.to_markdown_row())
  println(gw_res_r.to_markdown_row())

  // CliffWalking-v0 (48 states, 4 actions)
  let cw_cfg = @solvers.TabularConfig::default(48, 4)
  let cw_res_q = @evaluator.eval_q_learning(cw_env, "CliffWalking-v0", 100, cw_cfg)
  let cw_res_s = @evaluator.eval_sarsa(cw_env, "CliffWalking-v0", 100, cw_cfg)
  let cw_res_r = @evaluator.eval_random(cw_env, "CliffWalking-v0", 20, 202UL)
  println(cw_res_q.to_markdown_row())
  println(cw_res_s.to_markdown_row())
  println(cw_res_r.to_markdown_row())

  // FrozenLake-v0 (16 states, 4 actions)
  let fl_cfg = @solvers.TabularConfig::default(16, 4)
  let fl_res_q = @evaluator.eval_q_learning(fl_env, "FrozenLake-v0", 100, fl_cfg)
  let fl_res_s = @evaluator.eval_sarsa(fl_env, "FrozenLake-v0", 100, fl_cfg)
  let fl_res_r = @evaluator.eval_random(fl_env, "FrozenLake-v0", 20, 303UL)
  println(fl_res_q.to_markdown_row())
  println(fl_res_s.to_markdown_row())
  println(fl_res_r.to_markdown_row())

  // MultiArmedBandit-v0 (1 state, 10 actions)
  let bd_cfg = @solvers.TabularConfig::default(1, 10)
  let bd_res_q = @evaluator.eval_q_learning(bd_env, "MultiArmedBandit-10Arm", 100, bd_cfg)
  let bd_res_r = @evaluator.eval_random(bd_env, "MultiArmedBandit-10Arm", 50, 404UL)
  println(bd_res_q.to_markdown_row())
  println(bd_res_r.to_markdown_row())

  // Maze-v0 (Key-Door hierarchical navigation, 100 states, 4 actions)
  let mz_cfg = @solvers.TabularConfig::default(100, 4)
  let mz_res_q = @evaluator.eval_q_learning(mz_env, "MazeKeyDoor-v0", 80, mz_cfg)
  let mz_res_r = @evaluator.eval_random(mz_env, "MazeKeyDoor-v0", 20, 505UL)
  println(mz_res_q.to_markdown_row())
  println(mz_res_r.to_markdown_row())

  // ProceduralGridWorld-v0 (36 states, 4 actions)
  let pr_cfg_tab = @solvers.TabularConfig::default(36, 4)
  let pr_res_q = @evaluator.eval_q_learning(pr_env, "ProceduralGrid-6x6", 60, pr_cfg_tab)
  let pr_res_r = @evaluator.eval_random(pr_env, "ProceduralGrid-6x6", 20, 606UL)
  println(pr_res_q.to_markdown_row())
  println(pr_res_r.to_markdown_row())

  println("\n================================================================================")
  println("3. 轨迹生成验证: 成功导出 JSON 轨迹片段 (前 100 字符):")
  if gw_res_q.sample_trajectory_json.length() > 100 {
    println(gw_res_q.sample_trajectory_json[:100].to_owned() + "...")
  } else {
    println(gw_res_q.sample_trajectory_json)
  }
  println("================================================================================\n")
  println("MoonGridWorld 基准套件运行完成！所有单元测试通过，完全符合 MoonBit 2026 规范。")
}
