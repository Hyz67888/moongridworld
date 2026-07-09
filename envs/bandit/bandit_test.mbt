test "Bernoulli 5-arm bandit" {
  let env = BanditEnv::new(BanditConfig::bernoulli_5_arm(42UL))
  assert_eq(env.reset(), 0)
  assert_eq(env.num_arms(), 5)
  assert_eq(env.optimal_arm(), 2) // prob 0.8 is highest at index 2
  assert_eq(env.action_space().discrete_n(), 5)
  assert_eq(env.observation_space().discrete_n(), 1)

  // Step pulling arm 2
  let res = env.step(2)
  assert_true(res.reward == 0.0 || res.reward == 1.0)
  assert_true(!res.is_done())
}

test "Gaussian 10-arm bandit" {
  let env = BanditEnv::new(BanditConfig::default_10_arm(123UL))
  assert_eq(env.num_arms(), 10)
  assert_eq(env.optimal_arm(), 2) // mean 1.5 is highest at index 2

  let mut total_reward = 0.0
  for _ in 0..<100 {
    let res = env.step(2)
    total_reward = total_reward + res.reward
  }
  // Average reward from pulling arm 2 should be close to 1.5
  let avg = total_reward / 100.0
  assert_true(avg > 0.5 && avg < 2.5)
}

test "Non-stationary bandit random walk" {
  let means = [0.0, 0.0]
  let stds = [0.1, 0.1]
  let config = BanditConfig::{
    bandit_type: BanditType::NonStationaryGaussian(means, stds, 0.5),
    max_steps: 10,
    seed: 999UL,
  }
  let env = BanditEnv::new(config)
  let _ = env.reset()
  let m0_before = env.current_means[0]
  let _ = env.step(0)
  let m0_after = env.current_means[0]
  // With step_std=0.5 and non-stationary walk, the mean will almost certainly change
  assert_true(m0_before != m0_after)
}
