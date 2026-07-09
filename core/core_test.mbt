struct DummyEnv {
  state : Ref[Int]
}

fn DummyEnv::new() -> DummyEnv {
  { state: { val: 0 } }
}

fn DummyEnv::reset(self : DummyEnv) -> Int {
  self.state.val = 0
  self.state.val
}

fn DummyEnv::step(self : DummyEnv, action : Int) -> StepResult[Int] {
  self.state.val = self.state.val + action
  let terminated = self.state.val >= 10
  {
    obs: self.state.val,
    reward: if terminated { 1.0 } else { -0.1 },
    terminated,
    truncated: false,
    info: "dummy step",
  }
}

fn DummyEnv::render(self : DummyEnv, mode : RenderMode) -> String {
  match mode {
    Ascii => "State: " + self.state.val.to_string()
    _ => "{}"
  }
}

fn DummyEnv::action_space(_self : DummyEnv) -> Space {
  Discrete(4)
}

fn DummyEnv::observation_space(_self : DummyEnv) -> Space {
  Discrete(20)
}

fn DummyEnv::close(_self : DummyEnv) -> Unit {
  // nothing
}

fn DummyEnv::to_any(self : DummyEnv) -> AnyDiscreteEnv {
  AnyDiscreteEnv::new(
    fn() { self.reset() },
    fn(act) { self.step(act) },
    fn(mode) { self.render(mode) },
    fn() { self.action_space() },
    fn() { self.observation_space() },
    fn() { self.close() },
  )
}

test "Discrete space checks" {
  let space = Space::Discrete(4)
  assert_eq(space.discrete_n(), 4)
  assert_true(space.contains_discrete(0))
  assert_true(space.contains_discrete(3))
  assert_true(!space.contains_discrete(4))
  assert_true(!space.contains_discrete(-1))
}

test "Box space bounds check" {
  let box = Space::Box([-1.0, 0.0], [1.0, 10.0])
  assert_true(box.contains_box([0.0, 5.0]))
  assert_true(!box.contains_box([-2.0, 5.0]))
  assert_true(!box.contains_box([0.0, 11.0]))
  assert_true(!box.contains_box([0.0]))
}

test "core types and AnyDiscreteEnv wrapper" {
  let dummy = DummyEnv::new()
  let any_env = dummy.to_any()
  assert_eq(any_env.reset(), 0)
  assert_eq(any_env.action_space().discrete_n(), 4)
  assert_true(any_env.action_space().contains_discrete(2))
  assert_true(!any_env.action_space().contains_discrete(5))

  let step1 = any_env.step(4)
  assert_eq(step1.obs, 4)
  assert_true(!step1.is_done())

  let step2 = any_env.step(6)
  assert_eq(step2.obs, 10)
  assert_true(step2.is_done())
  assert_eq(step2.reward, 1.0)
  assert_eq(any_env.render(Ascii), "State: 10")
}
