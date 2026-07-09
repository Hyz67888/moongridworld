///|
/// A unified, type-erased wrapper around any discrete reinforcement learning environment.
pub(all) struct AnyDiscreteEnv {
  reset_fn : () -> Int
  step_fn : (Int) -> StepResult[Int]
  render_fn : (RenderMode) -> String
  action_space_fn : () -> Space
  obs_space_fn : () -> Space
  close_fn : () -> Unit
}

///|
/// Construct a new AnyDiscreteEnv from closures.
pub fn AnyDiscreteEnv::new(
  reset_fn : () -> Int,
  step_fn : (Int) -> StepResult[Int],
  render_fn : (RenderMode) -> String,
  action_space_fn : () -> Space,
  obs_space_fn : () -> Space,
  close_fn : () -> Unit
) -> AnyDiscreteEnv {
  {
    reset_fn,
    step_fn,
    render_fn,
    action_space_fn,
    obs_space_fn,
    close_fn,
  }
}

///|
/// Reset the environment and return initial state observation.
pub fn AnyDiscreteEnv::reset(self : AnyDiscreteEnv) -> Int {
  (self.reset_fn)()
}

///|
/// Execute one environment step.
pub fn AnyDiscreteEnv::step(self : AnyDiscreteEnv, action : Int) -> StepResult[Int] {
  (self.step_fn)(action)
}

///|
/// Render the environment state using given render mode.
pub fn AnyDiscreteEnv::render(self : AnyDiscreteEnv, mode : RenderMode) -> String {
  (self.render_fn)(mode)
}

///|
/// Get action space specification.
pub fn AnyDiscreteEnv::action_space(self : AnyDiscreteEnv) -> Space {
  (self.action_space_fn)()
}

///|
/// Get observation space specification.
pub fn AnyDiscreteEnv::observation_space(self : AnyDiscreteEnv) -> Space {
  (self.obs_space_fn)()
}

///|
/// Close environment and release any resources.
pub fn AnyDiscreteEnv::close(self : AnyDiscreteEnv) -> Unit {
  (self.close_fn)()
}
