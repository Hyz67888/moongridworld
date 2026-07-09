///|
/// A single recorded step in an episode trajectory.
pub(all) struct StepRecord {
  step : Int
  obs : Int
  action : Int
  reward : Double
  terminated : Bool
  info : String
}

///|
/// Recorder for capturing complete episode trajectories for visualization, replay, and offline RL datasets.
pub(all) struct EpisodeRecorder {
  episode_id : Int
  env_name : String
  steps : Array[StepRecord]
}

///|
/// Create a new EpisodeRecorder.
pub fn EpisodeRecorder::new(episode_id : Int, env_name : String) -> EpisodeRecorder {
  {
    episode_id,
    env_name,
    steps: [],
  }
}

///|
/// Record a step transition into the episode buffer.
pub fn EpisodeRecorder::record_step(
  self : EpisodeRecorder,
  step : Int,
  obs : Int,
  action : Int,
  reward : Double,
  terminated : Bool,
  info : String
) -> Unit {
  self.steps.push({
    step,
    obs,
    action,
    reward,
    terminated,
    info,
  })
}

///|
/// Compute discounted return of the recorded episode.
pub fn EpisodeRecorder::compute_return(self : EpisodeRecorder, gamma : Double) -> Double {
  let mut total = 0.0
  let mut discount = 1.0
  for i = 0; i < self.steps.length(); i = i + 1 {
    total = total + discount * self.steps[i].reward
    discount = discount * gamma
  }
  total
}

///|
/// Export the recorded trajectory to CSV format.
pub fn EpisodeRecorder::to_csv(self : EpisodeRecorder) -> String {
  let mut s = "step,obs,action,reward,terminated,info\n"
  for i = 0; i < self.steps.length(); i = i + 1 {
    let rec = self.steps[i]
    s = s +
      rec.step.to_string() + "," +
      rec.obs.to_string() + "," +
      rec.action.to_string() + "," +
      rec.reward.to_string() + "," +
      (if rec.terminated { "true" } else { "false" }) + "," +
      "\"" + rec.info + "\"\n"
  }
  s
}

///|
/// Export the recorded trajectory to structured JSON format.
pub fn EpisodeRecorder::to_json(self : EpisodeRecorder) -> String {
  let mut s = "{\"episode_id\":" + self.episode_id.to_string() + ",\"env\":\"" + self.env_name + "\",\"steps\":["
  for i = 0; i < self.steps.length(); i = i + 1 {
    let rec = self.steps[i]
    s = s + "{\"step\":" + rec.step.to_string() + ",\"obs\":" + rec.obs.to_string() + ",\"action\":" + rec.action.to_string() + ",\"reward\":" + rec.reward.to_string() + ",\"terminated\":" + (if rec.terminated { "true" } else { "false" }) + ",\"info\":\"" + rec.info + "\"}"
    if i < self.steps.length() - 1 {
      s = s + ","
    }
  }
  s = s + "]}"
  s
}
