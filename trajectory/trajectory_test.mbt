test "EpisodeRecorder recording and export" {
  let recorder = EpisodeRecorder::new(1, "GridWorld-v0")
  recorder.record_step(1, 0, 1, -0.1, false, "step")
  recorder.record_step(2, 1, 2, -0.1, false, "step")
  recorder.record_step(3, 6, 1, 10.0, true, "goal")

  assert_eq(recorder.steps.length(), 3)
  let ret_1_0 = recorder.compute_return(1.0)
  assert_true((ret_1_0 - 9.8).abs() < 1.0e-9)

  let ret_0_9 = recorder.compute_return(0.9)
  // -0.1 + 0.9*(-0.1) + 0.81*(10.0) = -0.1 - 0.09 + 8.1 = 7.91
  assert_true((ret_0_9 - 7.91).abs() < 1.0e-9)

  let csv = recorder.to_csv()
  assert_true(csv.contains("step,obs,action,reward,terminated,info"))
  assert_true(csv.contains("3,6,1,10,true,\"goal\""))

  let json = recorder.to_json()
  assert_true(json.contains("\"episode_id\":1"))
  assert_true(json.contains("\"env\":\"GridWorld-v0\""))
  assert_true(json.contains("\"reward\":10"))
}
