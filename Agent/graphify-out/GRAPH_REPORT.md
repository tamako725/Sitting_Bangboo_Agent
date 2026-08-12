# Graph Report - .  (2026-08-12)

## Corpus Check
- 77 files · ~206,935 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 1064 nodes · 2253 edges · 69 communities (56 shown, 13 thin omitted)
- Extraction: 97% EXTRACTED · 3% INFERRED · 0% AMBIGUOUS · INFERRED: 64 edges (avg confidence: 0.61)
- Token cost: 14,130 input · 2,830 output

## Community Hubs (Navigation)
- Community 0
- Community 1
- Community 2
- Community 3
- Community 4
- Community 5
- Community 6
- Community 7
- Community 8
- Community 9
- Community 10
- Community 11
- Community 12
- Community 13
- Community 14
- Community 15
- Community 16
- Community 17
- Community 18
- Community 19
- Community 20
- Community 21
- Community 22
- Community 23
- Community 24
- Community 25
- Community 26
- Community 27
- Community 28
- Community 29
- Community 30
- Community 31
- Community 32
- Community 33
- Community 34
- Community 35
- Community 36
- Community 37
- Community 38
- Community 39
- Community 40
- Community 41
- Community 42
- Community 43
- Community 44
- Community 45
- Community 46
- Community 47
- Community 48
- Community 49
- Community 50
- Community 51
- Community 52
- Community 53
- Community 54
- Community 55
- Community 56
- Community 57
- Community 58
- Community 59
- Community 60
- Community 61
- Community 62
- Community 63
- Community 64
- Community 65
- Community 66
- Community 67
- Community 68

## God Nodes (most connected - your core abstractions)
1. `ActionLibrary` - 61 edges
2. `load_config()` - 46 edges
3. `UserLibrary` - 38 edges
4. `MotionPlayer` - 35 edges
5. `FaceAttentionController` - 31 edges
6. `EyeGazeController` - 29 edges
7. `output_worker()` - 24 edges
8. `display_frame()` - 22 edges
9. `AgentSingleInstance` - 22 edges
10. `_config()` - 22 edges

## Surprising Connections (you probably didn't know these)
- `test_camera_contract_and_runtime_wiring_use_updated_pipeline()` --calls--> `neutral_state()`  [EXTRACTED]
  tests/test_updated_vision.py → src/bangboo_agent/adapters/camera.py
- `main()` --calls--> `_install_torchaudio_compat()`  [INFERRED]
  tools/remote_audio_client.py → src/bangboo_agent/asr.py
- `LatestSender` --uses--> `AsyncSenseVoice`  [INFERRED]
  tools/remote_audio_client.py → src/bangboo_agent/asr.py
- `main()` --calls--> `AsyncSenseVoice`  [INFERRED]
  tools/remote_audio_client.py → src/bangboo_agent/asr.py
- `test_runtime_enables_the_confirmed_variation_range_and_snapshot_diagnostics()` --calls--> `load_config()`  [EXTRACTED]
  tests/test_environment_motion_variation.py → src/bangboo_agent/config.py

## Import Cycles
- None detected.

## Communities (69 total, 13 thin omitted)

### Community 0 - "Community 0"
Cohesion: 0.05
Nodes (51): inspect_assets(), main(), _print_profiles(), _profile_library(), _profile_summaries(), _resolve_profile_target(), _run_profiles(), with_runtime_overrides() (+43 more)

### Community 1 - "Community 1"
Cohesion: 0.06
Nodes (34): BaseHTTPRequestHandler, Popen, AdaptiveAudioFeatures, audio_worker(), _legacy_state(), neutral_state(), _start_arecord(), gpio_areas_from_config() (+26 more)

### Community 2 - "Community 2"
Cohesion: 0.07
Nodes (34): action_frame(), ActionAudioTrigger, _clamp(), display_command(), display_snapshot(), ear_output_worker(), ear_payload(), EarSendIntervalMonitor (+26 more)

### Community 3 - "Community 3"
Cohesion: 0.09
Nodes (30): AgentSingleInstance, _api_port_available(), ApiPortConflict, _boot_id(), build_instance_mode(), _canonical_json(), _digest(), ExistingInstanceInvalid (+22 more)

### Community 4 - "Community 4"
Cohesion: 0.14
Nodes (40): EyeGazeController, Choose face-lock, authored-look, or centred per-eye canvas offsets., _config(), _controller(), _gaze_sample(), _perception(), _sample(), test_all_finite_face_lock_windows_share_the_twelve_frame_margin() (+32 more)

### Community 5 - "Community 5"
Cohesion: 0.11
Nodes (24): _attention_window_strength(), AttentionWindow, _base_policy_weight(), _critical_damped_step(), _deadband_target(), EyeGazeOffset, FaceAttentionController, FaceTrackingPolicy (+16 more)

### Community 6 - "Community 6"
Cohesion: 0.09
Nodes (31): load_config(), Path, load_audio_timing(), Load and validate the action-frame audio rules shared with the web reviewer., _loop_wrap_samples(), _lottie_keyframe_sample(), _lottie_layer_opacity(), _snapshot() (+23 more)

### Community 7 - "Community 7"
Cohesion: 0.12
Nodes (31): _axis_rotation(), _catalog_phase(), _catalog_rule(), _direct_lottie_display_frame(), _frame_speed_degrees(), _interpolate(), _Joint, load_bvh() (+23 more)

### Community 8 - "Community 8"
Cohesion: 0.12
Nodes (33): device, fbank(), _feature_window_function(), _get_dct_matrix(), _get_epsilon(), _get_lifter_coeffs(), _get_log_energy(), get_mel_banks() (+25 more)

### Community 9 - "Community 9"
Cohesion: 0.11
Nodes (13): EUIEngine, 2026-07重构：现在氛围层是"每个信号独立追赶自己的目标"(见…, 汇总"当前正在影响EUI"的原因，按对E/U/I的影响力(|E|+|U|+|I|)从大到小排序，…, 跟_build_reasons()汇总的是同一份数据，只是换一种整理方式：按维度(E/U/I)分别…, E/U/I 连续数值引擎(2026-07重构版)。 最终数值 = ambient分量 + impulse分量： -…, ambient+impulse合成后的当前值，仅在输出时clamp到0-100, 2026-07新增："主用户在场但一直不看机器人"计时。primary_user_detected为False，…, 持续/状态型信号(不含离散事件/边沿触发型，那些走_fire_stimulus())对ambient target的贡献，返回[(label, dE, dU,… (+5 more)

### Community 10 - "Community 10"
Cohesion: 0.14
Nodes (20): ActionLibrary, _catalog_display_frame(), _catalog_lottie_frame(), display_frame(), expression_frame(), _png_expression_frame(), Map one local BVH frame to an absolute Lottie frame deterministically., Read-only view over the separate action library. (+12 more)

### Community 11 - "Community 11"
Cohesion: 0.13
Nodes (13): EnvironmentMotionVariation, MotionPlayer, Resolve mutually exclusive clips without treating them as entry/loop phases., Remove floating-point fuzz when a timestamp lands on an exact BVH frame., Skip both boundary clips and enter the closest sleep-loop pose., Wake from sleep by starting directly at the half-awake exit clip., Remember the actual displayed pose after caller-side overlays. Action…, _snap_frame_position() (+5 more)

### Community 12 - "Community 12"
Cohesion: 0.10
Nodes (8): FaceRecognitionTrigger, Gate SFace work on meaningful primary-face appearance events., _person(), test_camera_contract_and_runtime_wiring_use_updated_pipeline(), test_primary_user_selection_and_distance_use_face_area(), test_sface_failed_extraction_retries_at_throttled_interval(), test_sface_triggers_immediately_when_primary_user_changes(), test_sface_triggers_on_first_face_and_after_half_second_face_box_loss()

### Community 13 - "Community 13"
Cohesion: 0.14
Nodes (20): convert_input_audio_frame(), detect_keyword(), extract_emotion_from_raw_text(), get_audio_input_device(), get_audio_stream_config(), judge_speech_directed_to_robot(), load_asr_model(), load_intent_model() (+12 more)

### Community 14 - "Community 14"
Cohesion: 0.14
Nodes (16): _clamp(), _emotion_delta(), EUIEngine, _intent_delta(), _physical_state_delta(), _pursue(), 线路E - 基于规则的动作决策引擎（不用LLM，纯规则版） 输入：线路B的VisionState +…, 朝目标值追赶：目标比当前值高，用rise_alpha(上升速度)； 目标比当前值低，用fall_alpha(下降速度)。两个方向速度可以不一样。 (+8 more)

### Community 15 - "Community 15"
Cohesion: 0.11
Nodes (7): deque, EmotionRecognizer, HSEmotionRecognizer, Agent-local ONNX loader compatible with hsemotion-onnx's public API. The…, 对应文档 B.6：表情识别 (angry/happy/sad/neutral/fear/disgust/surprise/unknown)。 -…, 主用户身份发生变化时调用，避免上一个人的表情数据污染新人的判断, 每帧调用一次。face_crop_bgr 为None时代表这一帧没检测到人脸。 返回当前平滑后的情绪标签。

### Community 16 - "Community 16"
Cohesion: 0.12
Nodes (15): build_vision_state(), compute_bbox_height(), detect_face_landmarks(), detect_pose_landmarks(), draw_face_landmarks_manual(), draw_wrist_and_shoulder_manual(), orient_cv_frame(), PrimaryUserTracker (+7 more)

### Community 17 - "Community 17"
Cohesion: 0.16
Nodes (9): hold_touch_action_code(), HoldTouchActionSequencer, _is_e1_i1_action(), Map live E/U/I bits to one of the four sustained-touch M3 actions., Run the initial M3 once, then enter a latched sustained-touch action., E1+I1是需要经过唤醒/降温桥接的高兴奋组合。, 在自然目标和ActionSelector之间插入两条语义约束： 1. 语音或触摸唤醒时直接播放“半梦半醒”的渐出段，并锁存唤醒瞬间对应…, SemanticTransitionGuard (+1 more)

### Community 18 - "Community 18"
Cohesion: 0.19
Nodes (10): 整合入口：喂入线路B/C/D的state，输出最终动作决策。 每次线路B/C/D数据更新就调用一次update()，内部各层按自己的节奏处理频率/防抖问题，…, RuleBasedDecisionEngine, _fresh_data(), Adapter from the current B/C/D snapshot contract to the decision engine., RuleEngine, action_code_to_audio_id(), 按动作码映射音频编号。未配置映射则返回 None。, _snapshot() (+2 more)

### Community 19 - "Community 19"
Cohesion: 0.15
Nodes (8): AsyncSenseVoice, Loads and runs SenseVoice on one background thread; capture never waits., IntentClassifier, 对应C.5：语义意图分类。 做法：把ANCHOR_EXAMPLES里所有类别的所有例句都编码成向量，输入文本也编码成向量，…, model: 已加载的SentenceTransformer模型(或任何提供 .encode(texts,…, 返回 (intent_label, confidence)： intent_label: 12类枚举之一(ANCHOR_EXAMPLES里的类别 +…, C.5分类器的离线逻辑自测：用一个假编码器验证分类器本身的机制 (最近邻检索 + 低置信度兜底 + 空文本处理)，不需要真实bge模型/网络/麦克风。…, _self_test()

### Community 20 - "Community 20"
Cohesion: 0.15
Nodes (15): _clamp(), _format_deltas(), _friendliness_deviation_ratio(), _friendliness_scale_factors(), _pursue_half_life(), 线路E - 基于规则的动作决策引擎（不用LLM，纯规则版） 输入：线路B的VisionState +…, 好感度分数(1.0~5.0)转成[-1, 1]的偏离比例：3.0(中立)对应0，1.0对应-1，…, 返回(amp_rising, amp_falling, half_life_rising, half_life_falling)四元组：… (+7 more)

### Community 21 - "Community 21"
Cohesion: 0.28
Nodes (12): Bangboo B/C/D agent, decision service and physical output pipeline., _controller(), _sample(), test_approach_right_is_the_exact_mirror_of_picture_left(), test_approach_turns_and_leans_toward_the_left_side_of_the_picture(), test_avoidance_moves_away_from_a_left_picture_touch(), test_central_touch_areas_preserve_the_authored_pose(), test_lower_side_touches_add_vertical_approach_or_avoidance() (+4 more)

### Community 22 - "Community 22"
Cohesion: 0.17
Nodes (15): compute_area_ratio(), compute_candidate_face_area_ratio(), compute_face_bbox_from_landmarks(), compute_iou(), crop_primary_user_region(), detect_candidate_face_bbox(), ensure_gesture_recognizer_model(), estimate_eye_centers_from_landmarks() (+7 more)

### Community 23 - "Community 23"
Cohesion: 0.25
Nodes (12): FakeLibrary, _player(), Path, test_finished_m1_action_holds_last_frame_and_blends_idle_without_changing_action(), test_finished_non_looping_action_blends_idle_during_terminal_hold(), test_idle_dm_scale_affects_only_direct_idle_and_keeps_ears_unchanged(), test_idle_loop_crossfade_closes_the_seam(), test_m1_with_loop_segment_repeats_that_segment_without_changing_action() (+4 more)

### Community 24 - "Community 24"
Cohesion: 0.30
Nodes (9): FakeLibrary, _player(), Path, test_fixed_seed_reproduces_the_first_instance_profile(), test_non_environment_action_keeps_the_canonical_motion(), test_one_instance_mirrors_and_scales_only_yaw_with_a_thirty_degree_cap(), test_reentering_the_same_action_forces_the_starting_side_to_change(), test_runtime_enables_the_confirmed_variation_range_and_snapshot_diagnostics() (+1 more)

### Community 25 - "Community 25"
Cohesion: 0.23
Nodes (3): Exception, OpenCVCameraAdapter, Current camera acquisition wrapped around the original full B-line recognizer.

### Community 26 - "Community 26"
Cohesion: 0.18
Nodes (6): CameraFrameError, RuntimeError, A recoverable camera-source failure that must not reload ML models., Original Bombu single-slot asynchronous YOLO subprocess., Draw the B-line part of the original Bombu overlay after inference., YoloInferenceWorker

### Community 27 - "Community 27"
Cohesion: 0.18
Nodes (8): build_action_code(), MResolver, M行为通道判断。 优先级：SAFETY_OVERRIDE > COMMAND_STOP(语音停止) > M3(接触反馈) > M2(非接触反馈) >…, speech_counts: 由调用方的SpeechAttentionGate算出，"用户没面对机器人时，…, 返回触发M2的具体原因文本，只在_is_M2()已经判定为True的前提下调用才有意义， 判断顺序跟_is_M2()内部完全一致(强信号优先于弱信号)。, speech_counts: SpeechAttentionGate算出的"这段话期间是否对视过"，见该类文档。…, 把 M + (E_bit,U_bit,I_bit) 拼成动作编码字符串，比如"M2U0I1E1"。…, friendliness_score: B.13(可选)——当前这个人的好感度分数(1.0~5.0，None为…

### Community 28 - "Community 28"
Cohesion: 0.24
Nodes (5): _duration_of(), M4IdleCycler, M4期间按权重在八个子状态间轮换。进入M4后的前40秒排除睡眠；之后睡眠 候选占40%。抽中睡眠候选时先完整播放半梦半醒，再以50/50进入待机或睡觉。…, m: 这一刻resolve出来的M natural_code: EUI位算出来的原始动作编码，M4期间会被这里的随机结果整体覆盖 返回: 最终应该使用的动作编码, 查表得到某个动作编码的执行时长(秒)，SAFETY_OVERRIDE/COMMAND_STOP单独处理

### Community 29 - "Community 29"
Cohesion: 0.22
Nodes (10): M1DurationLimiter, 把M1限制在20秒互动窗口内。M2/M3持续期间每帧把窗口刷新到当前时刻； 超时后持续存在的同一M1信号不能立刻重新触发，必须先出现M2/M3，或者原始…, _primary_user(), test_continuous_m1_is_forced_immediately_into_m4_at_20_seconds(), test_m2_and_m3_refresh_the_window_from_their_latest_frame(), test_natural_m4_rearms_m1_after_the_person_leaves(), test_new_single_m1_actions_are_protected_until_their_full_bvh_duration(), test_only_a_new_eye_contact_rising_edge_rearms_timed_out_m1() (+2 more)

### Community 30 - "Community 30"
Cohesion: 0.27
Nodes (3): Thread-safe rolling rates, latency samples and component error counters., VisionPerformance, test_vision_performance_reports_independent_rates_age_and_drops()

### Community 31 - "Community 31"
Cohesion: 0.23
Nodes (7): classify_intent(), detect_keyword(), extract_emotion(), ndarray, Turns the existing low-cost VAD state into bounded ASR utterances., UtteranceSegmenter, test_asr_metadata_and_utterance_segmentation()

### Community 32 - "Community 32"
Cohesion: 0.31
Nodes (5): ArgumentParser, build_parser(), LatestSender, main(), parse_device()

### Community 33 - "Community 33"
Cohesion: 0.25
Nodes (8): RuleBasedDecisionEngine, _force_sleep(), _snapshot(), test_sleep_candidate_can_choose_idle_after_half_awake(), test_sleep_candidate_runs_full_half_awake_then_chooses_and_latches_sleep(), test_sleep_ignores_visual_input_and_latches_short_speech_through_wake_exit(), test_sleep_is_excluded_before_40_seconds_and_allowed_at_40(), test_sleep_touch_wake_keeps_back_variant_until_m3_starts()

### Community 34 - "Community 34"
Cohesion: 0.22
Nodes (6): build_action_code(), MResolver, M行为通道判断。 优先级：SAFETY_OVERRIDE > COMMAND_STOP(语音停止) > M3(接触反馈) > M2(非接触反馈) >…, 把 M + (E_bit,U_bit,I_bit) 拼成动作编码字符串，比如"M2U0I1E1"。…, 整合入口：喂入线路B/C(未来D)的state，输出最终动作决策。 每次线路B/C数据更新就调用一次update()，内部各层按自己的节奏处理频率/防抖问题，…, RuleBasedDecisionEngine

### Community 35 - "Community 35"
Cohesion: 0.18
Nodes (9): CameraOcclusionDetector, compute_brightness(), compute_laplacian_variance(), compute_skin_ratio(), 画面平均亮度，对应文档B.8遮挡检测里的"亮度骤降"信号, 清晰度指标(Laplacian方差)，对应文档B.8"清晰度骤降(物体贴近镜头会严重失焦)"信号。 值越小代表画面越模糊。, 肤色像素占比(粗略HSV阈值判断，不追求精确)， 对应文档B.8"肤色像素占比骤增(颜色直方图判断)"信号。, 对应文档 B.8：遮挡摄像头检测。 纯图像统计特征，不依赖任何关键点检测；在全画面上跑(不是裁剪区域)，… (+1 more)

### Community 36 - "Community 36"
Cohesion: 0.22
Nodes (7): compute_head_pose(), EyeContactDetector, 把solvePnP解出的旋转向量转成欧拉角(pitch, yaw, roll)，单位是度。, 对应文档 B.7：复用B.5的人脸关键点，用solvePnP解算头部朝向。 返回一个dict，失败(比如某个关键点索引越界)时返回None： { "yaw":…, 对应文档 B.7：对视检测。 - 用solvePnP算出的yaw/pitch跟阈值比较，得到"这一帧"是否在对视 - 在…, 每帧调用一次。landmarks为None时代表没检测到人脸。 返回 (eye_contact_bool, head_pose_dict或None)…, rotation_vector_to_euler_angles()

### Community 37 - "Community 37"
Cohesion: 0.22
Nodes (5): GestureDetector, 对应文档 B.8：挥手 / 伸手检测。 用MediaPipe Pose(不是Hands)的手腕/肩膀关键点，基于时间窗口判断动态手势： -…, 统计窗口内数值穿越"窗口自身均值"的次数。 比逐帧比较相邻帧位移方向更抗噪声：单帧的小抖动很容易在相邻帧比较里被误判成一次…, 计算窗口内数值的标准差，代替"最大值减最小值"衡量摆动幅度。 用标准差的原因：极差(max-min)只看两个端点，一帧关键点检测抖动/误检就能把它撑得很大；…, 基于当前窗口内的历史数据，给出这一帧的原始分类(还没做平滑)。 返回 (label, debug_info_dict)，debug_info用于现场校准阈值。

### Community 38 - "Community 38"
Cohesion: 0.25
Nodes (5): ActionAssets, _Library, test_ear_motion_amplitude_scale_uses_physical_axis_direction(), test_motion_amplitude_scale_applies_to_every_joint_and_keeps_limits(), test_motion_player_interpolates_between_native_bvh_frames()

### Community 39 - "Community 39"
Cohesion: 0.29
Nodes (9): decision_worker(), The sole owner and writer of decision_snapshot.json., _snapshot(), test_decision_service_forwards_relationship_privately_not_to_snapshot(), test_legacy_wave_gesture_reaches_updated_hand_gesture_path(), test_long_touch_significantly_reduces_high_u_once_after_five_seconds(), test_long_touch_waits_for_high_u_and_can_fire_later_during_the_same_touch(), test_recognized_fresh_friendliness_is_used_without_leaking_private_fields() (+1 more)

### Community 40 - "Community 40"
Cohesion: 0.33
Nodes (4): _is_e1_i1_action(), E1+I1是需要经过唤醒/降温桥接的高兴奋组合。, 在自然目标和ActionSelector之间插入两条语义约束： 1. 离开睡觉后，必须完整经过一个非E1+I1动作，才能进入E1+I1。…, SemanticTransitionGuard

### Community 41 - "Community 41"
Cohesion: 0.25
Nodes (3): _device_candidates(), VideoCapture-compatible reader for a ROS 2 sensor_msgs/Image topic., RosImageCapture

### Community 42 - "Community 42"
Cohesion: 0.31
Nodes (4): ActionSelector, _duration_of(), 查表得到某个动作编码的执行时长(秒)，SAFETY_OVERRIDE/COMMAND_STOP单独处理, 接收外部已经算好的目标动作编码(默认就是EUI位算出来的自然动作码)， 做切换确认+循环边界保护，避免状态抖动/动画在循环播放中途被打断，…

### Community 43 - "Community 43"
Cohesion: 0.36
Nodes (7): camera_worker(), face_target_screen(), _identity_state(), neutral_state(), Convert a face-box centre into normalized screen offsets and ray angles. The…, _stamp(), test_face_target_screen_uses_90_degree_hfov_and_reversed_horizontal_axis()

### Community 44 - "Community 44"
Cohesion: 0.29
Nodes (4): 对应文档 C.1：语音起止检测。 维护一个简单的状态机： IDLE(静音) --连续N帧判定为人声--> SPEAKING(说话中) --静音持续够久-->…, 每个音频块(512样本)调用一次。 frame_audio: 这一帧的原始音频数据(numpy float32 array，长度512)…, 返回当前累积的完整语音片段音频数据(numpy array)，供后续ASR等模块使用, SpeechEndpointDetector

### Community 45 - "Community 45"
Cohesion: 0.29
Nodes (4): M4IdleCycler, M4空闲展示轮换器。 睡觉(M4U0I0E0)不参与展示轮换。只要自然状态是睡觉，就直接保持睡觉，…, m: 这一刻resolve出来的M natural_code: EUI位算出来的原始动作编码(还没被这里覆盖过) 返回:…, _weighted_random_choice()

### Community 46 - "Community 46"
Cohesion: 0.36
Nodes (3): HandGestureRecognizer, 每帧调用一次。pose_landmarks为None代表没检测到姿态。 返回 (手势标签, debug_info_dict) 手势标签: "wave" /…, Throttle and smooth MediaPipe's seven static gesture categories.

### Community 48 - "Community 48"
Cohesion: 0.29
Nodes (5): BeatDetector, 判断两个tempo估计是否"一致"，同时容忍倍频/半频歧义 (节拍估计算法的经典已知问题：同一段音乐，不同窗口有时会把节奏理解成…, 对应文档 C.4：音乐节拍检测(beat_detected)。…, 每个音频块调用一次，持续累积滚动缓冲区；按节流间隔才真正跑一次节拍分析。 返回…, _tempo_ratio_consistent()

### Community 49 - "Community 49"
Cohesion: 0.53
Nodes (5): Standalone YOLO worker for the legacy Bombu visual pipeline. The worker…, _read_exact(), _read_message(), run(), _write_message()

### Community 50 - "Community 50"
Cohesion: 0.33
Nodes (3): 2026-07新增："用户没有面对机器人时，检测到的speech全部不算数"。…, 每帧调用一次(由RuleBasedDecisionEngine.update()统一调用)。 返回speech_counts:…, SpeechAttentionGate

### Community 51 - "Community 51"
Cohesion: 0.33
Nodes (4): align_face_by_eyes(), FaceEmbeddingExtractor, Rotate an already-tight face crop so its eye line is horizontal., Produce an aligned SFace embedding; profile storage/matching belongs upstream.

### Community 52 - "Community 52"
Cohesion: 0.33
Nodes (6): cv_camera_source(), ensure_face_landmarker_model(), ensure_pose_landmarker_model(), main(), 只使用 Agent 内已复制的人脸关键点模型，运行时不下载。, 只使用 Agent 内已复制的姿态关键点模型，运行时不下载。

### Community 53 - "Community 53"
Cohesion: 0.40
Nodes (3): LoudNoiseDetector, 对应文档 C.4：巨响检测。 监测音频能量(RMS)的瞬时突变，基于一个持续更新的基线判断，纯信号处理，不需要模型。…, 每个音频块(512样本)调用一次。 返回 (is_loud_noise_bool, debug_info_dict)…

### Community 54 - "Community 54"
Cohesion: 0.50
Nodes (4): BGE model README, SenseVoice architecture diagram, SenseVoiceSmall README, Bangboo Agent README

### Community 55 - "Community 55"
Cohesion: 0.50
Nodes (3): validate_lottie_animation(), test_all_bvh_and_expression_assets_are_valid(), test_lottie_validator_rejects_timing_and_shape_errors()

### Community 56 - "Community 56"
Cohesion: 0.50
Nodes (3): PYTEST_DISABLE_PLUGIN_AUTOLOAD, PYTHONPATH, test.sh script

## Knowledge Gaps
- **17 isolated node(s):** `bangboo-agent`, `start.sh script`, `PYTHONPATH`, `test.sh script`, `PYTEST_DISABLE_PLUGIN_AUTOLOAD` (+12 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **13 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `FaceAttentionController` connect `Community 5` to `Community 2`, `Community 4`, `Community 11`, `Community 15`, `Community 24`?**
  _High betweenness centrality (0.076) - this node is a cross-community bridge._
- **Why does `put_latest()` connect `Community 1` to `Community 25`, `Community 2`, `Community 43`?**
  _High betweenness centrality (0.069) - this node is a cross-community bridge._
- **Are the 6 inferred relationships involving `ActionLibrary` (e.g. with `StateApiHandler` and `ActionAudioTrigger`) actually correct?**
  _`ActionLibrary` has 6 INFERRED edges - model-reasoned connections that need verification._
- **Are the 7 inferred relationships involving `MotionPlayer` (e.g. with `ActionAudioTrigger` and `EarSendIntervalMonitor`) actually correct?**
  _`MotionPlayer` has 7 INFERRED edges - model-reasoned connections that need verification._
- **Are the 5 inferred relationships involving `FaceAttentionController` (e.g. with `ActionAudioTrigger` and `EarSendIntervalMonitor`) actually correct?**
  _`FaceAttentionController` has 5 INFERRED edges - model-reasoned connections that need verification._
- **What connects `bangboo-agent`, `start.sh script`, `PYTHONPATH` to the rest of the system?**
  _17 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Community 0` be split into smaller, more focused modules?**
  _Cohesion score 0.05389876880984952 - nodes in this community are weakly interconnected._